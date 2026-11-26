"""drift_monitoring.py — Monitoramento de Data Drift (KS + PSI).

Coleta 100 imagens do conjunto de REFERÊNCIA e 100 do conjunto de PRODUÇÃO,
submete ambos ao endpoint /predict e computa:

  Variável de Entrada (contínua):
    • Brilho médio dos pixels (0–255) → Kolmogorov-Smirnov (KS)
    • Desvio padrão dos pixels (textura/contraste) → KS

  Variável de Saída:
    • funcao: "leitura_normal" | "leitura_incerta" | "sem_leitura_detectada"
      (categórica) → PSI (Population Stability Index)
    • confianca: 0.0 – 1.0 (contínua) → KS

Interpretação padrão DevOps/MLOps:
  KS < 0.05  → sem drift
  KS 0.05–0.10 → drift leve (atenção)
  KS > 0.10  → drift significativo (investigar)

  PSI < 0.10  → sem drift
  PSI 0.10–0.25 → drift moderado
  PSI > 0.25  → drift severo (retreinar modelo)

Uso:
    # Iniciar servidor antes:
    #   bentoml serve leiturista.service:LeituristaService --port 3000
    python scripts/drift_monitoring.py --n 100 --port 3000

Saída:
    reports/drift_resultados.json   — métricas KS e PSI
    reports/drift_entrada_brilho.png  — histograma brilho ref vs prod
    reports/drift_saida_confianca.png — histograma confiança ref vs prod
    reports/drift_saida_funcao.png    — barras PSI por categoria
    reports/drift_completo.html       — dashboard interativo Plotly
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import io

import httpx
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import scipy.stats as stats
from PIL import Image
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Configuração dos conjuntos
# ---------------------------------------------------------------------------
# REFERÊNCIA: fotos curadas de maio/26 (condições mais controladas)
DIRS_REFERENCIA = [
    Path("data/FotosNeoenergia/PSP_EXTRATLEITIMPL_210526_0335"),
    Path("data/FotosNeoenergia/PSP_EXTRATLEITIMPL_220526_0408"),
]
# PRODUÇÃO: fotos de julho/26 (campanha de leitura mais recente)
DIRS_PRODUCAO = [
    Path("data/FotosNeoenergia/PSP_EXTRATLEITIMPL_030726_0121"),
]

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPORTS_DIR = Path("reports")
CATEGORIAS = ["leitura_normal", "leitura_incerta", "sem_leitura_detectada"]


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def _coletar_imagens(dirs: list[Path], n: int, seed: int = 42) -> list[Path]:
    todas: list[Path] = []
    for d in dirs:
        if d.exists():
            todas.extend(p for p in d.rglob("*") if p.suffix.lower() in EXTS)
    if len(todas) < n:
        raise FileNotFoundError(
            f"Apenas {len(todas)} imagens disponíveis em {dirs}; necessário {n}."
        )
    rng = random.Random(seed)
    rng.shuffle(todas)
    return todas[:n]


def _brilho_medio(caminho: Path) -> float:
    """Retorna a intensidade média de pixel (escala de cinza, 0–255)."""
    with Image.open(caminho) as img:
        gray = img.convert("L")
        return float(np.mean(np.array(gray)))


def _desvio_pixel(caminho: Path) -> float:
    """Retorna o desvio padrão dos pixels em escala de cinza (textura)."""
    with Image.open(caminho) as img:
        gray = img.convert("L")
        return float(np.std(np.array(gray)))


def _inferir(client: httpx.Client, url: str, caminho: Path) -> dict | None:
    with Image.open(caminho) as img:
        buf = io.BytesIO()
        fmt = "JPEG" if caminho.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
        img.save(buf, format=fmt)
        buf.seek(0)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    try:
        resp = client.post(url, files={"image": ("image.jpg", buf, mime)}, timeout=120.0)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"  [ERRO] {caminho.name}: {exc}")
        return None


def _coletar_metricas(
    client: httpx.Client, url: str, imagens: list[Path], rotulo: str
) -> dict:
    """Extrai features de entrada e obtém predições para o conjunto."""
    brilho, desvio, confianca, funcao = [], [], [], []
    total = len(imagens)
    for i, img in enumerate(imagens, 1):
        b = _brilho_medio(img)
        d = _desvio_pixel(img)
        brilho.append(b)
        desvio.append(d)

        pred = _inferir(client, url, img)
        if pred is not None:
            confianca.append(pred.get("confianca", 0.0))
            funcao.append(pred.get("funcao", "sem_leitura_detectada"))
        else:
            confianca.append(0.0)
            funcao.append("sem_leitura_detectada")

        if i % 10 == 0 or i == total:
            print(f"  [{rotulo}] {i:>3}/{total} → brilho={b:.1f} conf={confianca[-1]:.3f} func={funcao[-1]}")

    return {
        "brilho": brilho,
        "desvio_pixel": desvio,
        "confianca": confianca,
        "funcao": funcao,
    }


# ---------------------------------------------------------------------------
# Estatísticas
# ---------------------------------------------------------------------------

def _ks_test(ref: list[float], prod: list[float]) -> dict:
    result = stats.ks_2samp(ref, prod)
    ks = result.statistic
    pvalue = result.pvalue
    if ks < 0.05:
        nivel = "✅ Sem drift"
    elif ks < 0.10:
        nivel = "⚠️  Drift leve"
    else:
        nivel = "❌ Drift significativo"
    return {"ks": round(ks, 4), "p_value": round(pvalue, 4), "nivel": nivel}


def _psi(ref: list[str], prod: list[str], categorias: list[str]) -> dict:
    """Computa Population Stability Index para variável categórica."""
    n_ref = len(ref)
    n_prod = len(prod)
    eps = 1e-6  # evitar log(0)
    psi_total = 0.0
    detalhes = {}
    for cat in categorias:
        pct_ref = ref.count(cat) / n_ref + eps
        pct_prod = prod.count(cat) / n_prod + eps
        contrib = (pct_prod - pct_ref) * np.log(pct_prod / pct_ref)
        psi_total += contrib
        detalhes[cat] = {
            "pct_ref": round(pct_ref, 4),
            "pct_prod": round(pct_prod, 4),
            "contrib": round(float(contrib), 4),
        }
    psi_total = float(psi_total)
    if psi_total < 0.10:
        nivel = "✅ Sem drift"
    elif psi_total < 0.25:
        nivel = "⚠️  Drift moderado"
    else:
        nivel = "❌ Drift severo (retreinar modelo)"
    return {"psi": round(psi_total, 4), "nivel": nivel, "detalhes": detalhes}


# ---------------------------------------------------------------------------
# Plots estáticos (Matplotlib)
# ---------------------------------------------------------------------------

def _plot_hist(ref: list[float], prod: list[float], titulo: str,
               xlabel: str, destino: Path, ks_dict: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = 25
    ax.hist(ref, bins=bins, alpha=0.6, label=f"Referência (n={len(ref)})",
            color="#6fa8dc", edgecolor="white")
    ax.hist(prod, bins=bins, alpha=0.6, label=f"Produção (n={len(prod)})",
            color="#e06666", edgecolor="white")
    ax.set_title(f"{titulo}\nKS={ks_dict['ks']:.4f}  p={ks_dict['p_value']:.4f}  {ks_dict['nivel']}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequência")
    ax.legend()
    plt.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(destino, dpi=130)
    plt.close()
    print(f"[OK] Histograma salvo: {destino}")


def _plot_psi_barras(detalhes: dict, psi_total: float, nivel: str, destino: Path) -> None:
    cats = list(detalhes.keys())
    pct_ref = [detalhes[c]["pct_ref"] * 100 for c in cats]
    pct_prod = [detalhes[c]["pct_prod"] * 100 for c in cats]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, pct_ref, 0.4, label="Referência", color="#6fa8dc")
    ax.bar(x + 0.2, pct_prod, 0.4, label="Produção", color="#e06666")
    ax.set_title(f"PSI da Variável 'funcao'\nPSI={psi_total:.4f}  {nivel}")
    ax.set_xlabel("Categoria")
    ax.set_ylabel("% das predições")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8)
    ax.legend()
    plt.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(destino, dpi=130)
    plt.close()
    print(f"[OK] Barras PSI salvas: {destino}")


# ---------------------------------------------------------------------------
# Dashboard Plotly
# ---------------------------------------------------------------------------

def _dashboard_plotly(metricas_ref: dict, metricas_prod: dict,
                      resultados: dict, destino: Path) -> None:
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Brilho Médio (entrada) — KS",
            "Confiança OCR (saída) — KS",
            "Distribuição 'funcao' (saída) — PSI",
            "Desvio Padrão de Pixel (entrada) — KS",
        ),
    )

    # 1) Brilho médio
    for vals, name, color in [
        (metricas_ref["brilho"], "Referência", "#6fa8dc"),
        (metricas_prod["brilho"], "Produção", "#e06666"),
    ]:
        fig.add_trace(go.Histogram(x=vals, name=name, opacity=0.65,
                                   marker_color=color, nbinsx=25,
                                   legendgroup=name, showlegend=(name == "Referência")),
                      row=1, col=1)

    # 2) Confiança OCR
    for vals, name, color in [
        (metricas_ref["confianca"], "Referência", "#6fa8dc"),
        (metricas_prod["confianca"], "Produção", "#e06666"),
    ]:
        fig.add_trace(go.Histogram(x=vals, name=name, opacity=0.65,
                                   marker_color=color, nbinsx=20,
                                   legendgroup=name, showlegend=False),
                      row=1, col=2)

    # 3) PSI barras
    detalhes = resultados["psi_funcao"]["detalhes"]
    cats = list(detalhes.keys())
    fig.add_trace(go.Bar(name="Referência", x=cats,
                         y=[detalhes[c]["pct_ref"] * 100 for c in cats],
                         marker_color="#6fa8dc", legendgroup="Referência",
                         showlegend=False),
                  row=2, col=1)
    fig.add_trace(go.Bar(name="Produção", x=cats,
                         y=[detalhes[c]["pct_prod"] * 100 for c in cats],
                         marker_color="#e06666", legendgroup="Produção",
                         showlegend=False),
                  row=2, col=1)

    # 4) Desvio pixel
    for vals, name, color in [
        (metricas_ref["desvio_pixel"], "Referência", "#6fa8dc"),
        (metricas_prod["desvio_pixel"], "Produção", "#e06666"),
    ]:
        fig.add_trace(go.Histogram(x=vals, name=name, opacity=0.65,
                                   marker_color=color, nbinsx=25,
                                   legendgroup=name, showlegend=False),
                      row=2, col=2)

    # Anotações KS/PSI
    ks_brilho = resultados["ks_brilho"]
    ks_conf = resultados["ks_confianca"]
    ks_desv = resultados["ks_desvio_pixel"]
    psi_func = resultados["psi_funcao"]

    fig.update_layout(
        title_text=(
            f"Dashboard de Drift — Leiturista<br>"
            f"<sup>KS brilho={ks_brilho['ks']} {ks_brilho['nivel']} | "
            f"KS confiança={ks_conf['ks']} {ks_conf['nivel']} | "
            f"PSI funcao={psi_func['psi']} {psi_func['nivel']}</sup>"
        ),
        barmode="group",
        height=650,
        legend=dict(orientation="h", y=-0.05),
    )
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(destino))
    print(f"[OK] Dashboard HTML salvo: {destino}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Monitoramento de drift KS e PSI")
    parser.add_argument("--n", type=int, default=100, help="Amostras por conjunto (default: 100)")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/predict"
    print(f"[→] Endpoint: {url}")

    print("\n[1/4] Coletando imagens de REFERÊNCIA...")
    imgs_ref = _coletar_imagens(DIRS_REFERENCIA, args.n, seed=42)

    print("\n[2/4] Coletando imagens de PRODUÇÃO...")
    imgs_prod = _coletar_imagens(DIRS_PRODUCAO, args.n, seed=99)

    with httpx.Client() as client:
        print(f"\n[3/4] Inferindo {args.n} imagens de REFERÊNCIA...")
        metricas_ref = _coletar_metricas(client, url, imgs_ref, "REF")

        print(f"\n[4/4] Inferindo {args.n} imagens de PRODUÇÃO...")
        metricas_prod = _coletar_metricas(client, url, imgs_prod, "PROD")

    # --- Calcular KS e PSI ---
    ks_brilho = _ks_test(metricas_ref["brilho"], metricas_prod["brilho"])
    ks_desvio = _ks_test(metricas_ref["desvio_pixel"], metricas_prod["desvio_pixel"])
    ks_conf = _ks_test(metricas_ref["confianca"], metricas_prod["confianca"])
    psi_func = _psi(metricas_ref["funcao"], metricas_prod["funcao"], CATEGORIAS)

    resultados = {
        "n_referencia": args.n,
        "n_producao": args.n,
        "ks_brilho": ks_brilho,
        "ks_desvio_pixel": ks_desvio,
        "ks_confianca": ks_conf,
        "psi_funcao": psi_func,
    }

    # --- Relatório no terminal ---
    print("\n" + "=" * 60)
    print("  RELATÓRIO DE DRIFT — Leiturista")
    print("=" * 60)
    print(f"\n  ENTRADA — Brilho Médio (px 0–255):")
    print(f"    KS = {ks_brilho['ks']}  p = {ks_brilho['p_value']}  → {ks_brilho['nivel']}")
    print(f"\n  ENTRADA — Desvio Padrão de Pixel (textura/contraste):")
    print(f"    KS = {ks_desvio['ks']}  p = {ks_desvio['p_value']}  → {ks_desvio['nivel']}")
    print(f"\n  SAÍDA — Confiança OCR (0.0 – 1.0):")
    print(f"    KS = {ks_conf['ks']}  p = {ks_conf['p_value']}  → {ks_conf['nivel']}")
    print(f"\n  SAÍDA — Função/Categoria (PSI):")
    print(f"    PSI = {psi_func['psi']}  → {psi_func['nivel']}")
    for cat, info in psi_func["detalhes"].items():
        print(f"    • {cat:<35} ref={info['pct_ref']*100:>5.1f}%  prod={info['pct_prod']*100:>5.1f}%  Δ PSI={info['contrib']:+.4f}")
    print("=" * 60)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Salva JSON
    json_dest = REPORTS_DIR / "drift_resultados.json"
    json_dest.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    print(f"\n[OK] JSON salvo: {json_dest}")

    # Plots estáticos
    _plot_hist(
        metricas_ref["brilho"], metricas_prod["brilho"],
        "Brilho Médio (Entrada)", "Intensidade Média de Pixel (0–255)",
        REPORTS_DIR / "drift_entrada_brilho.png", ks_brilho,
    )
    _plot_hist(
        metricas_ref["confianca"], metricas_prod["confianca"],
        "Confiança OCR (Saída)", "Confiança retornada pelo modelo",
        REPORTS_DIR / "drift_saida_confianca.png", ks_conf,
    )
    _plot_psi_barras(
        psi_func["detalhes"], psi_func["psi"], psi_func["nivel"],
        REPORTS_DIR / "drift_saida_funcao.png",
    )

    # Dashboard Plotly
    _dashboard_plotly(metricas_ref, metricas_prod, resultados,
                      REPORTS_DIR / "drift_completo.html")

    print("\n[✓] Monitoramento de drift concluído.")


if __name__ == "__main__":
    main()
