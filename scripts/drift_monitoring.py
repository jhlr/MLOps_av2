"""drift_monitoring.py — Monitoramento de data drift (KS) e model drift (KS + PSI).

Coleta N imagens de REFERÊNCIA e N de PRODUÇÃO, verifica por hash de conteúdo
que os dois conjuntos são disjuntos, envia ao endpoint /predict e calcula:

  Entrada (contínua): brilho médio e desvio padrão dos pixels → KS
  Saída: confiança (contínua) → KS; funcao (categórica) → PSI

Falhas de inferência NÃO viram predição: são contadas em erros_* e ficam fora
de KS/PSI de saída. Se a taxa de erro de um conjunto passar de MAX_TAXA_ERRO,
o relatório é abortado em vez de publicado.

Interpretação:
  KS  < 0.05 sem drift | 0.05–0.10 leve | > 0.10 alerta
      (alerta só é "significativo" com p < 0.05; senão é rotulado como heurístico)
  PSI < 0.10 sem drift | 0.10–0.25 moderado | > 0.25 severo

Observação: sem rótulos verdadeiros, a saída só mede ESTABILIDADE do modelo,
não acurácia. Drift nulo na saída não prova que as leituras estão corretas.

Uso:
    # Iniciar o servidor antes (raiz do repo):
    #   PYTHONPATH=src bentoml serve leiturista.service:LeituristaService --port 3000
    python scripts/drift_monitoring.py --n 100 --port 3000

Saída (reports/):
    drift_resultados.json, drift_entrada_brilho.png, drift_saida_confianca.png,
    drift_saida_funcao.png, drift_completo.html
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import scipy.stats as stats
from plotly.subplots import make_subplots

from _common import (
    FOTOS,
    REPORTS_DIR,
    checar_vazamento,
    coletar_imagens,
    features_pixel,
    payload_envio,
)

DIRS_REFERENCIA = [
    FOTOS / "PSP_EXTRATLEITIMPL_210526_0335",
    FOTOS / "PSP_EXTRATLEITIMPL_220526_0408",
]
DIRS_PRODUCAO = [FOTOS / "PSP_EXTRATLEITIMPL_030726_0121"]

CATEGORIAS = ["leitura_normal", "leitura_incerta", "sem_leitura_detectada"]
ALPHA = 0.05
MAX_TAXA_ERRO = 0.05
N_MINIMO_AMOSTRAS = 100  # exigência da AV2: ≥ 100 entradas válidas por conjunto
COR_REF = "#6fa8dc"
COR_PROD = "#e06666"


# ---------------------------------------------------------------------------
# Coleta
# ---------------------------------------------------------------------------

def _inferir(client: httpx.Client, url: str, payload: bytes, mime: str) -> tuple[dict | None, str | None]:
    try:
        resp = client.post(url, files={"image": ("image.jpg", payload, mime)}, timeout=120.0)
        resp.raise_for_status()
        return resp.json(), None
    except (httpx.HTTPError, ValueError) as exc:
        return None, str(exc)


def _coletar_metricas(client: httpx.Client, url: str, imagens: list[Path], rotulo: str) -> dict:
    brilho, desvio, confianca, funcao = [], [], [], []
    erros = 0
    total = len(imagens)
    for i, img in enumerate(imagens, 1):
        b, d = features_pixel(img)
        brilho.append(b)
        desvio.append(d)

        payload, mime = payload_envio(img)
        pred, err = _inferir(client, url, payload, mime)
        if pred is None:
            erros += 1
            print(f"  [ERRO {rotulo}] {img.name}: {err}")
        else:
            confianca.append(float(pred["confianca"]))
            funcao.append(str(pred["funcao"]))

        if i % 10 == 0 or i == total:
            print(f"  [{rotulo}] {i:>3}/{total}  erros={erros}")

    return {"brilho": brilho, "desvio_pixel": desvio, "confianca": confianca,
            "funcao": funcao, "erros": erros, "n": total}


def _verificar_taxa_erro(metricas: dict, rotulo: str) -> None:
    validos = metricas["n"] - metricas["erros"]
    if validos < N_MINIMO_AMOSTRAS:
        raise RuntimeError(
            f"{rotulo}: apenas {validos} entradas válidas; a AV2 exige ≥ {N_MINIMO_AMOSTRAS}."
        )
    taxa = metricas["erros"] / metricas["n"]
    if taxa > MAX_TAXA_ERRO:
        raise RuntimeError(
            f"{rotulo}: taxa de erro {taxa:.1%} acima de {MAX_TAXA_ERRO:.0%}. "
            "Relatório abortado para não publicar drift causado por falha do serviço."
        )


# ---------------------------------------------------------------------------
# Estatísticas
# ---------------------------------------------------------------------------

def _ks_test(ref: list[float], prod: list[float]) -> dict:
    if not ref or not prod:
        raise ValueError("KS exige amostras nos dois conjuntos.")
    result = stats.ks_2samp(ref, prod)
    ks, p = float(result.statistic), float(result.pvalue)
    if ks < 0.05:
        nivel = "✅ Sem drift"
    elif ks < 0.10:
        nivel = "⚠️  Drift leve"
    elif p < ALPHA:
        nivel = "❌ Drift significativo"
    else:
        nivel = "⚠️  Alerta heurístico (p ≥ 0.05, não significativo)"
    return {
        "ks": round(ks, 4),
        "p_value": round(p, 4),
        "significativo": bool(p < ALPHA),
        "n_ref": len(ref),
        "n_prod": len(prod),
        "nivel": nivel,
    }


def _psi(ref: list[str], prod: list[str], categorias: list[str]) -> dict:
    if not ref or not prod:
        raise ValueError("PSI exige predições nos dois conjuntos.")
    n_ref, n_prod = len(ref), len(prod)
    eps = 1e-6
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
# Plots estáticos
# ---------------------------------------------------------------------------

def _plot_hist(ref: list[float], prod: list[float], titulo: str,
               xlabel: str, destino: Path, ks_dict: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ref, bins=25, alpha=0.6, label=f"Referência (n={len(ref)})", color=COR_REF, edgecolor="white")
    ax.hist(prod, bins=25, alpha=0.6, label=f"Produção (n={len(prod)})", color=COR_PROD, edgecolor="white")
    ax.set_title(f"{titulo}\nKS={ks_dict['ks']:.4f}  p={ks_dict['p_value']:.4f}  {ks_dict['nivel']}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequência")
    ax.legend()
    plt.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(destino, dpi=130)
    plt.close(fig)
    print(f"[OK] Histograma salvo: {destino}")


def _plot_psi_barras(detalhes: dict, psi_total: float, nivel: str, destino: Path) -> None:
    cats = list(detalhes.keys())
    pct_ref = [detalhes[c]["pct_ref"] * 100 for c in cats]
    pct_prod = [detalhes[c]["pct_prod"] * 100 for c in cats]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, pct_ref, 0.4, label="Referência", color=COR_REF)
    ax.bar(x + 0.2, pct_prod, 0.4, label="Produção", color=COR_PROD)
    ax.set_title(f"PSI da Variável 'funcao'\nPSI={psi_total:.4f}  {nivel}")
    ax.set_xlabel("Categoria")
    ax.set_ylabel("% das predições")
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8)
    ax.legend()
    plt.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(destino, dpi=130)
    plt.close(fig)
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
    for vals, name, color in [(metricas_ref["brilho"], "Referência", COR_REF),
                              (metricas_prod["brilho"], "Produção", COR_PROD)]:
        fig.add_trace(go.Histogram(x=vals, name=name, opacity=0.65, marker_color=color,
                                   nbinsx=25, legendgroup=name,
                                   showlegend=(name == "Referência")), row=1, col=1)

    for vals, name, color in [(metricas_ref["confianca"], "Referência", COR_REF),
                              (metricas_prod["confianca"], "Produção", COR_PROD)]:
        fig.add_trace(go.Histogram(x=vals, name=name, opacity=0.65, marker_color=color,
                                   nbinsx=20, legendgroup=name, showlegend=False), row=1, col=2)

    detalhes = resultados["psi_funcao"]["detalhes"]
    cats = list(detalhes.keys())
    fig.add_trace(go.Bar(name="Referência", x=cats, y=[detalhes[c]["pct_ref"] * 100 for c in cats],
                         marker_color=COR_REF, legendgroup="Referência", showlegend=False), row=2, col=1)
    fig.add_trace(go.Bar(name="Produção", x=cats, y=[detalhes[c]["pct_prod"] * 100 for c in cats],
                         marker_color=COR_PROD, legendgroup="Produção", showlegend=False), row=2, col=1)

    for vals, name, color in [(metricas_ref["desvio_pixel"], "Referência", COR_REF),
                              (metricas_prod["desvio_pixel"], "Produção", COR_PROD)]:
        fig.add_trace(go.Histogram(x=vals, name=name, opacity=0.65, marker_color=color,
                                   nbinsx=25, legendgroup=name, showlegend=False), row=2, col=2)

    ks_brilho = resultados["ks_brilho"]
    ks_conf = resultados["ks_confianca"]
    ks_desv = resultados["ks_desvio_pixel"]
    psi_func = resultados["psi_funcao"]
    fig.update_layout(
        title_text=(
            f"Dashboard de Drift — Leiturista<br>"
            f"<sup>KS brilho={ks_brilho['ks']} {ks_brilho['nivel']} | "
            f"KS desvio={ks_desv['ks']} {ks_desv['nivel']} | "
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
    if args.n < N_MINIMO_AMOSTRAS:
        parser.error(f"--n deve ser ≥ {N_MINIMO_AMOSTRAS} (exigência da AV2).")

    url = f"http://{args.host}:{args.port}/predict"
    print(f"[→] Endpoint: {url}")

    print("\n[1/4] Coletando imagens de REFERÊNCIA...")
    imgs_ref = coletar_imagens(DIRS_REFERENCIA, args.n, seed=42)

    print("\n[2/4] Coletando imagens de PRODUÇÃO...")
    imgs_prod = coletar_imagens(DIRS_PRODUCAO, args.n, seed=99)

    print("\n[→] Checando vazamento REF × PROD por hash de conteúdo...")
    checar_vazamento(imgs_ref, imgs_prod)
    print("    OK: conjuntos disjuntos.")

    with httpx.Client() as client:
        print(f"\n[3/4] Inferindo {len(imgs_ref)} imagens de REFERÊNCIA...")
        metricas_ref = _coletar_metricas(client, url, imgs_ref, "REF")

        print(f"\n[4/4] Inferindo {len(imgs_prod)} imagens de PRODUÇÃO...")
        metricas_prod = _coletar_metricas(client, url, imgs_prod, "PROD")

    _verificar_taxa_erro(metricas_ref, "REF")
    _verificar_taxa_erro(metricas_prod, "PROD")

    ks_brilho = _ks_test(metricas_ref["brilho"], metricas_prod["brilho"])
    ks_desvio = _ks_test(metricas_ref["desvio_pixel"], metricas_prod["desvio_pixel"])
    ks_conf = _ks_test(metricas_ref["confianca"], metricas_prod["confianca"])
    psi_func = _psi(metricas_ref["funcao"], metricas_prod["funcao"], CATEGORIAS)

    resultados = {
        "n_referencia": len(imgs_ref),
        "n_producao": len(imgs_prod),
        "erros_referencia": metricas_ref["erros"],
        "erros_producao": metricas_prod["erros"],
        "ks_brilho": ks_brilho,
        "ks_desvio_pixel": ks_desvio,
        "ks_confianca": ks_conf,
        "psi_funcao": psi_func,
        "dados_amostrais": {
            "brilho_ref": metricas_ref["brilho"],
            "brilho_prod": metricas_prod["brilho"],
            "desvio_ref": metricas_ref["desvio_pixel"],
            "desvio_prod": metricas_prod["desvio_pixel"],
            "confianca_ref": metricas_ref["confianca"],
            "confianca_prod": metricas_prod["confianca"],
            "funcao_ref": metricas_ref["funcao"],
            "funcao_prod": metricas_prod["funcao"],
        },
    }

    print("\n" + "=" * 60)
    print("  RELATÓRIO DE DRIFT — Leiturista")
    print("=" * 60)
    print(f"  Erros de inferência: REF={metricas_ref['erros']}  PROD={metricas_prod['erros']}")
    print(f"\n  ENTRADA — Brilho Médio (px 0–255):")
    print(f"    KS = {ks_brilho['ks']}  p = {ks_brilho['p_value']}  → {ks_brilho['nivel']}")
    print(f"\n  ENTRADA — Desvio Padrão de Pixel:")
    print(f"    KS = {ks_desvio['ks']}  p = {ks_desvio['p_value']}  → {ks_desvio['nivel']}")
    print(f"\n  SAÍDA — Confiança OCR (0.0 – 1.0; só predições válidas):")
    print(f"    KS = {ks_conf['ks']}  p = {ks_conf['p_value']}  → {ks_conf['nivel']}")
    print(f"\n  SAÍDA — Função/Categoria (PSI):")
    print(f"    PSI = {psi_func['psi']}  → {psi_func['nivel']}")
    for cat, info in psi_func["detalhes"].items():
        print(f"    • {cat:<35} ref={info['pct_ref']*100:>5.1f}%  prod={info['pct_prod']*100:>5.1f}%  Δ PSI={info['contrib']:+.4f}")
    print("=" * 60)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_dest = REPORTS_DIR / "drift_resultados.json"
    json_dest.write_text(json.dumps(resultados, indent=2, ensure_ascii=False))
    print(f"\n[OK] JSON salvo: {json_dest}")

    _plot_hist(metricas_ref["brilho"], metricas_prod["brilho"],
               "Brilho Médio (Entrada)", "Intensidade Média de Pixel (0–255)",
               REPORTS_DIR / "drift_entrada_brilho.png", ks_brilho)
    _plot_hist(metricas_ref["confianca"], metricas_prod["confianca"],
               "Confiança OCR (Saída)", "Confiança retornada pelo modelo",
               REPORTS_DIR / "drift_saida_confianca.png", ks_conf)
    _plot_psi_barras(psi_func["detalhes"], psi_func["psi"], psi_func["nivel"],
                     REPORTS_DIR / "drift_saida_funcao.png")
    _dashboard_plotly(metricas_ref, metricas_prod, resultados,
                      REPORTS_DIR / "drift_completo.html")

    print("\n[✓] Monitoramento de drift concluído.")


if __name__ == "__main__":
    main()
