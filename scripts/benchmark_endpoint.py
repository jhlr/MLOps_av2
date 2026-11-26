"""benchmark_endpoint.py — Latência do endpoint /predict do BentoML.

Envia N requisições HTTP ao servidor Leiturista e produz relatório de
estatísticas não-paramétricas (p50, p90, p95, p99) + boxplot + violin.

Uso:
    # Iniciar o servidor antes:
    #   bentoml serve leiturista.service:LeituristaService --port 3000
    python scripts/benchmark_endpoint.py --n 150 --port 3000

Saída:
    reports/benchmark_latencia.json  — JSON com todos os percentis
    reports/benchmark_latencia.png   — Boxplot + Violin Plot
    reports/benchmark_latencia.html  — Versão interativa (Plotly)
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
import seaborn as sns
from PIL import Image as PILImage
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
FOTOS_DIRS = [
    Path("data/FotosNeoenergia/PSP_EXTRATLEITIMPL_210526_0335"),
    Path("data/FotosNeoenergia/PSP_EXTRATLEITIMPL_220526_0408"),
]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REPORTS_DIR = Path("reports")


def _coletar_imagens(dirs: list[Path], n: int) -> list[Path]:
    """Coleta até n imagens, embaralhando e distribuindo pelos diretórios."""
    todas: list[Path] = []
    for d in dirs:
        if d.exists():
            todas.extend(p for p in d.rglob("*") if p.suffix.lower() in EXTS)
    if not todas:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em {dirs}")
    random.seed(42)
    random.shuffle(todas)
    return todas[:n]


def _enviar_requisicao(client: httpx.Client, url: str, imagem: Path) -> float:
    """Envia a imagem ao endpoint (multipart/form-data com PIL) e retorna latência em ms."""
    with PILImage.open(imagem) as img:
        buf = io.BytesIO()
        fmt = "JPEG" if imagem.suffix.lower() in {".jpg", ".jpeg"} else "PNG"
        img.save(buf, format=fmt)
        buf.seek(0)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    inicio = time.perf_counter()
    resp = client.post(url, files={"image": ("image.jpg", buf, mime)}, timeout=120.0)
    fim = time.perf_counter()
    resp.raise_for_status()
    return (fim - inicio) * 1_000  # ms


def _estatisticas(latencias: list[float]) -> dict:
    a = np.array(latencias)
    return {
        "n": len(a),
        "min_ms": float(np.min(a)),
        "p25_ms": float(np.percentile(a, 25)),
        "p50_ms": float(np.percentile(a, 50)),   # mediana
        "mean_ms": float(np.mean(a)),
        "p75_ms": float(np.percentile(a, 75)),
        "p90_ms": float(np.percentile(a, 90)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(np.max(a)),
        "std_ms": float(np.std(a)),
        "iqr_ms": float(stats.iqr(a)),
    }


def _plot_matplotlib(latencias: list[float], dest: Path, stats_dict: dict) -> None:
    """Gera boxplot + violin em Matplotlib/Seaborn (PNG estático)."""
    sns.set_theme(style="whitegrid", palette="muted")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Latência do Endpoint /predict — Leiturista", fontsize=14, fontweight="bold")

    # Boxplot
    ax_box = axes[0]
    bp = ax_box.boxplot(latencias, patch_artist=True, notch=True,
                        boxprops=dict(facecolor="#6fa8dc", alpha=0.8),
                        medianprops=dict(color="#cc0000", linewidth=2))
    ax_box.set_title("Boxplot")
    ax_box.set_ylabel("Latência (ms)")
    ax_box.set_xticks([1], ["predict"])
    for pct, label, color in [
        (stats_dict["p90_ms"], "p90", "#e69138"),
        (stats_dict["p95_ms"], "p95", "#cc0000"),
        (stats_dict["p99_ms"], "p99", "#990000"),
    ]:
        ax_box.axhline(pct, linestyle="--", color=color, linewidth=1.4, label=f"{label}={pct:.0f}ms")
    ax_box.legend(fontsize=9)

    # Violin
    ax_vio = axes[1]
    parts = ax_vio.violinplot(latencias, positions=[1], showmedians=True,
                              showextrema=True, widths=0.5)
    for pc in parts["bodies"]:
        pc.set_facecolor("#6fa8dc")
        pc.set_alpha(0.8)
    ax_vio.set_title("Violin Plot")
    ax_vio.set_ylabel("Latência (ms)")
    ax_vio.set_xticks([1], ["predict"])
    for pct, label, color in [
        (stats_dict["p90_ms"], "p90", "#e69138"),
        (stats_dict["p95_ms"], "p95", "#cc0000"),
        (stats_dict["p99_ms"], "p99", "#990000"),
    ]:
        ax_vio.axhline(pct, linestyle="--", color=color, linewidth=1.4, label=f"{label}={pct:.0f}ms")
    ax_vio.legend(fontsize=9)

    plt.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dest, dpi=150)
    print(f"[OK] PNG salvo: {dest}")


def _plot_plotly(latencias: list[float], dest: Path, stats_dict: dict) -> None:
    """Gera boxplot + violin interativo em Plotly (HTML)."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Boxplot", "Violin Plot"))

    fig.add_trace(
        go.Box(y=latencias, name="Latência", marker_color="#6fa8dc",
               boxmean="sd", notched=True),
        row=1, col=1
    )
    fig.add_trace(
        go.Violin(y=latencias, name="Latência", box_visible=True,
                  meanline_visible=True, fillcolor="#6fa8dc", opacity=0.8,
                  line_color="#336699"),
        row=1, col=2
    )

    # Linhas de percentil em ambos os subplots
    for pct_key, label, color, dash in [
        ("p90_ms", "p90", "#e69138", "dash"),
        ("p95_ms", "p95", "#cc0000", "dashdot"),
        ("p99_ms", "p99", "#660000", "dot"),
    ]:
        v = stats_dict[pct_key]
        for col in [1, 2]:
            fig.add_hline(y=v, line_dash=dash, line_color=color,
                          annotation_text=f"{label}={v:.0f}ms",
                          annotation_position="bottom right",
                          row=1, col=col)

    fig.update_layout(
        title_text="Latência do Endpoint /predict — Leiturista",
        yaxis_title="Latência (ms)",
        yaxis2_title="Latência (ms)",
        showlegend=False,
        height=500,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(dest))
    print(f"[OK] HTML interativo salvo: {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark de latência do endpoint /predict")
    parser.add_argument("--n", type=int, default=150, help="Número de requisições (default: 150)")
    parser.add_argument("--port", type=int, default=3000, help="Porta do servidor BentoML (default: 3000)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host do servidor")
    parser.add_argument("--warm", type=int, default=5, help="Warm-up: requisições descartadas (default: 5)")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/predict"
    print(f"[→] Alvo: {url}")
    print(f"[→] Total de requisições: {args.n} (+ {args.warm} warm-up)")

    imagens = _coletar_imagens(FOTOS_DIRS, args.n + args.warm)
    print(f"[→] Imagens coletadas: {len(imagens)}")

    latencias_ms: list[float] = []
    erros = 0

    with httpx.Client() as client:
        # Warm-up: descarta as primeiras medições (cold-start de modelo)
        print(f"[→] Executando warm-up ({args.warm} req)...")
        for img in imagens[: args.warm]:
            try:
                _enviar_requisicao(client, url, img)
            except Exception:
                pass

        # Medições reais
        print(f"[→] Medindo {args.n} requisições...")
        for i, img in enumerate(imagens[args.warm : args.warm + args.n], start=1):
            try:
                ms = _enviar_requisicao(client, url, img)
                latencias_ms.append(ms)
                if i % 10 == 0 or i == args.n:
                    print(f"    [{i:>3}/{args.n}] última: {ms:>7.1f}ms")
            except Exception as exc:
                erros += 1
                print(f"    [{i:>3}/{args.n}] ERRO: {exc}")

    if not latencias_ms:
        raise RuntimeError("Nenhuma latência registrada. O servidor está rodando?")

    s = _estatisticas(latencias_ms)
    s["erros"] = erros
    s["latencias_brutas"] = [round(v, 2) for v in latencias_ms]  # para gráficos

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Salva JSON
    json_dest = REPORTS_DIR / "benchmark_latencia.json"
    json_dest.write_text(json.dumps(s, indent=2, ensure_ascii=False))

    # Exibe tabela
    print("\n" + "=" * 55)
    print("  RELATÓRIO DE LATÊNCIA — Endpoint /predict")
    print("=" * 55)
    print(f"  Requisições válidas : {s['n']}")
    print(f"  Erros               : {s['erros']}")
    print(f"  Mínimo              : {s['min_ms']:>8.1f} ms")
    print(f"  P25                 : {s['p25_ms']:>8.1f} ms")
    print(f"  Mediana (P50)       : {s['p50_ms']:>8.1f} ms")
    print(f"  Média               : {s['mean_ms']:>8.1f} ms")
    print(f"  P75                 : {s['p75_ms']:>8.1f} ms")
    print(f"  P90   ← alerta SLA  : {s['p90_ms']:>8.1f} ms")
    print(f"  P95   ← base SLA    : {s['p95_ms']:>8.1f} ms")
    print(f"  P99   ← pior 1%     : {s['p99_ms']:>8.1f} ms")
    print(f"  Máximo              : {s['max_ms']:>8.1f} ms")
    print(f"  Desvio Padrão       : {s['std_ms']:>8.1f} ms")
    print(f"  IQR                 : {s['iqr_ms']:>8.1f} ms")
    print("=" * 55)

    # Interpretação
    p95 = s["p95_ms"]
    if p95 < 400:
        nivel = "✅ EXCELENTE — atende SLA típico de 400ms"
    elif p95 < 1000:
        nivel = "⚠️  ACEITÁVEL — considere otimização se SLA < 1s"
    else:
        nivel = "❌ CRÍTICO — acima de 1s no p95; otimização necessária"
    print(f"\n  Interpretação p95: {nivel}")
    print(f"\n  JSON salvo em: {json_dest}")

    _plot_matplotlib(latencias_ms, REPORTS_DIR / "benchmark_latencia.png", s)
    _plot_plotly(latencias_ms, REPORTS_DIR / "benchmark_latencia.html", s)

    print("\n[✓] Benchmark concluído.")


if __name__ == "__main__":
    main()
