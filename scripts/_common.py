"""Utilitários compartilhados pelos scripts de monitoramento (fonte única).

Importado pelos scripts em scripts/ como `from _common import ...`
(o diretório do script já está no sys.path ao executá-lo diretamente).
"""

from __future__ import annotations

import hashlib
import io
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FOTOS = ROOT / "data" / "FotosNeoenergia"
REPORTS_DIR = ROOT / "reports"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def coletar_imagens(dirs: list[Path], n: int, seed: int) -> list[Path]:
    """Lista ordenada (determinística) + embaralhamento com RNG próprio."""
    todas = sorted(
        p for d in dirs if d.exists() for p in d.rglob("*") if p.suffix.lower() in EXTS
    )
    if len(todas) < n:
        raise FileNotFoundError(f"Apenas {len(todas)} imagens em {dirs}; necessário {n}.")
    random.Random(seed).shuffle(todas)
    return todas[:n]


def _sha256(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def checar_vazamento(conjunto_a: list[Path], conjunto_b: list[Path]) -> None:
    """Aborta se alguma imagem (por conteúdo, não por nome) estiver nos dois conjuntos."""
    hashes_a = {_sha256(p) for p in conjunto_a}
    colisoes = [p for p in conjunto_b if _sha256(p) in hashes_a]
    if colisoes:
        raise ValueError(
            f"Vazamento de dados: {len(colisoes)} imagens aparecem nos dois conjuntos "
            f"(ex.: {colisoes[0].name})."
        )


def payload_envio(caminho: Path) -> tuple[bytes, str]:
    """Bytes e mime enviados ao /predict. Mantém o formato original de cada arquivo."""
    buf = io.BytesIO()
    with Image.open(caminho) as img:
        if caminho.suffix.lower() in {".jpg", ".jpeg"}:
            img.convert("RGB").save(buf, format="JPEG")
            return buf.getvalue(), "image/jpeg"
        img.save(buf, format="PNG")
        return buf.getvalue(), "image/png"


def features_pixel(caminho: Path) -> tuple[float, float]:
    """(brilho médio, desvio padrão) em escala de cinza, 0–255."""
    import numpy as np

    with Image.open(caminho) as img:
        gray = np.asarray(img.convert("L"), dtype=np.float64)
    return float(gray.mean()), float(gray.std())
