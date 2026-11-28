"""Pré-processa o geonamebase_1 uma única vez: redimensiona e salva em .npy (uint8).

Uso:
    python preprocess.py PASTA_DO_DOWNLOAD PASTA_DE_SAIDA RESOLUCAO [FRACAO]

Exemplo:
    SLURM_CPUS_PER_TASK=8 python preprocess.py ~/geonamebase_raw ~/geonamebase_prep 256

Saídas:
    imagens_<RES>.npy   (N, RES, RES, 3) uint8
    rotulos.npy         (N,) int16, índice da classe
    classes.txt         nome da pasta de cada classe, na ordem dos índices
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

ORIGEM = Path(sys.argv[1]).expanduser()
DESTINO = Path(sys.argv[2]).expanduser()
RES = int(sys.argv[3])
# Opcional: fração de cada classe (ex.: 0.1) para testes rápidos. Sorteio com semente fixa.
FRAC = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0

# cada pasta da raiz é uma classe
classes = sorted(p.name for p in ORIGEM.iterdir()
                 if p.is_dir() and not p.name.startswith("."))
rng = np.random.default_rng(0)
arquivos, rotulos = [], []
for i, c in enumerate(classes):
    da_classe = [f for f in sorted((ORIGEM / c).iterdir())
                 if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if FRAC < 1.0:
        n = max(1, round(len(da_classe) * FRAC))
        da_classe = [da_classe[k] for k in sorted(rng.choice(len(da_classe), n, replace=False))]
    arquivos.extend(da_classe)
    rotulos.extend([i] * len(da_classe))


def carregar(caminho):
    with Image.open(caminho) as img:
        img = img.convert("RGB").resize((RES, RES), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


if __name__ == "__main__":
    DESTINO.mkdir(parents=True, exist_ok=True)
    N = len(arquivos)
    X = np.lib.format.open_memmap(DESTINO / f"imagens_{RES}.npy", mode="w+",
                                  dtype=np.uint8, shape=(N, RES, RES, 3))
    nucleos = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    with Pool(nucleos) as pool:
        for i, arr in enumerate(pool.imap(carregar, arquivos, chunksize=64)):
            X[i] = arr
            if i % 5000 == 0:
                print(f"{i}/{N}", flush=True)
    X.flush()
    y = np.array(rotulos, dtype=np.int16)
    np.save(DESTINO / "rotulos.npy", y)
    (DESTINO / "classes.txt").write_text("\n".join(classes))
    contagem = np.bincount(y)
    print(f"{len(classes)} classes, {N} imagens")
    print(f"imagens por classe: min {contagem.min()}, max {contagem.max()}")
