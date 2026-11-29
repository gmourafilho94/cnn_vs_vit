"""Treino da CNN no geonamebase_1 com telemetria por época.

Uso:
    python train.py --dados CAMINHO/geonamebase_prep --seed 0

Saídas (em --saida):
    run_<modelo>_<seed>_epocas.csv   uma linha por época (tempos, vazão, perda, acurácia, memória)
    run_<modelo>_<seed>_meta.json    configuração, máquina, GPU e resumo final
    run_<modelo>_<seed>_modelo.pt    pesos finais
    run_<modelo>_<seed>_telemetria.csv / _fases.jsonl / _no.json   telemetria de energia (telemetria.py)
"""
import argparse
import csv
import json
import os
import socket
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from telemetria import Telemetria

# ---------------------------------------------------------------- argumentos
p = argparse.ArgumentParser()
p.add_argument("--dados", required=True, help="pasta gerada pelo preprocess.py")
p.add_argument("--modelo", choices=["cnn", "vit"], default="cnn")
p.add_argument("--res", type=int, default=512)
p.add_argument("--stem-stride", type=int, default=2, help="só CNN")
p.add_argument("--patch", type=int, default=32, help="só ViT: 512/32 = 16x16 = 256 tokens")
p.add_argument("--dropout", type=float, default=0.0, help="só ViT; 0 = sem regularização extra, como a CNN")
p.add_argument("--profundidade", type=int, default=9, help="só ViT: 9 blocos = 4,66 M parâmetros, ~ CNN (4,77 M)")
p.add_argument("--ocioso", type=float, default=60, help="segundos de GPU ociosa antes do treino (potência mínima)")
p.add_argument("--seed", type=int, default=0, help="muda a cada repetição")
p.add_argument("--seed-divisao", type=int, default=42, help="FIXA: mesma divisão treino/validação em todos os treinos")
p.add_argument("--epocas", type=int, default=30)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--saida", default="telemetria")
args = p.parse_args()

saida = Path(args.saida)
saida.mkdir(parents=True, exist_ok=True)
prefixo = saida / f"run_{args.modelo}_{args.seed}"

# ---------------------------------------------------------------- reprodutibilidade
torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = "cuda"


# ---------------------------------------------------------------- dados
class Imagens(Dataset):
    """Lê do .npy pré-processado via memmap: sem decodificar JPEG durante o treino.

    O memmap usa o cache de páginas do sistema operacional, então vários jobs
    no mesmo nó compartilham uma única cópia do arquivo na RAM.
    """

    def __init__(self, caminho, indices, rotulos):
        self.caminho, self.indices, self.rotulos = caminho, indices, rotulos
        self.X = None  # aberto dentro de cada worker

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.X is None:
            self.X = np.load(self.caminho, mmap_mode="r")
        j = self.indices[i]
        # cópia (np.array): o memmap é só leitura
        return torch.from_numpy(np.array(self.X[j])), int(self.rotulos[j])


def dividir(y, frac_val=0.1, seed=42):
    """Divisão estratificada: 10% de cada classe vai para validação."""
    rng = np.random.default_rng(seed)
    treino, val = [], []
    for c in np.unique(y):
        ids = rng.permutation(np.where(y == c)[0])
        n = max(1, int(len(ids) * frac_val))
        val.extend(ids[:n])
        treino.extend(ids[n:])
    return np.array(treino), np.array(val)


pasta = Path(args.dados)
arquivo_imagens = pasta / f"imagens_{args.res}.npy"
y = np.load(pasta / "rotulos.npy")
n_classes = int(y.max()) + 1
idx_tr, idx_val = dividir(y, seed=args.seed_divisao)

gerador = torch.Generator().manual_seed(args.seed)  # ordem dos lotes depende da seed
dl_tr = DataLoader(Imagens(arquivo_imagens, idx_tr, y), batch_size=args.batch, shuffle=True,
                   num_workers=args.workers, pin_memory=True, persistent_workers=True,
                   drop_last=True, generator=gerador)
dl_val = DataLoader(Imagens(arquivo_imagens, idx_val, y), batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True, persistent_workers=True)


def preparar(xb):
    """uint8 (B,H,W,3) na CPU -> float normalizado (B,3,H,W) na GPU.

    Transferir uint8 e converter na GPU move 4x menos bytes que mandar float32.
    """
    xb = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    xb = (xb - 0.5) / 0.5
    return xb.contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------- modelo
def bloco(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    def __init__(self, n_classes, stem_stride):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=stem_stride, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        camadas, cin = [], 32
        for c in [32, 64, 128, 256, 512]:
            camadas.append(bloco(cin, c))
            cin = c
        self.features = nn.Sequential(*camadas)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(cin, n_classes))

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


# ViT: arquitetura do outro integrante (6 blocos, dim 192, 3 cabeças), adaptada para
# patch e dropout configuráveis. Única mudança de lógica: num_classes vem do dataset.
class PatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels=3, embed_dim=192):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=192, num_heads=3, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(embed_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, embed_dim), nn.Dropout(dropout))

    def forward(self, x):
        x_norm = self.norm1(x)
        x = x + self.attn(x_norm, x_norm, x_norm, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    def __init__(self, n_classes, img_size, patch_size, embed_dim=192, depth=6, num_heads=3,
                 mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.patch_embedding = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        n = self.patch_embedding.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.patch_embedding(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x)[:, 0])


if args.modelo == "cnn":
    modelo = CNN(n_classes, args.stem_stride)
else:
    modelo = VisionTransformer(n_classes, args.res, args.patch, depth=args.profundidade, dropout=args.dropout)
modelo = modelo.to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epocas)
perda_fn = nn.CrossEntropyLoss()


# ---------------------------------------------------------------- uma época
def rodar(dl, treinar):
    """Percorre um DataLoader e separa o tempo esperando dados do tempo calculando."""
    modelo.train(treinar)
    t_dados = t_calc = 0.0
    soma_perda = acertos = n = 0
    acertos_classe = torch.zeros(n_classes, device=dev)
    total_classe = torch.zeros(n_classes, device=dev)
    inicio = fim = time.perf_counter()
    with torch.set_grad_enabled(treinar):
        for xb, yb in dl:
            t1 = time.perf_counter()
            t_dados += t1 - fim                     # tempo parado esperando o lote

            xb, yb = preparar(xb), yb.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = modelo(xb)
                perda = perda_fn(out, yb)
            if treinar:
                opt.zero_grad(set_to_none=True)
                perda.backward()
                opt.step()
            torch.cuda.synchronize()                # a GPU é assíncrona: espera ela terminar

            fim = time.perf_counter()
            t_calc += fim - t1                      # cópia para a GPU + forward (+ backward)
            soma_perda += perda.item() * len(yb)
            certo = out.argmax(1) == yb
            acertos += certo.sum().item()
            acertos_classe.index_add_(0, yb, certo.float())
            total_classe.index_add_(0, yb, torch.ones_like(certo, dtype=torch.float))
            n += len(yb)
    total = time.perf_counter() - inicio
    return dict(t_total=total, t_dados=t_dados, t_calculo=t_calc, img_s=n / total,
                perda=soma_perda / n, acc=acertos / n,
                # acurácia balanceada: média do acerto de cada classe (classes de 32 e de 9.999 imagens pesam igual)
                acc_bal=(acertos_classe[total_classe > 0] / total_classe[total_classe > 0]).mean().item())


# ---------------------------------------------------------------- metadados
props = torch.cuda.get_device_properties(0)
meta = {
    "args": vars(args),
    "inicio": datetime.now().isoformat(),
    "host": socket.gethostname(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
    "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "gpu_nome": props.name,
    # mesmo formato do nvidia-smi ("GPU-xxxx"), para cruzar direto com o run_*_gpu.csv
    "gpu_uuid": "GPU-" + str(getattr(props, "uuid", "")),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "n_treino": len(idx_tr),
    "n_val": len(idx_val),
    "n_classes": n_classes,
    "n_parametros": sum(p.numel() for p in modelo.parameters()),
}
(prefixo.with_name(prefixo.name + "_meta.json")).write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2), flush=True)

# ---------------------------------------------------------------- treino
colunas = ["epoca", "lr", "t_epoca", "t_dados_tr", "t_calculo_tr", "img_s_tr",
           "perda_tr", "acc_tr", "acc_bal_tr", "t_val", "perda_val", "acc_val", "acc_bal_val", "mem_max_gb"]
arquivo_csv = prefixo.with_name(prefixo.name + "_epocas.csv")

# Telemetria de energia: amostras a 1 s em thread separada + fronteiras de fase com o contador do NVML
tele = Telemetria(prefixo, meta["gpu_uuid"])
tele.salvar_no({"n_parametros": meta["n_parametros"]})
tele.iniciar()
torch.cuda.synchronize()
tele.marcar("idle_baseline")       # GPU alocada e parada: referência de potência mínima (P_min do CCF)
time.sleep(args.ocioso)
t_inicio_treino = time.perf_counter()

with open(arquivo_csv, "w", newline="") as f:
    escritor = csv.DictWriter(f, fieldnames=colunas)
    escritor.writeheader()
    for epoca in range(1, args.epocas + 1):
        torch.cuda.reset_peak_memory_stats()
        lr = opt.param_groups[0]["lr"]
        tele.marcar("train", epoca=epoca)
        tr = rodar(dl_tr, treinar=True)     # rodar() termina com synchronize: fronteira exata
        tele.marcar("val", epoca=epoca)
        va = rodar(dl_val, treinar=False)
        sched.step()
        linha = {
            "epoca": epoca, "lr": lr,
            "t_epoca": tr["t_total"], "t_dados_tr": tr["t_dados"], "t_calculo_tr": tr["t_calculo"],
            "img_s_tr": tr["img_s"], "perda_tr": tr["perda"], "acc_tr": tr["acc"], "acc_bal_tr": tr["acc_bal"],
            "t_val": va["t_total"], "perda_val": va["perda"], "acc_val": va["acc"], "acc_bal_val": va["acc_bal"],
            "mem_max_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        escritor.writerow(linha)
        f.flush()  # se o job cair, as épocas já feitas ficam salvas
        print(f"época {epoca}/{args.epocas} | {tr['t_total']:.0f}s "
              f"(dados {tr['t_dados']:.0f}s) | {tr['img_s']:.0f} img/s | "
              f"acc tr {tr['acc']:.3f} val {va['acc']:.3f} (bal {va['acc_bal']:.3f})", flush=True)

tele.parar()
meta["fim"] = datetime.now().isoformat()
meta["t_treino_total_s"] = time.perf_counter() - t_inicio_treino
meta["acc_val_final"] = linha["acc_val"]
meta["acc_bal_val_final"] = linha["acc_bal_val"]
(prefixo.with_name(prefixo.name + "_meta.json")).write_text(json.dumps(meta, indent=2))
torch.save(modelo.state_dict(), prefixo.with_name(prefixo.name + "_modelo.pt"))
