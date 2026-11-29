"""Análise comparativa CNN × ViT: tabelas, figuras e um guia para o relatório.

Usa só numpy, pandas e matplotlib (+ json da biblioteca padrão). Rode depois do
analise_energia.py, que gera os run_*_energia.json.

Uso:
    python analise_comparativa.py PASTA_DE_SAIDA

Gera em PASTA_DE_SAIDA/relatorio/:
    resumo_execucoes.csv     uma linha por execução (modelo × seed)
    resumo_modelos.csv       média, desvio padrão e n por modelo
    componentes_ccf.csv      energia CCF por componente e fase, por modelo
    epocas_todas.csv         todas as épocas de todas as execuções, com energia acumulada
    fig1_potencia_tempo.png ... fig7_cpu_rapl_ccf.png (a 7 só com RAPL)
    guia_relatorio.md        números-chave, leitura de cada figura e ressalvas
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PASTA = Path(sys.argv[1])
SAIDA = PASTA / "relatorio"
SAIDA.mkdir(exist_ok=True)

# ---------------------------------------------------------------- estilo
# Cor segue o modelo em todas as figuras (paleta categórica validada, slots 1 e 2).
COR = {"cnn": "#257de0", "vit": "#f47230"}
NOME = {"cnn": "CNN", "vit": "ViT"}
TEXTO, TEXTO2, GRADE = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO2, "axes.titlecolor": TEXTO,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "font.size": 9, "lines.linewidth": 2,
})


def salvar(fig, nome):
    fig.savefig(SAIDA / nome, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- leitura
execucoes, epocas, telemetria, fases_todas, comps = [], [], [], [], []
for arq in sorted(PASTA.glob("run_*_energia.json")):
    pref = str(arq)[: -len("_energia.json")]
    en = json.loads(arq.read_text())
    meta = json.loads(Path(pref + "_meta.json").read_text())
    modelo, seed = meta["args"]["modelo"], meta["args"]["seed"]

    fases = pd.read_json(pref + "_fases.jsonl", lines=True)
    fases["modelo"], fases["seed"] = modelo, seed
    fases_todas.append(fases)

    ep = pd.read_csv(pref + "_epocas.csv")
    tr = fases[fases.fase == "train"].set_index("epoca")
    ep["energia_gpu_wh"] = ep.epoca.map(tr.energia_gpu_j) / 3600
    ep["energia_gpu_acum_wh"] = ep.energia_gpu_wh.cumsum()
    ep["t_acum_s"] = ep.epoca.map(tr.dur_s).cumsum()
    ep["modelo"], ep["seed"] = modelo, seed
    epocas.append(ep)

    te = pd.read_csv(pref + "_telemetria.csv")
    te["t_rel_s"] = te.t - te.t.iloc[0]
    te["modelo"], te["seed"] = modelo, seed
    telemetria.append(te)

    f_tr = en["fases"]["train"]
    melhor = ep.loc[ep.acc_bal_val.idxmax()]
    execucoes.append({
        "modelo": modelo, "seed": seed, "gpu": en["gpu"], "n_parametros": meta["n_parametros"],
        "epocas": meta["args"]["epocas"], "batch": meta["args"]["batch"], "res": meta["args"]["res"],
        "n_treino": meta["n_treino"],
        "t_treino_s": f_tr["dur_s"], "img_s_medio": ep.img_s_tr.mean(),
        "energia_gpu_nvml_wh": f_tr["kwh_gpu_nvml"] * 1e3,
        "energia_ccf_total_wh": f_tr["kwh_ccf_total_com_pue"] * 1e3,
        "j_por_imagem_nvml": en["j_por_imagem_nvml"], "j_por_imagem_ccf": en["j_por_imagem_ccf"],
        "potencia_media_w": f_tr["potencia_media_nvml_w"], "p_min_w": en["p_min_w"],
        "u_gpu_medio": f_tr["u_gpu"], "u_vcpu_medio": f_tr["u_vcpu"], "n_vcpu": en["n_vcpu"],
        "mem_pss_gb": f_tr["mem_pss_gb"], "erro_gpu_ccf_pct": f_tr["erro_gpu_ccf_vs_nvml_pct"],
        "acc_val_final": ep.acc_val.iloc[-1], "acc_bal_val_final": ep.acc_bal_val.iloc[-1],
        "melhor_epoca_bal": int(melhor.epoca), "melhor_acc_bal_val": melhor.acc_bal_val,
        "energia_ate_melhor_wh": melhor.energia_gpu_acum_wh,
        "frac_tempo_esperando_dados": ep.t_dados_tr.sum() / ep.t_epoca.sum(),
        # CPU + DRAM medidos pelo RAPL acima da linha de base do nó (NaN quando não há RAPL, ex.: teste local)
        "ccf_cpu_dinamico_wh": f_tr["kwh_ccf_cpu_dinamico"] * 1e3,
        "cpu_rapl_wh": f_tr["rapl"]["kwh_cpu_dram"] * 1e3 if "rapl" in f_tr else np.nan,
        "acima_base_w": f_tr["rapl"]["acima_da_base_w"] if "rapl" in f_tr else np.nan,
        "w_por_vcpu_rapl": (f_tr["rapl"]["w_por_vcpu"] or np.nan) if "rapl" in f_tr else np.nan,
        "base_no_w": en["rapl"]["base_w"] if "rapl" in en else np.nan,
        "deriva_base_w": en["rapl"]["deriva_w"] if "rapl" in en else np.nan,
        "energia_medida_wh": en["kwh_medido_treino"] * 1e3 if "kwh_medido_treino" in en else np.nan,
    })
    for tipo, f in en["fases"].items():
        for comp, kwh in f["kwh_ccf"].items():
            comps.append((modelo, seed, tipo, comp, kwh * 1e3))

if not execucoes:
    sys.exit(f"nenhum run_*_energia.json em {PASTA}: rode antes o analise_energia.py")

res = pd.DataFrame(execucoes).sort_values(["modelo", "seed"])
ep_all = pd.concat(epocas, ignore_index=True)
te_all = pd.concat(telemetria, ignore_index=True)
modelos = [m for m in ["cnn", "vit"] if m in set(res.modelo)]

comp = pd.DataFrame(comps, columns=["modelo", "seed", "fase", "componente", "wh"])

res.to_csv(SAIDA / "resumo_execucoes.csv", index=False)
ep_all.to_csv(SAIDA / "epocas_todas.csv", index=False)
res.drop(columns=["gpu", "seed"]).groupby("modelo").agg(["mean", "std", "count"]).to_csv(SAIDA / "resumo_modelos.csv")
comp_m = comp.groupby(["modelo", "fase", "componente"]).wh.mean().unstack("componente")
comp_m.to_csv(SAIDA / "componentes_ccf.csv")
n_seeds = res.groupby("modelo").size().to_dict()


def media_dp(col, m, fmt="{:.2f}"):
    v = res.loc[res.modelo == m, col]
    s = fmt.format(v.mean())
    return s + (f" ± {fmt.format(v.std(ddof=1))}" if len(v) > 1 else "")


def rotulo(ax, x, y, txt, **kw):
    ax.annotate(txt, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=TEXTO, **kw)


# ---------------------------------------------------------------- fig 1: potência ao longo do tempo
fig, axs = plt.subplots(len(modelos), 1, figsize=(9, 2.6 * len(modelos)), sharex=True, sharey=True)
axs = np.atleast_1d(axs)
for ax, m in zip(axs, modelos):
    te = te_all[(te_all.modelo == m) & (te_all.seed == te_all[te_all.modelo == m].seed.min())]
    for fase, alfa in [("idle_baseline", 0.10), ("val", 0.22)]:
        sel = te.fase == fase
        blocos = (sel != sel.shift()).cumsum()[sel]
        for _, b in te[sel].groupby(blocos):
            ax.axvspan(b.t_rel_s.iloc[0], b.t_rel_s.iloc[-1] + 1, color=TEXTO2, alpha=alfa, lw=0)
    ax.plot(te.t_rel_s, te.gpu_power_w, color=COR[m])
    ax.set_title(f"{NOME[m]} (seed {te.seed.iloc[0]})", loc="left")
    ax.set_ylabel("Potência da GPU (W)")
    ax.set_ylim(bottom=0)
axs[0].text(1, axs[0].get_ylim()[1] * 0.92, "ociosa", fontsize=8, color=TEXTO2)
axs[-1].set_xlabel("Tempo desde o início da telemetria (s)  ·  faixa clara = ociosa, faixa escura = validação")
fig.suptitle("Potência da GPU durante a execução (NVML, 1 amostra/s)", x=0.01, ha="left",
             fontsize=12, fontweight="bold", color=TEXTO)
fig.tight_layout()
salvar(fig, "fig1_potencia_tempo.png")

# ---------------------------------------------------------------- fig 2: energia por componente (CCF) × NVML
ordem = ["gpu", "cpu", "mem", "armazenamento", "rede"]
nome_comp = {"gpu": "GPU", "cpu": "CPU", "mem": "Memória", "armazenamento": "Armazen.", "rede": "Rede"}
tons = {"gpu": "#1b64be", "cpu": "#519ced", "mem": "#84b9f3", "armazenamento": "#b6d5f8", "rede": "#cce3fd"}
fig, ax = plt.subplots(figsize=(8, 1.2 + 0.7 * len(modelos)))
for i, m in enumerate(modelos):
    linha = comp_m.loc[(m, "train")].reindex(ordem).fillna(0)
    esq = 0
    for c in ordem:
        if linha[c] > 0:
            ax.barh(i, linha[c], left=esq, height=0.5, color=tons[c], edgecolor="white", linewidth=2,
                    label=nome_comp[c] if i == 0 else None)
            esq += linha[c]
    pue = res.loc[res.modelo == m, "energia_ccf_total_wh"].mean()
    nvml = res.loc[res.modelo == m, "energia_gpu_nvml_wh"].mean()
    ax.plot(nvml, i, marker="|", ms=22, mew=2.5, color=TEXTO, label="GPU medida (NVML)" if i == 0 else None)
    rotulo(ax, max(esq, nvml), i, f"{esq:.2f} Wh sem PUE · {pue:.2f} Wh com PUE")
ax.set_yticks(range(len(modelos)), [NOME[m] for m in modelos])
ax.invert_yaxis()
ax.set_xlabel("Energia do treino (Wh), média das seeds")
ax.set_xlim(right=ax.get_xlim()[1] * 1.45)
ax.grid(axis="y", visible=False)
ax.legend(ncol=6, loc="upper left", bbox_to_anchor=(0, -0.35), markerscale=0.5)
ax.set_title("Energia estimada pelo CCF, por componente, comparada à GPU medida", loc="left")
salvar(fig, "fig2_energia_componentes.png")

# ---------------------------------------------------------------- fig 3: acurácia × energia acumulada
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for ax, col, tit in [(axs[0], "acc_val", "Acurácia de validação (geral)"),
                     (axs[1], "acc_bal_val", "Acurácia de validação (balanceada)")]:
    for m in modelos:
        d = ep_all[ep_all.modelo == m].groupby("epoca")[["energia_gpu_acum_wh", col]].agg(["mean", "std"])
        x, y = d[("energia_gpu_acum_wh", "mean")], d[(col, "mean")] * 100
        ax.plot(x, y, color=COR[m], marker="o", ms=5, label=NOME[m])
        if n_seeds[m] > 1:
            e = d[(col, "std")] * 100
            ax.fill_between(x, y - e, y + e, color=COR[m], alpha=0.15, lw=0)
        rotulo(ax, x.iloc[-1], y.iloc[-1], f"{NOME[m]} {y.iloc[-1]:.1f}%")
    ax.set_title(tit, loc="left")
    ax.set_xlabel("Energia acumulada da GPU no treino (Wh, NVML)")
    ax.set_ylabel("%")
    ax.set_ylim(bottom=0)
axs[1].axhline(100 / 90, color=TEXTO2, lw=1, ls="--")
axs[1].text(axs[1].get_xlim()[0], 100 / 90, " acaso (1/90)", va="bottom", fontsize=8, color=TEXTO2)
axs[0].legend(loc="upper left")
fig.tight_layout()
salvar(fig, "fig3_acuracia_energia.png")

# ---------------------------------------------------------------- fig 4: erro do CCF na GPU por fase
fases_ord = ["idle_baseline", "train", "val"]
erros = []
for arq in sorted(PASTA.glob("run_*_energia.json")):
    en = json.loads(arq.read_text())
    m = en["execucao"].split("_")[1]
    for f in fases_ord:
        if f in en["fases"]:
            erros.append((m, f, en["fases"][f]["erro_gpu_ccf_vs_nvml_pct"]))
er = pd.DataFrame(erros, columns=["modelo", "fase", "erro"]).groupby(["fase", "modelo"]).erro.mean()
fig, ax = plt.subplots(figsize=(7, 3.2))
larg = 0.36
for j, m in enumerate(modelos):
    xs = np.arange(len(fases_ord)) + (j - (len(modelos) - 1) / 2) * (larg + 0.04)
    ys = [er.get((f, m), np.nan) for f in fases_ord]
    ax.bar(xs, ys, width=larg, color=COR[m], label=NOME[m])
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:+.0f}%", (x, y), xytext=(0, 3 if y >= 0 else -11), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXTO)
ax.axhline(0, color=TEXTO2, lw=1)
lo, hi = ax.get_ylim()
ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.08 * (hi - lo))   # espaço para os rótulos
ax.set_xticks(range(len(fases_ord)), ["Ociosa", "Treino", "Validação"])
ax.set_ylabel("(CCF − NVML) / NVML (%)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
ax.set_title("Erro da estimativa CCF para a energia da GPU, por fase", loc="left")
salvar(fig, "fig4_erro_ccf_gpu.png")

# ---------------------------------------------------------------- fig 5: eficiência (painéis separados, sem eixo duplo)
metricas = [("j_por_imagem_nvml", "J por imagem de treino (GPU, NVML)", "{:.2f}"),
            ("img_s_medio", "Imagens por segundo no treino", "{:.0f}"),
            ("potencia_media_w", "Potência média da GPU no treino (W)", "{:.0f}")]
fig, axs = plt.subplots(1, 3, figsize=(10, 2.6))
for ax, (col, tit, fmt) in zip(axs, metricas):
    for i, m in enumerate(modelos):
        v = res.loc[res.modelo == m, col]
        ax.barh(i, v.mean(), height=0.5, color=COR[m],
                xerr=v.std(ddof=1) if len(v) > 1 else None, ecolor=TEXTO2)
        rotulo(ax, v.mean(), i, fmt.format(v.mean()))
    ax.set_yticks(range(len(modelos)), [NOME[m] for m in modelos])
    ax.invert_yaxis()
    ax.set_xlim(right=ax.get_xlim()[1] * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_title(tit, loc="left", fontsize=9)
fig.suptitle("Eficiência do treino", x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXTO)
fig.tight_layout()
salvar(fig, "fig5_eficiencia.png")

# ---------------------------------------------------------------- fig 6: tempo esperando dados × calculando
fig, axs = plt.subplots(1, len(modelos), figsize=(10, 3), sharey=True)
axs = np.atleast_1d(axs)
for ax, m in zip(axs, modelos):
    d = ep_all[ep_all.modelo == m].groupby("epoca")[["t_calculo_tr", "t_dados_tr"]].mean()
    ax.bar(d.index, d.t_calculo_tr, color=COR[m], edgecolor="white", linewidth=2, label="Calculando")
    ax.bar(d.index, d.t_dados_tr, bottom=d.t_calculo_tr, color=TEXTO2, edgecolor="white", linewidth=2,
           label="Esperando dados")
    ax.set_title(NOME[m], loc="left")
    ax.set_xlabel("Época")
    ax.set_xticks(d.index)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("Tempo de treino na época (s)")
axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2)
fig.suptitle("Para onde vai o tempo de cada época", x=0.01, ha="left", fontsize=12,
             fontweight="bold", color=TEXTO)
fig.tight_layout()
salvar(fig, "fig6_tempo_dados_calculo.png")

# ---------------------------------------------------------------- fig 7: CPU medida (RAPL) × estimada (CCF)
tem_rapl = res.cpu_rapl_wh.notna().any()
if tem_rapl:
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.2 + 0.5 * len(modelos)))
    for i, m in enumerate(modelos):
        d = res[res.modelo == m]
        for j, (col, rot, alfa) in enumerate([("cpu_rapl_wh", "Medida (RAPL, acima da base)", 1.0),
                                               ("ccf_cpu_dinamico_wh", "Estimada (CCF, parte dinâmica)", 0.35)]):
            y = i + (j - 0.5) * 0.36
            axs[0].barh(y, d[col].mean(), height=0.32, color=COR[m], alpha=alfa, edgecolor="white", linewidth=2,
                        xerr=d[col].std(ddof=1) if len(d) > 1 else None, error_kw={"ecolor": TEXTO2, "lw": 1})
            rotulo(axs[0], d[col].mean(), y, f"{d[col].mean():.2f} Wh · {rot}")
        wv = d.w_por_vcpu_rapl
        axs[1].scatter(wv, np.full(len(wv), i), s=60, color=COR[m], edgecolor="white", linewidth=2, zorder=3)
        axs[1].annotate(f"{wv.mean():.1f} W/vCPU", (wv.max(), i), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXTO)
    ccf_w = 2.2822 - 0.7391      # parte dinâmica do CCF por vCPU (configs/energy.yaml, EPYC 4ª ger.)
    axs[1].axvline(ccf_w, color=TEXTO2, lw=1, ls="--")
    axs[1].annotate(f"CCF: {ccf_w:.2f}", (ccf_w, 1.0), xycoords=("data", "axes fraction"), xytext=(4, -2),
                    textcoords="offset points", fontsize=8, color=TEXTO2, va="top")
    for ax in axs:
        ax.set_yticks(range(len(modelos)), [NOME[m] for m in modelos])
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    axs[0].set_xlim(right=axs[0].get_xlim()[1] * 2.2)
    axs[0].set_xlabel("Energia de CPU + DRAM no treino (Wh)")
    axs[0].set_title("Energia de CPU: medida × estimada", loc="left")
    axs[1].set_xlim(0, max(res.w_por_vcpu_rapl.max() * 1.35, 4))
    axs[1].set_ylim(len(modelos) - 0.5, -0.5)
    axs[1].set_xlabel("W por vCPU ocupada (cada ponto = uma seed)")
    axs[1].set_title("Custo de cada vCPU no nó", loc="left")
    fig.tight_layout()
    salvar(fig, "fig7_cpu_rapl_ccf.png")

# ---------------------------------------------------------------- guia para o relatório
a, b = (modelos + [None])[:2]
r = res.groupby("modelo").mean(numeric_only=True)
linhas = [
    "# Guia para o relatório: CNN × ViT",
    "",
    f"Gerado por `analise_comparativa.py` a partir de `{PASTA}`. "
    f"Execuções: {', '.join(f'{NOME[m]} n={n_seeds[m]}' for m in modelos)}. "
    f"GPU: {res.gpu.iloc[0]}. Resolução {res.res.iloc[0]}, lote {res.batch.iloc[0]}, "
    f"{res.epocas.iloc[0]} épocas, {res.n_treino.iloc[0]} imagens de treino.",
    "",
]
if any(n < 3 for n in n_seeds.values()):
    linhas += ["> **Atenção:** com menos de 3 seeds por modelo não há desvio padrão confiável. "
               "Os números abaixo servem para validar o pipeline, não para conclusões.", ""]
linhas += ["## 1. Números-chave", "", "| Métrica | " + " | ".join(NOME[m] for m in modelos) + " |",
           "|---|" + "---|" * len(modelos)]
for col, nome, fmt in [
    ("n_parametros", "Parâmetros", "{:,.0f}"),
    ("t_treino_s", "Tempo de treino (s)", "{:.0f}"),
    ("energia_gpu_nvml_wh", "Energia da GPU no treino, NVML (Wh)", "{:.2f}"),
    ("energia_ccf_total_wh", "Energia total CCF com PUE (Wh)", "{:.2f}"),
    ("j_por_imagem_nvml", "J por imagem (GPU, NVML)", "{:.3f}"),
    ("img_s_medio", "Imagens/s", "{:.0f}"),
    ("potencia_media_w", "Potência média da GPU (W)", "{:.0f}"),
    ("u_gpu_medio", "Uso médio da GPU", "{:.0%}"),
    ("u_vcpu_medio", "vCPUs usadas em média", "{:.1f}"),
    ("erro_gpu_ccf_pct", "Erro CCF × NVML na GPU, treino (%)", "{:+.1f}"),
    ("acc_val_final", "Acurácia de validação final", "{:.1%}"),
    ("acc_bal_val_final", "Acurácia balanceada final", "{:.1%}"),
    ("melhor_epoca_bal", "Época da melhor acurácia balanceada", "{:.0f}"),
    ("energia_ate_melhor_wh", "Energia da GPU até essa época (Wh)", "{:.2f}"),
    ("frac_tempo_esperando_dados", "Fração do tempo esperando dados", "{:.1%}"),
] + ([
    ("cpu_rapl_wh", "CPU + DRAM no treino, RAPL acima da base (Wh)", "{:.2f}"),
    ("ccf_cpu_dinamico_wh", "CPU no treino, CCF parte dinâmica (Wh)", "{:.2f}"),
    ("w_por_vcpu_rapl", "W por vCPU ocupada (RAPL)", "{:.1f}"),
    ("acima_base_w", "Potência do nó acima da base no treino (W)", "{:.1f}"),
    ("base_no_w", "Linha de base do nó (W)", "{:.1f}"),
    ("deriva_base_w", "Deriva da base, depois − antes (W)", "{:+.1f}"),
    ("energia_medida_wh", "Energia medida no treino, NVML + RAPL (Wh)", "{:.2f}"),
] if tem_rapl else []):
    linhas.append(f"| {nome} | " + " | ".join(media_dp(col, m, fmt) for m in modelos) + " |")
linhas.append("")
if b:
    razao = r.loc[b, "j_por_imagem_nvml"] / r.loc[a, "j_por_imagem_nvml"]
    dparam = 100 * (r.loc[b, "n_parametros"] / r.loc[a, "n_parametros"] - 1)
    linhas += [
        "## 2. Achados para discutir", "",
        f"- **Equilíbrio de parâmetros:** {NOME[b]} tem {dparam:+.1f}% de parâmetros em relação à {NOME[a]}.",
        f"- **Energia por imagem:** {NOME[b]} gasta {razao:.2f}× a energia de GPU por imagem da {NOME[a]} "
        f"({r.loc[b, 'j_por_imagem_nvml']:.3f} × {r.loc[a, 'j_por_imagem_nvml']:.3f} J). "
        "Com parâmetros iguais, a diferença vem do custo de cálculo de cada arquitetura (FLOPs, padrão de acesso à memória).",
        f"- **Desbalanceamento:** a acurácia geral ({NOME[a]} {r.loc[a, 'acc_val_final']:.1%}, "
        f"{NOME[b]} {r.loc[b, 'acc_val_final']:.1%}) é bem maior que a balanceada "
        f"({r.loc[a, 'acc_bal_val_final']:.1%} e {r.loc[b, 'acc_bal_val_final']:.1%}). "
        "Os modelos acertam sobretudo as classes grandes.",
        f"- **Validade do CCF na GPU:** no treino, o erro foi {r.loc[a, 'erro_gpu_ccf_pct']:+.1f}% ({NOME[a]}) e "
        f"{r.loc[b, 'erro_gpu_ccf_pct']:+.1f}% ({NOME[b]}). Ver a fig. 4 para as fases ociosa e de validação.",
        f"- **CPU reservada × usada:** usou-se em média {r.loc[a, 'u_vcpu_medio']:.1f} e "
        f"{r.loc[b, 'u_vcpu_medio']:.1f} das {int(r.loc[a, 'n_vcpu'])} vCPUs alocadas; no CCF, a parcela mínima "
        "por vCPU reservada domina o termo de CPU.",
    ]
    if tem_rapl:
        linhas += [
            f"- **CPU medida × CCF:** o RAPL atribui {r.loc[a, 'cpu_rapl_wh']:.2f} Wh ({NOME[a]}) e "
            f"{r.loc[b, 'cpu_rapl_wh']:.2f} Wh ({NOME[b]}) de CPU + DRAM ao treino, contra "
            f"{r.loc[a, 'ccf_cpu_dinamico_wh']:.2f} e {r.loc[b, 'ccf_cpu_dinamico_wh']:.2f} Wh da parte dinâmica do CCF "
            f"({r.loc[a, 'w_por_vcpu_rapl']:.1f} e {r.loc[b, 'w_por_vcpu_rapl']:.1f} W por vCPU ocupada, contra "
            f"{2.2822 - 0.7391:.2f} W do CCF). Ver a fig. 7.",
            f"- **CPU em relação à GPU:** {100 * r.loc[a, 'cpu_rapl_wh'] / r.loc[a, 'energia_gpu_nvml_wh']:.0f}% "
            f"({NOME[a]}) e {100 * r.loc[b, 'cpu_rapl_wh'] / r.loc[b, 'energia_gpu_nvml_wh']:.0f}% ({NOME[b]}).",
        ]
    linhas += [""]
linhas += [
    "## 3. Figuras e o que cada uma sustenta", "",
    "| Figura | Pergunta que responde | Seção sugerida |", "|---|---|---|",
    "| `fig1_potencia_tempo.png` | Como a potência se comporta na fase ociosa, no treino e na validação? | Metodologia (fases) |",
    "| `fig2_energia_componentes.png` | Qual componente domina a energia? O CCF bate com a GPU medida? | Resultados: energia |",
    "| `fig3_acuracia_energia.png` | Quanta energia cada modelo gasta para chegar a certa acurácia? | Resultados: custo × qualidade |",
    "| `fig4_erro_ccf_gpu.png` | O modelo linear do CCF serve para GPU? Em que fase erra mais? | Discussão: validade do método |",
    "| `fig5_eficiencia.png` | Energia por imagem, vazão e potência lado a lado | Resultados: eficiência |",
    "| `fig6_tempo_dados_calculo.png` | O pipeline de dados limita o treino? | Metodologia (validade da medição) |",
] + (["| `fig7_cpu_rapl_ccf.png` | A estimativa de CPU do CCF bate com a medida no nó? | Discussão: validade do método |"]
     if tem_rapl else []) + [
    "",
    "## 4. Estrutura sugerida", "",
    "1. **Introdução:** custo energético de treinar redes; pergunta CNN × ViT com parâmetros equilibrados.",
    "2. **Metodologia:** dataset (desbalanceamento, atalhos visuais), arquiteturas, receita comum, "
    "infraestrutura (NPAD, nó compartilhado, `%1`), telemetria (fig. 1, fig. 6), CCF + termo de GPU, NVML como referência.",
    "3. **Resultados:** energia total e por componente (fig. 2), eficiência (fig. 5), acurácia × energia (fig. 3).",
    "4. **Discussão:** erro do CCF na GPU (fig. 4); desbalanceamento e acurácia balanceada; atalhos; energia gasta depois da melhor época.",
    "5. **Ameaças à validade:** ver seção 5.",
    "6. **Conclusão.**",
    "",
    "## 5. Ressalvas a declarar", "",
    "- Nó compartilhado (sem `--exclusive`): a CPU é a potência do nó acima da linha de base "
    "(janelas sem treino antes e depois de cada execução); variações dos vizinhos durante o treino viram ruído, "
    "reduzido pela média das seeds. A deriva da base está na tabela 1.",
    "- O termo de rede do CCF ficou fora: os contadores do nó medem o tráfego dos vizinhos; "
    "o treino lê o `.npy` do cache de páginas, aquecido antes da medição (a leitura inicial do disco de rede não entra).",
    "- Fora da medição também: o preprocess e a parte estática do nó (base), que é dividida com os outros jobs.",
    "- Memória no CCF usa PSS, que inclui as páginas do `.npy` lidas por memmap.",
    "- `P_max` do CCF vem do TDP do `energy.yaml` só quando a GPU é a do yaml; senão usa o limite de potência do NVML.",
    "- Carbono (ONS) ainda não calculado.",
    "- Vazamento leve entre treino e validação: imagens do mesmo prefixo (mesmo lugar) podem cair nos dois lados.",
]
(SAIDA / "guia_relatorio.md").write_text("\n".join(linhas) + "\n")
print(f"relatório em {SAIDA}/")
for f in sorted(SAIDA.iterdir()):
    print("  ", f.name)
