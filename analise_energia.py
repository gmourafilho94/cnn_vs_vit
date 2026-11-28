"""Energia de cada execução a partir da telemetria bruta (CCF + termo de GPU), comparada ao NVML.

Uso:
    python analise_energia.py PASTA_DE_SAIDA [--energia configs/energy.yaml]

Lê run_<modelo>_<seed>_{fases.jsonl,telemetria.csv,no.json,meta.json} e grava
run_<modelo>_<seed>_energia.json + um resumo na tela. O carbono (ONS) ainda não está aqui.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml

p = argparse.ArgumentParser()
p.add_argument("pasta")
p.add_argument("--energia", default=Path(__file__).parent / "configs" / "energy.yaml")
args = p.parse_args()
K = yaml.safe_load(open(args.energia))


def media(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def analisar(prefixo):
    fases = [json.loads(l) for l in open(f"{prefixo}_fases.jsonl")]
    no = json.load(open(f"{prefixo}_no.json"))
    meta = json.load(open(f"{prefixo}_meta.json"))
    amostras = defaultdict(list)
    with open(f"{prefixo}_telemetria.csv") as f:
        for r in csv.DictReader(f):
            amostras[r["fase"]].append({k: (float(v) if k != "fase" else v) for k, v in r.items()})

    # P_min: potência média medida com a GPU ociosa; P_max: TDP do yaml, se for a GPU do yaml
    idle = amostras.get("idle_baseline", [])
    p_min = media([a["gpu_power_w"] for a in idle]) if idle else K["gpu"]["min_w_fallback"]
    if K["gpu"]["model"].split()[1] in no["gpu_nome"]:          # "H100" em "NVIDIA H100 80GB HBM3"
        p_max, origem_pmax = K["gpu"]["max_w"], "energy.yaml"
    else:
        p_max, origem_pmax = no["gpu_limite_potencia_w"], f"limite do NVML ({no['gpu_nome']})"

    a = meta["args"]
    npy = Path(a["dados"]) / f"imagens_{a['res']}.npy"
    armaz_tb = (npy.stat().st_size if npy.exists() else 0) / 1e12
    n_vcpu = no["vcpus_alocadas"]

    por_tipo = {}
    for tipo in ["idle_baseline", "train", "val"]:
        ocorr = [f for f in fases if f["fase"] == tipo]
        if not ocorr:
            continue
        am = amostras.get(tipo, [])
        t_h = sum(f["dur_s"] for f in ocorr) / 3600
        u_vcpu = media([x["proc_cpu_pct"] for x in am]) / 100      # 250% -> 2,5 vCPUs
        mem_gb = media([x["proc_pss_gb"] for x in am])
        u_gpu = media([x["gpu_util_pct"] for x in am]) / 100
        rede_gb = 0.0
        for f in ocorr:      # limite superior: contadores do nó inteiro
            dentro = [x for x in am if f["inicio"] <= x["t"] <= f["fim"]]
            if len(dentro) >= 2:
                rede_gb += (dentro[-1]["node_net_sent_b"] - dentro[0]["node_net_sent_b"]
                            + dentro[-1]["node_net_recv_b"] - dentro[0]["node_net_recv_b"]) / 1e9
        e = {
            "cpu": (K["cpu"]["vcpu_min_w"] * n_vcpu + (K["cpu"]["vcpu_max_w"] - K["cpu"]["vcpu_min_w"]) * u_vcpu) * t_h / 1000,
            "mem": K["memory"]["kwh_per_gb_hour"] * mem_gb * t_h,
            "gpu": (p_min + (p_max - p_min) * u_gpu) * t_h / 1000,
            "armazenamento": K["storage"]["kwh_per_tb_hour"] * armaz_tb * t_h,
            "rede": K["network"]["kwh_per_gb"] * rede_gb,
        }
        total = sum(e.values()) * K["datacenter"]["pue"]
        gpu_nvml = sum(f["energia_gpu_j"] for f in ocorr) / 3.6e6
        por_tipo[tipo] = {
            "ocorrencias": len(ocorr), "dur_s": t_h * 3600, "amostras": len(am),
            "u_vcpu": u_vcpu, "mem_pss_gb": mem_gb, "u_gpu": u_gpu, "rede_gb": rede_gb,
            "kwh_ccf": e, "kwh_ccf_total_com_pue": total,
            "kwh_gpu_nvml": gpu_nvml, "potencia_media_nvml_w": gpu_nvml * 3.6e6 / (t_h * 3600),
            "erro_gpu_ccf_vs_nvml_pct": 100 * (e["gpu"] - gpu_nvml) / gpu_nvml if gpu_nvml else None,
        }
    res = {"execucao": Path(prefixo).name, "gpu": no["gpu_nome"], "p_min_w": p_min, "p_max_w": p_max,
           "origem_p_max": origem_pmax, "n_vcpu": n_vcpu, "armazenamento_tb": armaz_tb,
           "pue": K["datacenter"]["pue"], "fases": por_tipo,
           "n_img_treino_processadas": meta["n_treino"] // a["batch"] * a["batch"] * a["epocas"]}
    tr = por_tipo.get("train")
    if tr:
        res["j_por_imagem_nvml"] = tr["kwh_gpu_nvml"] * 3.6e6 / res["n_img_treino_processadas"]
        res["j_por_imagem_ccf"] = tr["kwh_ccf_total_com_pue"] * 3.6e6 / res["n_img_treino_processadas"]
    Path(f"{prefixo}_energia.json").write_text(json.dumps(res, indent=2))
    return res


for fases in sorted(Path(args.pasta).glob("run_*_fases.jsonl")):
    r = analisar(str(fases)[: -len("_fases.jsonl")])
    print(f"\n== {r['execucao']} | {r['gpu']} | P_min {r['p_min_w']:.1f} W (medida) | "
          f"P_max {r['p_max_w']:.0f} W ({r['origem_p_max']}) | {r['n_vcpu']} vCPUs")
    print(f"{'fase':<14}{'dur s':>8}{'amostras':>9}{'vCPU':>6}{'PSS GB':>8}{'U gpu':>7}"
          f"{'CPU Wh':>8}{'mem Wh':>8}{'GPU Wh':>8}{'NVML Wh':>9}{'erro GPU':>9}{'total Wh':>9}")
    for tipo, f in r["fases"].items():
        e = f["kwh_ccf"]
        erro = f"{f['erro_gpu_ccf_vs_nvml_pct']:+.0f}%" if f["erro_gpu_ccf_vs_nvml_pct"] is not None else "-"
        print(f"{tipo:<14}{f['dur_s']:>8.0f}{f['amostras']:>9}{f['u_vcpu']:>6.1f}{f['mem_pss_gb']:>8.1f}"
              f"{f['u_gpu']:>7.0%}{e['cpu']*1e3:>8.2f}{e['mem']*1e3:>8.3f}{e['gpu']*1e3:>8.2f}"
              f"{f['kwh_gpu_nvml']*1e3:>9.2f}{erro:>9}{f['kwh_ccf_total_com_pue']*1e3:>9.2f}")
    if "j_por_imagem_nvml" in r:
        print(f"treino: {r['j_por_imagem_nvml']:.2f} J/imagem (GPU, NVML) | "
              f"{r['j_por_imagem_ccf']:.2f} J/imagem (CCF total com PUE)")
