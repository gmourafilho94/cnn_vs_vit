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


def ler_rapl(prefixo):
    """Série de potência do nó (soma dos pacotes de CPU + DRAM, RAPL) e marcas de tempo do treino.sbatch.

    Devolve (série [(t_ini, t_fim, W)], marcas {evento: t}) ou None se não houver RAPL (ex.: teste local).
    """
    arq, faixa, marcas = (Path(f"{prefixo}_{s}.csv") for s in ("rapl", "rapl_faixa", "marcas"))
    if not (arq.exists() and faixa.exists() and marcas.exists()):
        return None
    linhas = list(csv.reader(open(arq)))
    cab, zonas = linhas[0], linhas[0][1:]
    if not zonas:
        return None
    maxr = dict(l.strip().rsplit(",", 1) for l in open(faixa) if l.strip())
    dados = [[float(x) for x in l] for l in linhas[1:] if len(l) == len(cab)]   # última linha pode estar cortada
    serie = []
    for a, b in zip(dados, dados[1:]):
        j = 0.0
        for k, z in enumerate(zonas, 1):
            d = b[k] - a[k]
            j += (d + int(maxr[z]) if d < 0 else d) / 1e6     # contador volta a zero em max_energy_range_uj
        serie.append((a[0], b[0], j / (b[0] - a[0])))
    m = {ev: float(t) for t, ev in (l.strip().split(",", 1) for l in list(open(marcas))[1:] if l.strip())}
    return serie, m


def potencia_media(serie, janelas):
    """Potência média do nó nos intervalos dados, ponderada pela sobreposição com cada amostra."""
    e = t = 0.0
    for ini, fim in janelas:
        for a, b, w in serie:
            s = min(b, fim) - max(a, ini)
            if s > 0:
                e, t = e + w * s, t + s
    return e / t if t else float("nan")


def custo_telemetria(amostras):
    """Segundos de CPU gastos por amostra, por GB de RSS, lendo o PSS (memory_full_info).

    O PSS vem de /proc/<pid>/smaps, que percorre as tabelas de páginas: o custo cresce com a memória
    mapeada. No NPAD (job 2298392), com o .npy de 79 GB mapeado em 13 processos, cada amostra levava
    ~4 s e a thread de telemetria ocupava uma vCPU inteira, que entra no psutil e no RAPL do treino.
    Quando a amostra atrasa (intervalo > 1,5 s), a thread passou o intervalo inteiro lendo:
    custo = intervalo / RSS. A mediana dessas razões dá o custo por GB da execução.
    """
    xs = sorted((x for v in amostras.values() for x in v), key=lambda x: x["t"])
    r = [(b["t"] - a["t"]) / b["proc_rss_gb"] for a, b in zip(xs, xs[1:])
         if b["t"] - a["t"] > 1.5 and b["proc_rss_gb"] > 0]
    return sorted(r)[len(r) // 2] if len(r) >= 5 else 0.0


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

    # Linha de base do nó (RAPL): média das janelas sem treino antes e depois desta execução
    rapl = ler_rapl(prefixo)
    base = None
    if rapl:
        serie, mc = rapl
        antes = potencia_media(serie, [(mc["base_antes_inicio"], mc["base_antes_fim"])])
        depois = potencia_media(serie, [(mc["base_depois_inicio"], mc["base_depois_fim"])])
        base = (antes + depois) / 2
        base_info = {"base_antes_w": antes, "base_depois_w": depois, "base_w": base,
                     "deriva_w": depois - antes, "janela_s": mc["base_antes_fim"] - mc["base_antes_inicio"]}

    k_tele = custo_telemetria(amostras)      # s de CPU por GB de RSS em cada amostra (0 = sem atraso)

    por_tipo = {}
    for tipo in ["idle_baseline", "train", "val"]:
        ocorr = [f for f in fases if f["fase"] == tipo]
        if not ocorr:
            continue
        am = amostras.get(tipo, [])
        t_h = sum(f["dur_s"] for f in ocorr) / 3600
        u_bruto = media([x["proc_cpu_pct"] for x in am]) / 100     # 250% -> 2,5 vCPUs
        # desconta a vCPU da própria telemetria: ocupação = custo da leitura / intervalo de 1 s (máx. 1)
        u_tele = media([min(1.0, k_tele * x["proc_rss_gb"]) for x in am]) if k_tele else 0.0
        u_vcpu = max(0.0, u_bruto - u_tele)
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
            # contadores do nó inteiro: num nó compartilhado medem o tráfego dos vizinhos (~4 GB/min no
            # gpunode5 com a GPU parada). O treino lê do cache de páginas, então só entra se o yaml pedir.
            "rede": K["network"]["kwh_per_gb"] * rede_gb if K["network"].get("usar_contador_do_no") else 0.0,
        }
        total = sum(e.values()) * K["datacenter"]["pue"]
        gpu_nvml = sum(f["energia_gpu_j"] for f in ocorr) / 3.6e6
        por_tipo[tipo] = {
            "ocorrencias": len(ocorr), "dur_s": t_h * 3600, "amostras": len(am),
            "u_vcpu": u_vcpu, "u_vcpu_bruto": u_bruto, "u_vcpu_telemetria": u_tele, "mem_pss_gb": mem_gb, "u_gpu": u_gpu, "rede_no_gb": rede_gb,
            "kwh_ccf": e, "kwh_ccf_total_com_pue": total,
            "kwh_gpu_nvml": gpu_nvml, "potencia_media_nvml_w": gpu_nvml * 3.6e6 / (t_h * 3600),
            "erro_gpu_ccf_vs_nvml_pct": 100 * (e["gpu"] - gpu_nvml) / gpu_nvml if gpu_nvml else None,
            # parte do CCF que depende do uso (comparável ao acréscimo medido pelo RAPL)
            "kwh_ccf_cpu_dinamico": (K["cpu"]["vcpu_max_w"] - K["cpu"]["vcpu_min_w"]) * u_vcpu * t_h / 1000,
        }
        if base is not None:
            p = potencia_media(serie, [(f["inicio"], f["fim"]) for f in ocorr])
            delta_bruto = p - base
            # tira a parte da telemetria supondo o mesmo custo em W para cada vCPU ocupada
            delta = delta_bruto * u_vcpu / u_bruto if u_bruto > 0.1 else delta_bruto
            por_tipo[tipo]["rapl"] = {
                "potencia_no_w": p, "acima_da_base_bruto_w": delta_bruto, "acima_da_base_w": delta,
                "kwh_cpu_dram": delta * t_h / 1000,          # energia de CPU + DRAM atribuída a este treino
                "w_por_vcpu": delta / u_vcpu if u_vcpu > 0.1 else None,
            }
    res = {"execucao": Path(prefixo).name, "gpu": no["gpu_nome"], "p_min_w": p_min, "p_max_w": p_max,
           "origem_p_max": origem_pmax, "n_vcpu": n_vcpu, "armazenamento_tb": armaz_tb,
           "pue": K["datacenter"]["pue"], "fases": por_tipo, "custo_telemetria_s_por_gb": k_tele,
           "n_img_treino_processadas": meta["n_treino"] // a["batch"] * a["batch"] * a["epocas"]}
    if base is not None:
        res["rapl"] = base_info
    tr = por_tipo.get("train")
    if tr:
        res["j_por_imagem_nvml"] = tr["kwh_gpu_nvml"] * 3.6e6 / res["n_img_treino_processadas"]
        res["j_por_imagem_ccf"] = tr["kwh_ccf_total_com_pue"] * 3.6e6 / res["n_img_treino_processadas"]
        if "rapl" in tr:
            # energia medida: GPU (NVML) + CPU e DRAM acima da base (RAPL); memória e rede ficam no CCF
            med = tr["kwh_gpu_nvml"] + tr["rapl"]["kwh_cpu_dram"]
            res["kwh_medido_treino"] = med
            res["kwh_medido_treino_com_pue"] = med * K["datacenter"]["pue"]
            res["j_por_imagem_medido"] = med * 3.6e6 / res["n_img_treino_processadas"]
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
    if r["custo_telemetria_s_por_gb"]:
        print(f"telemetria (leitura do PSS): {r['custo_telemetria_s_por_gb'] * 1e3:.1f} ms por GB de RSS -> "
              + ", ".join(f"{t} {f['u_vcpu_telemetria']:.2f} de {f['u_vcpu_bruto']:.2f} vCPU"
                          for t, f in r["fases"].items()) + " (descontado)")
    if "rapl" in r:
        b = r["rapl"]
        print(f"RAPL do nó: base {b['base_w']:.1f} W (antes {b['base_antes_w']:.1f}, depois {b['base_depois_w']:.1f}, "
              f"deriva {b['deriva_w']:+.1f} W, janelas de {b['janela_s']:.0f} s)")
        for tipo, f in r["fases"].items():
            x = f["rapl"]
            wv = f"{x['w_por_vcpu']:.1f} W/vCPU" if x["w_por_vcpu"] else "-"
            print(f"  {tipo:<14}{x['potencia_no_w']:>7.1f} W  acima da base {x['acima_da_base_w']:+6.1f} W"
                  f" (bruto {x['acima_da_base_bruto_w']:+5.1f})  {wv:>13}"
                  f"  CPU+DRAM {x['kwh_cpu_dram']*1e3:6.2f} Wh  (CCF CPU dinâmico {f['kwh_ccf_cpu_dinamico']*1e3:5.2f} Wh)")
        print(f"treino medido (NVML + RAPL): {r['kwh_medido_treino']*1e3:.2f} Wh | {r['j_por_imagem_medido']:.2f} J/imagem")
    else:
        print("RAPL: sem dados (fora do NPAD ou execução sem janelas de base)")
