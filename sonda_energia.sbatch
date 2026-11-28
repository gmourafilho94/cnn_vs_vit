#!/bin/bash
#SBATCH --job-name=sonda-energia
#SBATCH --partition=gpu-4-h200   # gpu-8-h100 em manutenção; H200 testada (RAPL legível)
#SBATCH --gres=gpu:1                 # mesma alocação do treino, para testar o mesmo nó
#SBATCH --cpus-per-task=8
#SBATCH --mem=4G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x_%j.out
#
# Sonda: quais fontes de energia de CPU (e do nó) um usuário comum consegue ler no nó de computação?
# Seção 5 calibra o RAPL: pulsos de carga e repouso alternados dão o custo em W por vCPU ocupada.
# Não precisa do venv: só bash e o python3 do sistema.
#
# Uso:  mkdir -p logs && sbatch sonda_energia.sbatch      (localmente: bash sonda_energia.sbatch)
# Saída: sonda_energia_<job>.txt e calibracao_cpu_<job>.csv (RAPL a cada 1 s)

JOB=${SLURM_JOB_ID:-local$$}
OUT=sonda_energia_${JOB}.txt
CSV=calibracao_cpu_${JOB}.csv
PULSO=${PULSO:-20}                   # segundos de cada pulso (carga ou repouso)
CICLOS=${CICLOS:-5}                  # pulsos de carga por nível
NIVEIS=${NIVEIS:-"2 4 8"}            # processos de carga; níveis acima das CPUs alocadas são ignorados
# duração: níveis x (2 x ciclos + 1) x pulso = 3 x 11 x 20 s = 11 min

exec > >(tee "$OUT") 2>&1

echo "=== sonda de energia | job ${JOB} | $(hostname) | $(date -Is)"
echo "usuário: $(id -un) | CPUs alocadas: $(python3 -c 'import os; print(len(os.sched_getaffinity(0)))') | kernel: $(uname -r)"
# (nproc respeita OMP_NUM_THREADS e mostrou 1 no NPAD; a afinidade é o que o SLURM alocou de fato)
lscpu | grep -E "Model name|Socket|^CPU\(s\)" | sed 's/^/  /'

echo
echo "=== 1. RAPL via powercap (/sys/class/powercap)"
if ls /sys/class/powercap/*/energy_uj >/dev/null 2>&1; then
    for z in /sys/class/powercap/*/; do
        [ -f "$z/energy_uj" ] || continue
        if v=$(cat "$z/energy_uj" 2>/dev/null); then st="LEGÍVEL ($v µJ)"; else st="sem permissão"; fi
        echo "  $(basename $z) [$(cat $z/name 2>/dev/null)]: $st"
    done
else
    echo "  não existe neste nó"
fi

echo
echo "=== 2. hwmon (amd_energy e outros sensores de energia/potência)"
achou=0
for h in /sys/class/hwmon/hwmon*; do
    nome=$(cat $h/name 2>/dev/null)
    for f in $h/energy*_input $h/power*_input $h/power*_average; do
        [ -f "$f" ] || continue
        achou=1
        if v=$(cat "$f" 2>/dev/null); then st="LEGÍVEL ($v)"; else st="sem permissão"; fi
        echo "  $nome $(basename $f): $st"
    done
done
[ $achou = 0 ] && echo "  nenhum sensor de energia/potência"

echo
echo "=== 3. perf (eventos power/energy-*)"
echo "  perf_event_paranoid = $(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo '?')"
if command -v perf >/dev/null; then
    perf list 2>/dev/null | grep -i "power/energy" | sed 's/^/  evento: /' || true
    perf stat -a -e power/energy-pkg/ sleep 1 2>&1 | grep -iE "joules|not supported|permission|error" | sed 's/^/  /'
else
    echo "  comando perf não instalado"
fi


echo
echo "=== 4. SLURM: contabilização de energia"
if command -v scontrol >/dev/null; then
    scontrol show config 2>/dev/null | grep -iE "AcctGatherEnergyType|AcctGatherNodeFreq|JobAcctGatherType" | sed 's/^/  /'
    scontrol show node "$(hostname -s)" 2>/dev/null | grep -iE "CurrentWatts|LowestJoules|ConsumedJoules|Energy" | sed 's/^/  /'
else
    echo "  fora do SLURM"
fi

echo
echo "=== 5. calibração por pulsos: W por vCPU ocupada, medido no próprio nó"
echo "  níveis: ${NIVEIS} processos | ${CICLOS} ciclos por nível | pulsos de ${PULSO}s"
echo "  cada carga é comparada com a média do repouso imediatamente antes e depois (cancela deriva lenta dos vizinhos)"
python3 - "$PULSO" "$CICLOS" "$NIVEIS" "$CSV" <<'EOF'
import csv, glob, multiprocessing as mp, os, statistics as st, sys, threading, time

PULSO, CICLOS = float(sys.argv[1]), int(sys.argv[2])
ALOC = sorted(os.sched_getaffinity(0))
NIVEIS = [n for n in map(int, sys.argv[3].split()) if n <= len(ALOC)]
CSV = sys.argv[4]
VMIN, VMAX = 0.7391, 2.2822          # CCF, EPYC 4ª geração (o que o analise_energia.py usa)

# ---- topologia: as vCPUs alocadas são núcleos físicos distintos ou irmãs de hyperthreading?
def topo(c):
    b = f"/sys/devices/system/cpu/cpu{c}/topology/"
    try:
        return open(b + "physical_package_id").read().strip(), open(b + "core_id").read().strip()
    except OSError:
        return None
nucleos = {topo(c) for c in ALOC}
print(f"  vCPUs alocadas: {len(ALOC)} ({ALOC}) | núcleos físicos distintos: {len(nucleos)} | "
      f"soquetes: {sorted({n[0] for n in nucleos if n})}")

# ---- contadores (µJ), com a faixa máxima de cada um para corrigir a volta do contador
ZONAS = {}
for z in sorted(glob.glob(os.environ.get("POWERCAP", "/sys/class/powercap") + "/*/energy_uj")):
    d = os.path.dirname(z)
    try:
        int(open(z).read())
        nome = open(d + "/name").read().strip()
        maxr = int(open(d + "/max_energy_range_uj").read())
        ZONAS[f"{os.path.basename(d)}:{nome}"] = (z, maxr)
    except OSError:
        pass
if not ZONAS:
    print("  nenhum contador RAPL legível: calibração impossível neste nó")

def ler():
    return {k: int(open(p).read()) for k, (p, _) in ZONAS.items()}

def delta(e0, e1):
    """Joules por zona entre duas leituras, corrigindo a volta do contador."""
    out = {}
    for k, (_, maxr) in ZONAS.items():
        d = e1[k] - e0[k]
        out[k] = (d + maxr if d < 0 else d) / 1e6
    return out

def soma(dj, tipo):
    return sum(v for k, v in dj.items() if (tipo == "dram") == k.endswith(":dram"))

# ---- amostragem a 1 s em paralelo, só para inspeção visual (as contas usam as fronteiras)
estado = {"fase": "inicio", "nivel": 0, "ciclo": 0}
parar = threading.Event()
def amostrador():
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "fase", "nivel", "ciclo"] + list(ZONAS))
        while not parar.is_set():
            w.writerow([f"{time.time():.3f}", estado["fase"], estado["nivel"], estado["ciclo"]]
                       + list(ler().values()))
            f.flush()
            parar.wait(1.0)
th = threading.Thread(target=amostrador, daemon=True); th.start()

def carga(fim):
    x = 0
    while time.time() < fim:
        x += 1

ctx = mp.get_context("fork")   # script via stdin: forkserver/spawn (padrão no Python 3.14) não funcionam

def segmento(fase, n, nivel, ciclo):
    estado.update(fase=fase, nivel=nivel, ciclo=ciclo)
    e0, t0, c0 = ler(), time.time(), os.times()
    if n:
        ps = [ctx.Process(target=carga, args=(t0 + PULSO,)) for _ in range(n)]
        [p.start() for p in ps]; [p.join() for p in ps]
    else:
        time.sleep(PULSO)
    e1, t1, c1 = ler(), time.time(), os.times()
    dt = t1 - t0
    cpu = (c1.children_user + c1.children_system) - (c0.children_user + c0.children_system)
    dj = delta(e0, e1) if ZONAS else {}
    return {"dt": dt, "u": cpu / dt, "pkg_w": soma(dj, "pkg") / dt, "dram_w": soma(dj, "dram") / dt}

resultados = []
for nivel in NIVEIS:
    rep = [segmento("repouso", 0, nivel, 0)]
    cargas = []
    for c in range(1, CICLOS + 1):
        cargas.append(segmento("carga", nivel, nivel, c))
        rep.append(segmento("repouso", 0, nivel, c))
    for c, s in enumerate(cargas):
        base_pkg = (rep[c]["pkg_w"] + rep[c + 1]["pkg_w"]) / 2
        base_dram = (rep[c]["dram_w"] + rep[c + 1]["dram_w"]) / 2
        resultados.append({"nivel": nivel, "u": s["u"], "dpkg": s["pkg_w"] - base_pkg,
                           "ddram": s["dram_w"] - base_dram, "base": base_pkg + base_dram})
parar.set(); th.join()

if ZONAS:
    print(f"\n  {'nível':>5} {'vCPUs usadas':>13} {'Δ pacote W':>16} {'Δ DRAM W':>14} {'W/vCPU':>12} {'base do nó W':>14}")
    for nivel in NIVEIS:
        r = [x for x in resultados if x["nivel"] == nivel]
        u = st.mean(x["u"] for x in r)
        dp = [x["dpkg"] for x in r]; dd = [x["ddram"] for x in r]
        wv = [(x["dpkg"] + x["ddram"]) / x["u"] for x in r]
        print(f"  {nivel:>5} {u:>13.2f} {st.mean(dp):>9.1f} ± {st.stdev(dp):>4.1f} {st.mean(dd):>7.2f} ± {st.stdev(dd):>4.2f}"
              f" {st.mean(wv):>6.2f} ± {st.stdev(wv):>3.1f} {st.mean(x['base'] for x in r):>8.0f}"
              f" (min {min(x['base'] for x in r):.0f}, máx {max(x['base'] for x in r):.0f})")
    # reta pela origem: ΔW = a × vCPUs usadas (mínimos quadrados)
    xs = [x["u"] for x in resultados]; ys = [x["dpkg"] + x["ddram"] for x in resultados]
    a = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    res = [y - a * x for x, y in zip(xs, ys)]
    print(f"\n  coeficiente calibrado (reta pela origem, {len(xs)} pulsos): {a:.2f} W por vCPU ocupada "
          f"(resíduo padrão {st.pstdev(res):.1f} W)")
    print(f"  CCF (EPYC 4ª ger., parte dinâmica): {VMAX - VMIN:.2f} W por vCPU ocupada "
          f"-> razão medido/CCF = {a / (VMAX - VMIN):.1f}x")
    print(f"  amostras a 1 s em {CSV}")
EOF
echo
echo "=== 6. GPU alocada (NVML)"
nvidia-smi --query-gpu=name,uuid,driver_version,power.draw,power.limit,enforced.power.limit --format=csv 2>&1 | sed 's/^/  /'

echo
echo "=== 7. sacct deste job (ConsumedEnergy só aparece se a contabilização estiver ativa)"
if command -v sacct >/dev/null; then
    sacct -j "${SLURM_JOB_ID}" -o JobID,Elapsed,TotalCPU,ConsumedEnergyRaw,NodeList -P 2>&1 | sed 's/^/  /'
    echo "  (rode de novo depois que o job terminar: sacct -j ${SLURM_JOB_ID} -o JobID,Elapsed,ConsumedEnergyRaw)"
else
    echo "  fora do SLURM"
fi

echo
echo "=== fim | resultado em ${OUT}"
