#!/bin/bash
#SBATCH --job-name=sonda-energia
#SBATCH --partition=gpu-8-h100
#SBATCH --gres=gpu:1                 # mesma alocação do treino, para testar o mesmo nó
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#
# Sonda: quais fontes de energia de CPU (e do nó) um usuário comum consegue ler no nó de computação?
# Roda um programa simples em duas fases (ociosa e com carga) e mede com cada fonte disponível.
# Não precisa do venv: só bash e o python3 do sistema.
#
# Uso:  mkdir -p logs && sbatch sonda_energia.sbatch      (localmente: bash sonda_energia.sbatch)
# Saída: sonda_energia_<job>.txt

JOB=${SLURM_JOB_ID:-local$$}
OUT=sonda_energia_${JOB}.txt
DUR=${DUR:-20}                       # segundos de cada fase
NCARGA=${SLURM_CPUS_PER_TASK:-4}     # processos de carga = CPUs alocadas

exec > >(tee "$OUT") 2>&1

echo "=== sonda de energia | job ${JOB} | $(hostname) | $(date -Is)"
echo "usuário: $(id -un) | CPUs alocadas: $(nproc) | kernel: $(uname -r)"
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
echo "=== 4. MSR (/dev/cpu/0/msr)"
if [ -r /dev/cpu/0/msr ]; then echo "  LEGÍVEL"; elif [ -e /dev/cpu/0/msr ]; then echo "  existe, sem permissão"; else echo "  não existe"; fi

echo
echo "=== 5. SLURM: contabilização de energia"
if command -v scontrol >/dev/null; then
    scontrol show config 2>/dev/null | grep -iE "AcctGatherEnergyType|AcctGatherNodeFreq|JobAcctGatherType" | sed 's/^/  /'
    scontrol show node "$(hostname -s)" 2>/dev/null | grep -iE "CurrentWatts|LowestJoules|ConsumedJoules|Energy" | sed 's/^/  /'
else
    echo "  fora do SLURM"
fi

echo
echo "=== 6. medição: ${DUR}s ociosa, depois ${DUR}s com carga em ${NCARGA} processos"
python3 - "$DUR" "$NCARGA" <<'EOF'
import glob, multiprocessing as mp, os, sys, time

DUR, N = float(sys.argv[1]), int(sys.argv[2])

def fontes():
    """Todos os contadores de energia legíveis (em µJ), por nome."""
    f = {}
    for z in glob.glob("/sys/class/powercap/*/energy_uj"):
        try:
            nome = open(os.path.join(os.path.dirname(z), "name")).read().strip()
            f[f"powercap:{os.path.basename(os.path.dirname(z))}:{nome}"] = int(open(z).read())
        except OSError:
            pass
    for e in glob.glob("/sys/class/hwmon/hwmon*/energy*_input"):
        try:
            nome = open(os.path.join(os.path.dirname(e), "name")).read().strip()
            f[f"hwmon:{nome}:{os.path.basename(e)}"] = int(open(e).read())
        except OSError:
            pass
    return f

def cpu_proc():
    """Tempo de CPU (s) deste processo e dos filhos: base do modelo CCF (estimativa, não medida)."""
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system

def carga(fim):
    x = 0
    while time.time() < fim:
        x += 1

def fase(nome, n_proc):
    e0, c0, t0 = fontes(), cpu_proc(), time.time()
    if n_proc:
        ctx = mp.get_context("fork")   # script via stdin: forkserver/spawn (padrão no Python 3.14) não funcionam
        ps = [ctx.Process(target=carga, args=(t0 + DUR,)) for _ in range(n_proc)]
        [p.start() for p in ps]; [p.join() for p in ps]
    else:
        time.sleep(DUR)
    e1, c1, t1 = fontes(), cpu_proc(), time.time()
    dt = t1 - t0
    print(f"  [{nome}] {dt:.1f}s | vCPUs usadas (tempo de CPU / tempo): {(c1 - c0) / dt:.2f}")
    if not e0:
        print("    nenhum contador de energia legível: só a estimativa CCF é possível")
    for k in e0:
        if k in e1:
            d = e1[k] - e0[k]
            print(f"    {k}: {d / 1e6:.1f} J -> {d / 1e6 / dt:.1f} W médios")
    return (c1 - c0) / dt, dt

u_idle, dt_i = fase("ociosa", 0)
u_carga, dt_c = fase("carga", N)
# Mesma conta do analise_energia.py, para comparar ordem de grandeza com o que for medido
vmin, vmax, alocadas = 0.7391, 2.2822, len(os.sched_getaffinity(0))
for nome, u, dt in [("ociosa", u_idle, dt_i), ("carga", u_carga, dt_c)]:
    w = vmin * alocadas + (vmax - vmin) * u
    print(f"  CCF [{nome}]: {alocadas} vCPUs alocadas, {u:.2f} usadas -> {w:.1f} W estimados, {w * dt:.0f} J")
EOF

echo
echo "=== 7. GPU alocada (NVML)"
nvidia-smi --query-gpu=name,uuid,driver_version,power.draw,power.limit,enforced.power.limit --format=csv 2>&1 | sed 's/^/  /'

echo
echo "=== 8. sacct deste job (ConsumedEnergy só aparece se a contabilização estiver ativa)"
if command -v sacct >/dev/null; then
    sacct -j "${SLURM_JOB_ID}" -o JobID,Elapsed,TotalCPU,ConsumedEnergyRaw,NodeList -P 2>&1 | sed 's/^/  /'
    echo "  (rode de novo depois que o job terminar: sacct -j ${SLURM_JOB_ID} -o JobID,Elapsed,ConsumedEnergyRaw)"
else
    echo "  fora do SLURM"
fi

echo
echo "=== fim | resultado em ${OUT}"
