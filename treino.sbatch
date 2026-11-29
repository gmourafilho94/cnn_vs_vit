#!/bin/bash
#SBATCH --job-name=cnn-vit
#SBATCH --partition=gpu-4-h200       # gpunode5: 2x Xeon Gold 6548N, RAPL legível (testado nos jobs 2297878 e 2298320)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8            # mesma alocação do teste validado (6 workers; usaram 3-4,5 vCPUs)
#SBATCH --mem=128G                   # o .npy completo (~79 GB) precisa caber no cache de páginas do job
#SBATCH --time=04:00:00              # treino ~20 min + aquecimento do cache (leitura do disco de rede) + janelas
#SBATCH --array=0-19%1               # 2 modelos x 10 seeds; %1 = um de cada vez
#SBATCH --output=logs/%x_%A_%a.out
#
# Uma tarefa do array = um treino, medido assim:
#
#   [preprocess, só se faltar] -> [aquece o cache] -> [JANELA s: base antes] -> train.py -> [JANELA s: base depois]
#   |----------- fora da medição ---------------|    |----- RAPL do nó, nvidia-smi e squeue o tempo todo -----|
#
# A CPU é medida pelo RAPL do nó inteiro (nó compartilhado). A energia do treino é a potência
# acima da linha de base, a média das janelas antes e depois (metodologia validada no teste_h200.sbatch).
#
# Índice do array -> (modelo, seed), intercalados: 0=cnn s0, 1=vit s0, 2=cnn s1, 3=vit s1, ...
# Assim variações ao longo do tempo (temperatura, vizinhos, carbono da rede) afetam os dois igualmente.
#
# Uso (no nó de login):  cd ~/project_cnn && mkdir -p logs && sbatch treino.sbatch
# Valores abaixo podem ser trocados por variável de ambiente (é o que o simular_no.sh faz).

IDX=${SLURM_ARRAY_TASK_ID:-0}
MODELOS=(cnn vit)
MODELO=${MODELO:-${MODELOS[$((IDX % 2))]}}
SEED=${SEED:-$((IDX / 2))}

VENV=${VENV:-$HOME/project_cnn/.venv}
RAW=${RAW:-$HOME/geobase_dataset}
DADOS=${DADOS:-$HOME/geonamebase_prep}
SAIDA=${SAIDA:-telemetria}
JANELA=${JANELA:-180}                      # segundos de cada janela de base
CPUS=${SLURM_CPUS_PER_TASK:-8}
WORKERS=${WORKERS:-$((CPUS - 2))}          # 2 CPUs para o processo principal e a telemetria
ARGS_EXTRA=${ARGS_EXTRA:-}                 # ex.: "--epocas 3 --batch 64"
P=${SAIDA}/run_${MODELO}_${SEED}           # prefixo de todos os arquivos desta execução

mkdir -p logs ${SAIDA}
[ -f "${VENV}/bin/activate" ] && source "${VENV}/bin/activate"

marca() {   # linha do tempo da execução, para recortar o RAPL depois
    echo "$(date +%s.%N),$1" >> ${P}_marcas.csv
    echo "[$(date +%T)] $1"
}
echo "t,evento" > ${P}_marcas.csv
echo "=== ${MODELO} seed ${SEED} | tarefa ${IDX} | $(hostname) | ${CPUS} CPUs, ${WORKERS} workers"

# ---------------------------------------------------------------- preparação (fora da medição)
# rotulos.npy é gravado por último: se ele existe, o preprocess terminou
if [ ! -f ${DADOS}/rotulos.npy ]; then
    marca "preprocess_inicio"
    SLURM_CPUS_PER_TASK=${CPUS} python preprocess.py ${RAW} ${DADOS} 512 || exit 1
    marca "preprocess_fim"
fi
# lê o .npy inteiro uma vez: as épocas leem da memória, não do disco de rede
marca "cache_inicio"; cat ${DADOS}/imagens_512.npy > /dev/null; marca "cache_fim"

# ---------------------------------------------------------------- coletores em segundo plano
trap 'kill $(jobs -p) 2>/dev/null' EXIT    # se o treino cair, os coletores não ficam órfãos

ZONAS=$(ls -d /sys/class/powercap/intel-rapl:* 2>/dev/null)   # vazio fora do NPAD: a análise pula o RAPL
for z in ${ZONAS}; do echo "$(basename $z):$(cat $z/name),$(cat $z/max_energy_range_uj)"; done > ${P}_rapl_faixa.csv
{
    echo -n "t"; for z in ${ZONAS}; do echo -n ",$(basename $z):$(cat $z/name)"; done; echo
    while true; do
        echo -n "$(date +%s.%N)"; for z in ${ZONAS}; do echo -n ",$(cat $z/energy_uj)"; done; echo
        sleep 1
    done
} > ${P}_rapl.csv &

# todas as GPUs visíveis; o _meta.json diz qual UUID é a deste treino
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
           --format=csv -l 1 > ${P}_gpu.csv &

{   # quem mais está no nó, a cada minuto (para conferir a estabilidade da base)
    while true; do
        echo "=== $(date +%s.%N)"
        squeue -w "$(hostname -s)" -h -o "%i|%u|%j|%C|%b|%M" 2>/dev/null
        sleep 60
    done
} > ${P}_vizinhos.txt &

# ---------------------------------------------------------------- medição
marca "base_antes_inicio"; sleep ${JANELA}; marca "base_antes_fim"

marca "treino_inicio"
python train.py --modelo ${MODELO} --dados ${DADOS} --seed ${SEED} --workers ${WORKERS} --saida ${SAIDA} ${ARGS_EXTRA}
STATUS=$?
marca "treino_fim"

marca "base_depois_inicio"; sleep ${JANELA}; marca "base_depois_fim"
marca "fim"
exit ${STATUS}
