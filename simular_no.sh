#!/bin/bash
# Simula localmente o que o SLURM faz ao entregar um nó de computação para o treino.sbatch:
#   - restringe o processo a N CPUs (como --cpus-per-task), com taskset;
#   - define variáveis SLURM_* falsas, para o _no.json e o _meta.json terem os mesmos campos;
#   - roda o treino.sbatch para cada modelo (com janelas de base curtas) e, no fim, as análises.
#
# Uso:  bash simular_no.sh                       (padrões abaixo)
#       CPUS=8 EPOCAS=3 MODELOS="cnn vit" DADOS=~/geonamebase_prep_10pct bash simular_no.sh
set -euo pipefail
cd "$(dirname "$0")"

CPUS=${CPUS:-8}
EPOCAS=${EPOCAS:-3}
BATCH=${BATCH:-64}                      # 128 no NPAD; 64 cabe nos 8 GB da 3060 Ti
OCIOSO=${OCIOSO:-60}
MODELOS=${MODELOS:-"cnn vit"}
SEED=${SEED:-0}
export DADOS=${DADOS:-$HOME/geonamebase_prep_10pct}
export SAIDA=${SAIDA:-teste_local}
export VENV=${VENV:-$PWD/.venv}
export JANELA=${JANELA:-20}                # janelas de base curtas: aqui não há RAPL para medir
export WORKERS=${WORKERS:-$((CPUS - 2))}  # deixa 2 CPUs para o processo principal e a telemetria

export SLURM_JOB_ID=local$$ SLURM_ARRAY_JOB_ID=local$$
export SLURM_CPUS_PER_TASK=${CPUS} SLURM_JOB_PARTITION=simulado SLURM_JOB_NODELIST=$(hostname)

for M in ${MODELOS}; do
    echo "=== ${M} | seed ${SEED} | ${CPUS} CPUs (0-$((CPUS - 1))) | ${EPOCAS} épocas | lote ${BATCH}"
    MODELO=${M} SEED=${SEED} ARGS_EXTRA="--batch ${BATCH} --epocas ${EPOCAS} --ocioso ${OCIOSO}" \
        taskset -c 0-$((CPUS - 1)) bash treino.sbatch
done

"${VENV}/bin/python" analise_energia.py "${SAIDA}"
"${VENV}/bin/python" analise_comparativa.py "${SAIDA}"
