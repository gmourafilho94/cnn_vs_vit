#!/bin/bash
#SBATCH --job-name=cnn-geo
#SBATCH --partition=gpu-8-h100
#SBATCH --gres=gpu:1                 # confirme a sintaxe na documentação do NPAD
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00            # 1 dia por treino; o limite da partição é 5 dias
#SBATCH --array=0-19%1               # 2 modelos x 10 seeds; %1 = uma de cada vez (ver nota abaixo)
#SBATCH --output=logs/%x_%A_%a.out

# Nota sobre %1:
#   --array=0-9%1  roda os treinos em sequência: telemetria limpa, sem disputa entre eles.
#   --array=0-9    deixa o SLURM rodar vários juntos: termina antes, mas eles dividem
#                  CPU, RAM e disco do mesmo nó e podem se atrasar mutuamente.

# Valores padrão para o NPAD; podem ser trocados por variáveis de ambiente
# (é assim que o teste local com tmux reaproveita este mesmo arquivo).
DADOS=${DADOS:-CAMINHO/geonamebase_prep}   # troque pelo caminho real
SAIDA=${SAIDA:-telemetria}
ARGS_EXTRA=${ARGS_EXTRA:-}                 # ex.: "--res 256 --stem-stride 1 --batch 64"
# Índice do array -> (modelo, seed), intercalados: 0=cnn s0, 1=vit s0, 2=cnn s1, 3=vit s1, ...
# Assim variações ao longo do tempo (temperatura, vizinhos no nó, carbono da rede) afetam os dois igualmente.
# MODELO e SEED podem ser forçados por variável de ambiente (é o que o simular_no.sh faz).
IDX=${SLURM_ARRAY_TASK_ID:-0}
MODELOS=(cnn vit)
MODELO=${MODELO:-${MODELOS[$((IDX % 2))]}}
SEED=${SEED:-$((IDX / 2))}

mkdir -p logs ${SAIDA}

# Ambiente Python. No NPAD: ajuste VENV (ou troque por "module load ...").
VENV=${VENV:-$HOME/projeto_cnn/.venv}
[ -f "${VENV}/bin/activate" ] && source "${VENV}/bin/activate"

# Telemetria de hardware a cada 1 s. Registra todas as GPUs visíveis com o UUID;
# o run_<modelo>_<seed>_meta.json diz qual UUID é a deste treino. Se outras GPUs aparecerem,
# elas também mostram a carga dos vizinhos no nó.
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
           --format=csv -l 1 > ${SAIDA}/run_${MODELO}_${SEED}_gpu.csv &
SMI_PID=$!

# O que mais está rodando no nó no início do treino (para a análise de interferência)
squeue -w "$(hostname)" > ${SAIDA}/run_${MODELO}_${SEED}_vizinhos.txt 2>/dev/null

python train.py --modelo ${MODELO} --dados ${DADOS} --seed ${SEED} --workers ${WORKERS:-12} --saida ${SAIDA} ${ARGS_EXTRA}

kill ${SMI_PID}
