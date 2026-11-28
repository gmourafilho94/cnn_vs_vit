#!/bin/bash
#SBATCH --job-name=teste-h200
#SBATCH --partition=gpu-4-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#
# Teste da metodologia "antes / durante / depois" no nó da H200, com o train.py já validado.
#
#   [JANELA s só medindo] -> treino CNN -> [JANELA s] -> treino ViT -> [JANELA s]
#
# Durante tudo: RAPL do nó (pacotes + DRAM) a cada 1 s, nvidia-smi a cada 1 s, squeue do nó a cada 60 s.
# As janelas sem treino dão a linha de base do nó (vizinhos + estático) para subtrair depois.
#
# Antes de submeter (uma vez, no nó de login):
#   - venv em $VENV com requirements.txt
#   - ~/geonamebase_raw (dataset completo)
# Uso:  mkdir -p logs && sbatch teste_h200.sbatch
# Saída: teste_h200_<job>/  (todos os CSVs; nada é analisado aqui)

JOB=${SLURM_JOB_ID:-local$$}
VENV=${VENV:-$HOME/projeto_cnn/.venv}
RAW=${RAW:-$HOME/geonamebase_raw}
DADOS=${DADOS:-$HOME/geonamebase_prep_10pct}   # 10% do dataset em 512 px (~7,9 GB)
EPOCAS=${EPOCAS:-10}
BATCH=${BATCH:-128}
JANELA=${JANELA:-180}                          # segundos de cada janela sem treino
SAIDA=teste_h200_${JOB}
mkdir -p ${SAIDA}

source ${VENV}/bin/activate
cd "$(dirname "$0")" 2>/dev/null || true

marca() {   # linha do tempo dos eventos, para recortar os CSVs depois
    echo "$(date +%s.%N),$1" >> ${SAIDA}/marcas.csv
    echo "[$(date +%T)] $1"
}
echo "t,evento" > ${SAIDA}/marcas.csv

# ---------------------------------------------------------------- preparação (fora da medição)
if [ ! -f ${DADOS}/imagens_512.npy ]; then
    marca "preprocess_inicio"
    SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8} python preprocess.py ${RAW} ${DADOS} 512 0.1
    marca "preprocess_fim"
fi
# lê o .npy uma vez para o cache de páginas: o primeiro treino não paga a leitura do disco
cat ${DADOS}/imagens_512.npy > /dev/null

# ---------------------------------------------------------------- coletores em segundo plano
ZONAS=$(ls -d /sys/class/powercap/intel-rapl:* 2>/dev/null)
{
    echo -n "t"; for z in ${ZONAS}; do echo -n ",$(basename $z):$(cat $z/name)"; done; echo
    while true; do
        echo -n "$(date +%s.%N)"; for z in ${ZONAS}; do echo -n ",$(cat $z/energy_uj)"; done; echo
        sleep 1
    done
} > ${SAIDA}/rapl.csv &
RAPL_PID=$!
for z in ${ZONAS}; do echo "$(basename $z):$(cat $z/name),$(cat $z/max_energy_range_uj)"; done > ${SAIDA}/rapl_faixa.csv

nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm \
           --format=csv,nounits -l 1 > ${SAIDA}/gpu.csv &
SMI_PID=$!

{
    while true; do
        echo "=== $(date +%s.%N)"
        squeue -w "$(hostname -s)" -h -o "%i|%u|%j|%C|%b|%M" 2>/dev/null
        sleep 60
    done
} > ${SAIDA}/vizinhos.txt &
VIZ_PID=$!

{
    echo "host=$(hostname)"; echo "job=${JOB}"
    echo "cpus_alocadas=$(python -c 'import os; print(sorted(os.sched_getaffinity(0)))')"
    lscpu | grep -E "Model name|Socket|^CPU\(s\)|Thread"
    nvidia-smi --query-gpu=name,uuid,driver_version,power.limit --format=csv
} > ${SAIDA}/no.txt

# ---------------------------------------------------------------- medição
marca "janela_base_1_inicio"; sleep ${JANELA}; marca "janela_base_1_fim"

marca "treino_cnn_inicio"
python train.py --modelo cnn --dados ${DADOS} --seed 0 --epocas ${EPOCAS} --batch ${BATCH} \
                --workers $((${SLURM_CPUS_PER_TASK:-8} - 2)) --saida ${SAIDA}
marca "treino_cnn_fim"

marca "janela_base_2_inicio"; sleep ${JANELA}; marca "janela_base_2_fim"

marca "treino_vit_inicio"
python train.py --modelo vit --dados ${DADOS} --seed 0 --epocas ${EPOCAS} --batch ${BATCH} \
                --workers $((${SLURM_CPUS_PER_TASK:-8} - 2)) --saida ${SAIDA}
marca "treino_vit_fim"

marca "janela_base_3_inicio"; sleep ${JANELA}; marca "janela_base_3_fim"

kill ${RAPL_PID} ${SMI_PID} ${VIZ_PID} 2>/dev/null
marca "fim"
echo "CSVs em ${SAIDA}/"
