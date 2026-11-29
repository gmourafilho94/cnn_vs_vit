# Contexto do projeto: CNN no geonamebase_1 com telemetria

Resumo das decisões tomadas até agora, para continuar o trabalho em uma nova sessão.

## Objetivo
Estudar o comportamento e o tempo de treino de uma CNN no dataset
`updatebao/geonamebase_1` (Hugging Face), fazendo **10 treinos com a mesma
configuração** (seeds 0–9) e coletando telemetria de cada um.
Treino final no NPAD/UFRN, partição `gpu-8-h100`. Testes locais antes numa RTX 3060 Ti 8 GB.

## Dataset
- ~99,9 mil imagens, 90 classes, 13,5 GB. Desenhos de paisagens/arquitetura.
- No repositório: uma pasta por classe (`geo10_1`, `geo11_1`, ...) com JPEGs soltos.
- Imagens 1024×1024, RGB.
- Observações visuais: algumas imagens preenchem o quadro, outras ficam centralizadas;
  há textos (nomes), alimentos e figuras humanas em algumas → **possíveis atalhos**
  que a rede pode aprender no lugar da arquitetura (hipótese para a análise).
- Classes são distinguíveis pela arquitetura, mas há classes parecidas entre si.
- Em 256 px perde-se detalhe nas imagens "próximas"; em 512 a perda é pequena.

## Arquitetura (decidida)
- Haste: conv 3×3 (stride configurável) → 5 blocos de [conv 3×3 → conv 3×3 → maxpool 2×2],
  filtros 32, 64, 128, 256, 512 → global average pooling → linear (90 classes).
- BatchNorm + ReLU. ~4,7 M parâmetros.
- Configuração principal: **entrada 512, stem stride 2** (custo de GPU igual ao de 256 stride 1).

## Medições no Colab (Tesla T4, FP32, lote 32, dados sintéticos, só GPU)
| config | ms/lote | min/época | memória |
|---|---|---|---|
| 256, stride 1 | 265 | ~13,8 | 3,2 GB |
| 512, stride 2 | 267 | ~13,9 | 3,3 GB |
| 512, stride 1 | 1101 | ~57,3 | 12,5 GB |
512 stride 1 ≈ 4× (razão das áreas 512²/256²).

## NPAD — partição gpu-8-h100
1 nó: 2× AMD EPYC 9654 (192 núcleos), 3 TB RAM, 8× NVMe 3,8 TB RAID0, 8× H100 80 GB SXM5.
Limite de tempo por job: 5-00:00:00 (5 dias).

## Arquivos
- `preprocess.py` — roda **uma vez**: redimensiona tudo e salva `imagens_<RES>.npy` (uint8),
  `rotulos.npy`, `classes.txt`. Elimina a decodificação de JPEG durante o treino.
- `train.py` — treino com bf16, AdamW + cosseno, lote 128 (padrão), divisão
  treino/validação estratificada 90/10 com `--seed-divisao 42` **fixa**; `--seed` varia.
  Telemetria por época em `run_<seed>_epocas.csv`: t_epoca, t_dados_tr (espera por dados),
  t_calculo_tr, img/s, perda/acurácia de treino e validação, memória máxima.
  Metadados em `run_<seed>_meta.json` (host, job SLURM, GPU, UUID, versões).
- `treino.sbatch` — ponto de entrada. No NPAD: `sbatch treino.sbatch`.
  Localmente: `bash treino.sbatch` com variáveis de ambiente. Também grava
  `run_<seed>_gpu.csv` (nvidia-smi/NVML a cada 1 s: uso, memória, potência, temperatura, clock)
  e `run_<seed>_vizinhos.txt` (jobs no nó).
  `--array=0-9%1` = treinos em sequência (telemetria sem interferência).

## Fontes de telemetria
- `time.perf_counter()` → tempos (com `torch.cuda.synchronize()` antes de parar o relógio).
- `torch.cuda.max_memory_allocated()` → memória dos tensores (menor que a do nvidia-smi,
  que inclui cache do PyTorch e contexto CUDA).
- NVML via `nvidia-smi` → uso, potência, temperatura, clock.

## Teste local (3060 Ti 8 GB, 32 GB RAM) — próximo passo
```bash
cd projeto
SLURM_CPUS_PER_TASK=8 python preprocess.py ~/geonamebase_raw ~/geonamebase_prep 256
SLURM_ARRAY_TASK_ID=0 DADOS=~/geonamebase_prep SAIDA=teste_local WORKERS=6 \
ARGS_EXTRA="--res 256 --stem-stride 1 --batch 64 --epocas 1" bash treino.sbatch
```
- 256 porque o `.npy` de 512 (~79 GB) não cabe em 32 GB de RAM.
- Lote 64 porque 128 provavelmente não cabe em 8 GB.
- O teste local valida código e telemetria; os dados finais vêm do NPAD.

## No NPAD
1. Baixar o dataset no nó de login (`snapshot_download`), pré-processar em 512.
2. `mkdir -p logs` **antes** do `sbatch` (o SLURM abre o arquivo de saída antes do script rodar).
3. Teste de 1 época: `python train.py --dados ... --seed 99 --epocas 1 --saida teste`.
4. Ajustar caminhos e carregamento do ambiente Python no `treino.sbatch`; depois `sbatch treino.sbatch`.

## Estilo de trabalho
O usuário quer **aprender**, não só resolver: explicar o conceito antes do comando,
pedir previsões antes de rodar, e ser honesto sobre o que não se sabe.

## Progresso do teste local (2026-11-28)
- Ambiente: `.venv` (uv, Python 3.12) com torch 2.15+cu132; GPU e bf16 OK.
  Usar `.venv/bin/python` (o python do sistema é 3.14 e não tem torch).
- WSL tinha só 15 GB de RAM (padrão = metade dos 32 GB) → `.npy` de 256 (~19,6 GB) não caberia
  no cache de páginas. Decisão: opção A — criado `C:\Users\Gabriel\.wslconfig` com
  `memory=26GB`, `swap=8GB`. Precisa de `wsl --shutdown` para valer.
- Ordem: baixar + preprocess ANTES do `wsl --shutdown` (não dependem de RAM); reiniciar só antes do treino.
  (`snapshot_download("updatebao/geonamebase_1", repo_type="dataset")`), preprocess 256, treino de 1 época.
- Pergunta em aberto ao usuário: com o .npy maior que o cache, o que acontece com t_dados_tr vs t_calculo_tr?
- Download do HF limitado a ~6 arquivos/s (teto de requisições; token e 32 workers não ajudaram) → ~4-5 h.
  Plano: terminar o download local e depois enviar ao NPAD com
  `rsync -a --partial --info=progress2 --exclude='.cache' ~/geonamebase_raw/ USER@HOST:destino/`
  numa única sessão (o acesso do usuário ao NPAD dura 30 min). Endereço/usuário/cota do NPAD ainda a confirmar.

## Estado em 2026-11-28 (fim do dia)
- Dataset completo no NPAD em `~/geonamebase_raw` (rsync). 99.927 imagens, 90 classes muito desbalanceadas (32 a 9.999).
- Desenho: dataset completo, 512 px, CNN própria (4,77 M) × ViT patch 32, 9 blocos, dropout 0 (4,66 M).
  Critério: parâmetros equilibrados; diferença de custo de cálculo é resultado. Acurácia geral + balanceada.
- `gpu-8-h100` em manutenção. Sonda na `gpu-4-h200` (gpunode5, 2× Xeon Gold 6548N, Intel):
  RAPL legível por usuário (pacotes + DRAM), perf não, SLURM com AcctGatherEnergyType=rapl (nível do nó).
- GPU: medida pelo NVML (por placa, imune a vizinhos). CPU: RAPL é do nó compartilhado →
  metodologia nova: janelas de base antes/entre/depois do treino + squeue a cada 60 s para validar,
  calibração por pulsos (W por vCPU ocupada) e CCF genérico como referência.
- Próximo: no NPAD, venv com `requirements.txt` (torch 2.14.1+cu126, driver 560.35), `sbatch teste_h200.sbatch`
  (smoke test + teste da metodologia de CPU), trazer `teste_h200_<job>/` para validar os CSVs.

## Estado em 2026-11-28 (noite): metodologia de CPU validada, pipeline completo pronto
- Job 2297978 falhou: o `__getitem__` do Dataset perdeu o rótulo numa edição (corrigido em 9e3952f).
- Job 2298320 (teste_h200.sbatch, 10% dos dados, 10 épocas, gpunode5):
  - bases do nó (RAPL, CPU + DRAM) 250,4 / 250,7 / 252,5 W (±0,5) com vizinhos trocando a cada minuto;
  - CNN +26,5 W acima da base (3,25 vCPUs → 8,1 W/vCPU); ViT +31,9 W (4,52 vCPUs → 7,1 W/vCPU);
    calibração por pulsos deu 8,5 W/vCPU; CCF 1,54 → CCF subestima a CPU 4–6×;
  - CPU ≈ 7% (CNN) e 10% (ViT) da energia da GPU; H200 ~2.600 (CNN) e ~3.500 (ViT) img/s; GPU parada ~125 W.
  - termo de rede do CCF com contadores do nó media ~4 GB/min dos vizinhos → excluído do total.
- `treino.sbatch` agora: gpu-4-h200, 8 CPUs, 128G, 4 h; preprocess se faltar `rotulos.npy`; cache do `.npy`;
  janelas `base_antes`/`base_depois` de 180 s; RAPL, nvidia-smi e squeue em `run_<modelo>_<seed>_*`.
- `analise_energia.py` calcula a CPU pelo RAPL; `analise_comparativa.py` ganhou colunas e a fig. 7.
- Estimativa do completo: CNN ~35 s/época, ~20 min por execução; 20 execuções + janelas ≈ 9–10 h.

## 2026-11-28 (madrugada): array 2298392 rodando; custo da telemetria descontado na análise
- Tarefa 0 (CNN s0, completo): preprocess 6 min, cache 12 s, 30 épocas de 33→39 s, acc val 49,1%, bal 21,8%.
- A leitura do PSS (`memory_full_info`, /proc/<pid>/smaps) custa ~9 ms por GB de RSS. Com o `.npy`
  mapeado em 13 processos (~450 GB de RSS somado), cada amostra levava ~4 s e a thread ocupava ~1 vCPU,
  que entra no psutil e no RAPL. O `t_dados` também subiu de 1 para 7 s por época (provável efeito).
- Decisão: não reiniciar o array; `analise_energia.py` estima a vCPU da telemetria (intervalo/RSS das
  amostras atrasadas) e desconta do uso de vCPU e, proporcionalmente, do RAPL acima da base.
  CNN s0: 0,94 de 4,36 vCPU; +27,7 → +21,7 W. O `telemetria.py` ficou igual ao que roda no NPAD.
- Ressalva para o relatório: a lentidão extra nos dados (e a energia de GPU correspondente) não é descontada.

## Para retomar (2026-11-29)
1. No NPAD: `squeue -u $USER` (array 2298392 deve ter terminado) e `ls telemetria/run_*_epocas.csv | wc -l` → 20.
2. No WSL: `rsync -av -e "ssh -p $NPAD_PORT" $NPAD_USER@$NPAD_HOST:~/project_cnn/telemetria ~/repositories/projeto_cnn/`
   (e `logs/cnn-vit_2298392_*.out` se algo falhou).
3. `.venv/bin/python analise_energia.py telemetria && .venv/bin/python analise_comparativa.py telemetria`
   → `telemetria/relatorio/` (tabelas, fig. 1–7, guia_relatorio.md).
4. Conferir: 30 épocas em todas, deriva das bases, custo da telemetria por execução, CNN × ViT (energia,
   J/imagem, acurácia geral e balanceada, energia até a melhor época), CPU medida × CCF.

## 2026-11-29: array 2298392 completo e analisado (`treinos/relatorio/`)
- 20/20 execuções com 30 épocas, base_antes/base_depois e logs sem erro.
- Médias (10 seeds; desvio entre seeds < 1% em tempo e energia):
  | | CNN | ViT |
  |---|---|---|
  | tempo de treino | 1111 s | 1002 s |
  | img/s | 2436 | 2734 |
  | GPU (NVML) | 138,4 Wh | 76,3 Wh |
  | CPU+DRAM (RAPL acima da base) | 7,3 Wh | 6,5 Wh (sem vit_6) |
  | total medido | 145,7 Wh | 83,4 Wh |
  | acc val final / balanceada | 49,2% / 22,1% | 31,7% / 12,5% |
  | melhor época (bal) / energia até ela | 26 / 121 Wh | 22,5 / 56 Wh |
  | fração do tempo esperando dados | 13% | 41% |
- ViT sobreajusta muito: treino 99,9%, perda de validação mínima na época ~11 e depois sobe para 6,0.
  CNN: perda val mínima ~ época 14, mas a acurácia segue subindo devagar até a 30.
- O tempo de cálculo por época fica constante (CNN 32 s, ViT 19,5 s); o tempo esperando dados sobe
  ao longo das épocas (CNN 0,8 → 6,9 s; ViT 2,8 → 17 s). Hipótese não testada: custo da leitura do PSS
  cresce com o RSS (mais páginas do `.npy` tocadas) e disputa as 8 vCPUs com os workers.
- vit_6: base do nó caiu 40 W entre antes e depois (vizinho saiu) → CPU dela (11,4 Wh) não é confiável.
- CCF: GPU superestimada em 40% (CNN) / 51% (ViT); CPU subestimada ~4,5× (1,6 vs 7,3 Wh).
- Rascunho do artigo (workshop) num Claude Doc: https://claude.ai/artifact/87tLFBeZ9WdrBzYE242U6k
  Pontos com [citar] e lista de referências a montar ficam com o usuário. `treinos/` (370 MB) está no Drive.
- Próximos passos: bibliografia; percorrer `train.py` linha a linha; opcional: job curto sem leitura do PSS.
