# CNN vs ViT: comparativo energético de treino

## O que é o projeto

Este repositório compara o **custo energético de treinar do zero** duas famílias de redes para classificação de imagens:

- uma **rede convolucional (CNN)** própria, em blocos de convoluções 3×3;
- um **Vision Transformer (ViT)**.

As duas resolvem o mesmo problema, com os mesmos dados, a mesma receita de treino e o mesmo hardware. A única variável é a arquitetura. A pergunta central é: **quanta energia cada arquitetura consome para ser treinada, e qual a emissão de carbono correspondente**, e como isso se relaciona com a acurácia e o tempo de treino.

### Por que um treino "pesado"

A ideia é medir o consumo de algo **próximo de um treino real**, e não de um exemplo de brinquedo. Por isso:

- usamos o **dataset inteiro** (~100 mil imagens), e não um subconjunto;
- treinamos em **resolução alta (512×512)**;
- os dados passam por um **pipeline real de leitura** (DataLoader com vários workers lendo do disco/cache), como num treino de verdade, em vez de ficarem todos residentes na GPU.

Isso dá épocas de minutos, e não de segundos. A telemetria a 1 s passa a ter centenas de amostras por época, a GPU trabalha sob carga sustentada (temperatura e clock estabilizam) e o custo de CPU, memória e disco do pipeline de dados também aparece na medição.

| Item | Definição |
|---|---|
| Dataset | [`updatebao/geonamebase_1`](https://huggingface.co/datasets/updatebao/geonamebase_1): 99.927 imagens 1024×1024 RGB (96.224 JPEG + 3.703 PNG), 90 classes (`geo10_1` … `geo99_1`), ~13,5 GB |
| Divisão | Estratificada por classe: 90% treino / 10% validação, com semente fixa (`--seed-divisao 42`) igual em todas as execuções |
| Entrada | 512×512, pré-processada uma vez em `uint8` |
| Modelos | CNN própria (4,77 M parâmetros) × ViT (4,66 M), implementados e treinados do zero, sem pesos pré-treinados |
| Critério de equilíbrio | **Número de parâmetros igual (±3%)**. O custo de cálculo por imagem pode diferir: isso é resultado, não algo a corrigir |
| Fase medida | Somente o treino |
| Repetições | 10 seeds por modelo (0–9) |
| Infraestrutura | [NPAD/UFRN](https://npad.ufrn.br/npad/hardware), partição `gpu-4-h200` (gpunode5: 2× Intel Xeon Gold 6548N, 4× NVIDIA H200), via SLURM, 1 GPU e 8 vCPUs por execução. A `gpu-8-h100` planejada estava em manutenção |
| Método energético | Cloud Carbon Footprint (CCF), como em [Saavedra et al., arXiv:2510.26413](https://arxiv.org/abs/2510.26413), estendido com um termo de GPU. Validado com medições: GPU pelo contador de energia do NVML, CPU + DRAM pelo RAPL do nó, acima de uma linha de base |
| Região de carbono | Intensidade horária calculada com dados abertos do ONS, subsistema Nordeste (o NPAD fica em Natal/RN) |

## Arquivos

| Arquivo | Papel |
|---|---|
| `preprocess.py` | Roda **uma vez** fora da medição: redimensiona todas as imagens e salva `imagens_<RES>.npy` (uint8), `rotulos.npy` e `classes.txt` |
| `train.py` | Treino dos dois modelos (`--modelo cnn` ou `vit`) com telemetria por época |
| `telemetria.py` | Telemetria de energia a 1 s, fronteiras de fase e metadados do nó |
| `analise_energia.py` | Energia (CCF + GPU) a partir dos dados brutos, comparada ao NVML |
| `analise_comparativa.py` | Tabelas, figuras e guia para o relatório (só numpy, pandas e matplotlib); gera `<saída>/relatorio/` |
| `simular_no.sh` | Simula localmente a alocação de um nó do SLURM e roda o pipeline inteiro |
| `treino.sbatch` | Ponto de entrada no SLURM (`sbatch treino.sbatch`): preprocess (se faltar), cache, janelas de base, treino e coletores (RAPL, nvidia-smi, squeue); também roda localmente com `bash treino.sbatch` e variáveis de ambiente |
| `teste_h200.sbatch` | Teste da metodologia de CPU (10% dos dados, 10 épocas, janelas de base entre os treinos); validado no job 2298320 |
| `sonda_energia.sbatch` | Sonda: quais fontes de energia o usuário lê no nó, mais a calibração do RAPL por pulsos (W por vCPU ocupada) |
| `configs/energy.yaml` | Constantes de energia e carbono, usadas só na análise |
| `docs/metodologia_energia.md` | Fórmulas, constantes e fontes do cálculo de energia e carbono |
| `docs/pendencias.md` | Decisões em aberto e riscos |
| `CONTEXTO.md` | Diário de decisões e do andamento dos testes |

## Como será desenvolvido

### Etapa 1: preparação (nó de login do NPAD, fora da medição)

1. **Ambiente:** venv criado pelo [uv](https://docs.astral.sh/uv/) com Python 3.12 (o `python3` do sistema é 3.6) e PyTorch 2.14.1+cu126 (o driver dos nós, 560.35, suporta até CUDA 12.6). Os comandos estão no topo do `requirements.txt`.

   **Cota da home (100 GB flexível):**

   | Item | Tamanho |
   |---|---|
   | Dataset bruto (`~/geobase_dataset`) | 13,5 GB |
   | `.venv` | ~5,5 GB |
   | Cache do uv (`~/.cache/uv`) | ~3,5 GB, apagável com `uv cache clean` |
   | `.npy` de teste, 10% em 512 px | 7,9 GB, apagável depois do teste |
   | `.npy` completo, 512 px | **78,6 GB** |
   | Pesos e telemetria das 20 execuções | < 1 GB |

   Tudo junto dá ~109 GB, acima da cota. Na ordem: limpar o cache do uv e apagar o `.npy` de 10% **antes** de gerar o completo (pico de ~98 GB durante o pré-processamento); depois apagar os JPEGs da home (há cópia local e no Hugging Face), ficando em ~85 GB durante os treinos.
2. **Dados:** dataset completo em `~/geobase_dataset` (baixado do Hugging Face ou copiado com `rsync`).
3. **Pré-processamento:**
   ```bash
   SLURM_CPUS_PER_TASK=16 python preprocess.py ~/geobase_dataset CAMINHO/geonamebase_prep 512
   ```
   Gera um `.npy` de ~79 GB (99.927 × 512 × 512 × 3 bytes). A decodificação de JPEG sai do laço de treino, e os dois modelos leem exatamente os mesmos bytes.

### Etapa 2: modelos e receita de treino

**CNN** (`train.py`):

| Bloco | Detalhe | Saída (512 px) |
|---|---|---|
| Stem | Conv 3×3/2 (32) → BN → ReLU | 32 × 256 × 256 |
| Blocos 1–5 | [Conv 3×3 → BN → ReLU] × 2 → MaxPool 2×2, com 32, 64, 128, 256, 512 filtros | 512 × 8 × 8 |
| Cabeça | Global average pooling → Linear(512, 90) | 90 |

Cerca de **4,7 M parâmetros**. O stem com stride 2 faz a entrada de 512 custar na GPU o mesmo que 256 com stride 1, mas preserva o detalhe das imagens "próximas", que se perde ao reduzir para 256.

**ViT** (`--modelo vit`), a partir da implementação do outro integrante:

| Componente | Detalhe |
|---|---|
| Patch embedding | Conv 32×32 com stride 32 → 16 × 16 = **256 tokens** de dimensão 192 |
| Token de classe + posição | `[CLS]` aprendido e embedding posicional aprendido (257 × 192) |
| Encoder | **9 blocos** *pre-norm*: LN → atenção (3 cabeças) → residual; LN → MLP (192→768→192, GELU) → residual |
| Cabeça | LN → Linear(192, 90) aplicado ao `[CLS]` |
| Dropout | 0 (a CNN também não tem regularização extra) |

Cerca de **4,66 M parâmetros**. O original tinha 6 blocos (3,33 M, 30% a menos que a CNN); a profundidade subiu para 9 só para equilibrar os parâmetros. Patch, dropout e profundidade são argumentos (`--patch`, `--dropout`, `--profundidade`).

**Por que as diferenças vêm do dataset e da arquitetura:** com capacidade (parâmetros), dados e receita iguais, o que sobra é como cada arquitetura lida com este dataset: classes muito desbalanceadas (32 a 9.999 imagens) e atalhos visuais (textos, alimentos, figuras humanas).

**Receita idêntica para os dois:**

| Item | Valor |
|---|---|
| Épocas | 30 |
| Batch | 128 |
| Otimizador | AdamW, lr 1e-3, weight decay 0,05 |
| Agenda | Cosseno |
| Perda | Entropia cruzada |
| Precisão | Mista bf16 (autocast), `channels_last` |
| Leitura de dados | `.npy` via memmap, DataLoader com workers, conversão para float na GPU |
| Seeds | 10 por modelo; a seed muda inicialização e ordem dos lotes, a divisão treino/validação é fixa |

### Etapa 3: execução no SLURM

- **Job array** com uma tarefa por execução, 1 GPU cada, rodando **uma por vez** (`%1`) para que nenhuma interfira na medição da outra.
- Com os dois modelos, as tarefas serão **intercaladas** (cnn s0, vit s0, cnn s1, …), para que variações ao longo do tempo afetem os dois igualmente.
- `--array=0-19%1`: o índice vira (modelo, seed) intercalados: 0 = cnn s0, 1 = vit s0, 2 = cnn s1, … 19 = vit s9.

### Etapa 4: análise e comparação

Energia total e por componente, energia por época e por imagem, curva de acurácia × energia acumulada, CO₂e e a comparação entre a estimativa do CCF e a medição real da GPU.

Como as classes são muito desbalanceadas (as 5 maiores somam 40% das imagens), a acurácia é reportada de duas formas: **geral** e **balanceada** (média do acerto de cada classe).

## Como será feita a medição

O escopo é **energia e carbono**. A pegada hídrica está fora do escopo.

### Princípio

A medição segue o método do artigo de referência, que **estima** a energia a partir de **telemetria de uso** com o modelo Cloud Carbon Footprint. Aqui, o "ambiente virtual" é o nó do NPAD alocado ao job. A coleta e o cálculo são separados: o job grava só dados brutos, e a análise aplica as fórmulas e as constantes de `configs/energy.yaml` depois. Corrigir uma constante não exige treinar de novo.

### O que é coletado

| Fonte | O quê | Situação |
|---|---|---|
| `run_<modelo>_<seed>_epocas.csv` | Por época: tempo total, tempo esperando dados, tempo de cálculo, img/s, perda, acurácia geral e balanceada de treino e validação, memória máxima da GPU | Implementado |
| `run_<modelo>_<seed>_meta.json` | Argumentos, host, IDs do SLURM, GPU e UUID, versões, nº de parâmetros, tempo total, acurácia final | Implementado |
| `run_<modelo>_<seed>_gpu.csv` | `nvidia-smi` a cada 1 s: uso, memória, potência, temperatura, clock, por UUID | Implementado |
| `run_<modelo>_<seed>_vizinhos.txt` | Jobs no mesmo nó, a cada 60 s, durante toda a execução | Implementado |
| `run_<modelo>_<seed>_rapl.csv` | Contadores RAPL do nó (2 pacotes de CPU + 2 DRAM) a cada 1 s, com `_rapl_faixa.csv` (valor em que cada contador volta a zero) | Implementado (`treino.sbatch`) |
| `run_<modelo>_<seed>_marcas.csv` | Horário de cada etapa: cache, `base_antes`, treino, `base_depois` | Implementado (`treino.sbatch`) |
| `run_<modelo>_<seed>_telemetria.csv` | A cada 1 s, com a fase corrente: % de CPU, RSS e PSS do processo de treino **e dos workers**; uso, memória, potência, energia acumulada, temperatura e clock da GPU alocada (NVML, pelo UUID); CPU, memória e rede do nó | Implementado (`telemetria.py`) |
| `run_<modelo>_<seed>_fases.jsonl` | Início, fim e energia do NVML de cada fase: `idle_baseline` (60 s com a GPU parada), `train` e `val` de cada época, gravados depois de `torch.cuda.synchronize()` | Implementado |
| `run_<modelo>_<seed>_no.json` | `lscpu`, vCPUs do nó e alocadas, memória, `nvidia-smi -q`, driver, limite de potência, `scontrol show job`, variáveis `SLURM_*`, versões, commit do git | Implementado |
| `run_<modelo>_<seed>_energia.json` | CCF por fase e componente, energia NVML, erro do CCF na GPU, CPU + DRAM medidas pelo RAPL acima da base, J/imagem (`analise_energia.py`) | Implementado |
| Carbono (ONS) e `sacct` | CO₂e e segunda referência de energia | A implementar |

A memória usada no CCF é o **PSS**, e não o RSS. Os workers leem o mesmo `.npy` por memmap, e o RSS contaria as mesmas páginas uma vez por processo.

**Teste local simulando o nó:** `bash simular_no.sh` restringe o treino a 8 CPUs com `taskset` (como `--cpus-per-task`), define variáveis `SLURM_*`, roda o `treino.sbatch` para os dois modelos e depois a análise.

Com o pipeline de dados real, os workers do DataLoader gastam CPU e memória de verdade. Por isso o uso de CPU deve somar o processo principal **e os workers**.

### Fórmulas (CCF, como no artigo, mais o termo de GPU)

Para cada fase, com duração `t` em horas:

```
E_cpu     = (vCPU_min × N_vCPU + (vCPU_max − vCPU_min) × U_vCPU) × t
E_mem     = 0,000392 kWh/(GB·h) × memória média (GB) × t
E_gpu     = (P_min + (P_max − P_min) × U_gpu) × N_gpu × t          ← extensão (o artigo não tem GPU)
E_storage = 0,0012 kWh/(TB·h) × armazenamento reservado (TB) × t
E_net     = 0,001 kWh/GB × tráfego de rede (GB)   ← fora do total (ver abaixo)

E_total   = (E_cpu + E_mem + E_gpu + E_storage + E_net) × PUE
```

As constantes e suas fontes estão em [docs/metodologia_energia.md](docs/metodologia_energia.md) e `configs/energy.yaml` (EPYC 4ª geração: 0,739 / 2,282 W por vCPU; H200: `P_max` = 700 W; PUE 1,17 até o NPAD informar o real).

O termo de rede fica fora do total: o psutil só dá os contadores do nó inteiro, que no nó compartilhado registraram ~4 GB/min de tráfego dos vizinhos com a nossa GPU parada. O treino lê o `.npy` do cache de páginas, aquecido antes da medição.

### CPU medida: linha de base do nó

O RAPL mede o nó inteiro, que é compartilhado. Cada execução fica entre duas janelas sem treino (`JANELA`, 180 s):

```
base       = média da potência do nó (CPU + DRAM) nas janelas antes e depois
E_cpu_med  = (potência média do nó na fase − base) × duração da fase
W_por_vCPU = (potência na fase − base) / vCPUs ocupadas (psutil)
```

No teste (job 2298320), as bases variaram menos de 2 W (~250 W) com vizinhos entrando e saindo, e o treino ficou +26 a 32 W acima: 7–8 W por vCPU ocupada, igual à calibração por pulsos (8,5 W) e 4–6× o coeficiente do CCF (1,54 W). A parte estática do nó (a base) é dividida com os outros jobs e não entra.

### Carbono

```
CO2_operacional = E_total × intensidade de carbono (hora de início do job)
CO2_embutido    = 1,61079 tCO2e × (t / 4 anos) × (vCPUs alocadas / vCPUs do nó)
```

A intensidade horária vem do dataset aberto do ONS *Geração por Usina em Base Horária*, subsistema **Nordeste**, ponderada pelos fatores de ciclo de vida do IPCC AR5.

### Validação

O CCF é um modelo de estimativa. O contador de energia do NVML dá a **energia real da GPU**, e o RAPL acima da base dá a **CPU + DRAM real** atribuível ao treino. Comparar cada uma com o CCF mede o erro do método do artigo (fig. 4 e fig. 7 da análise). Esse erro é um resultado do trabalho.

## Referências

- Saavedra, Mendes e Ferreira. *Environmental Impact of CI/CD Pipelines*. arXiv:2510.26413.
- Cloud Carbon Footprint: metodologia de estimativa de energia e carbono em nuvem.
- ONS: Dados Abertos, *Geração por Usina em Base Horária*.
- NPAD/UFRN: [hardware](https://npad.ufrn.br/npad/hardware), [comandos SLURM](https://npad.ufrn.br/tutorials/intermediate/slurm_commands/), [job array](https://npad.ufrn.br/tutorials/advanced/job_array/).
