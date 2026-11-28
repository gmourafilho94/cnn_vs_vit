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
| Modelos | CNN própria × ViT, ambos implementados e treinados do zero, sem pesos pré-treinados |
| Fase medida | Somente o treino |
| Repetições | 10 seeds por modelo (0–9) |
| Infraestrutura | [NPAD/UFRN](https://npad.ufrn.br/npad/hardware), partição `gpu-8-h100` (2× AMD EPYC 9654, 3 TB RAM, 8× NVIDIA H100 80 GB SXM5), via SLURM, 1 GPU por execução |
| Método energético | Cloud Carbon Footprint (CCF), como em [Saavedra et al., arXiv:2510.26413](https://arxiv.org/abs/2510.26413), estendido com um termo de GPU e validado com o contador de energia do NVML |
| Região de carbono | Intensidade horária calculada com dados abertos do ONS, subsistema Nordeste (o NPAD fica em Natal/RN) |

## Arquivos

| Arquivo | Papel |
|---|---|
| `preprocess.py` | Roda **uma vez** fora da medição: redimensiona todas as imagens e salva `imagens_<RES>.npy` (uint8), `rotulos.npy` e `classes.txt` |
| `train.py` | Treino com telemetria por época |
| `treino.sbatch` | Ponto de entrada no SLURM (`sbatch treino.sbatch`); também roda localmente com `bash treino.sbatch` e variáveis de ambiente |
| `configs/energy.yaml` | Constantes de energia e carbono, usadas só na análise |
| `docs/metodologia_energia.md` | Fórmulas, constantes e fontes do cálculo de energia e carbono |
| `docs/pendencias.md` | Decisões em aberto e riscos |
| `CONTEXTO.md` | Diário de decisões e do andamento dos testes |

## Como será desenvolvido

### Etapa 1: preparação (nó de login do NPAD, fora da medição)

1. **Ambiente:** venv no `$HOME` com PyTorch compatível com o driver CUDA dos nós H100.
2. **Dados:** dataset completo em `~/geonamebase_raw` (baixado do Hugging Face ou copiado com `rsync`).
3. **Pré-processamento:**
   ```bash
   SLURM_CPUS_PER_TASK=16 python preprocess.py ~/geonamebase_raw CAMINHO/geonamebase_prep 512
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

**ViT:** a definir a partir da implementação do outro integrante. Requisito: mesma entrada (512×512), mesmos dados e mesma receita abaixo.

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
- Hoje o `treino.sbatch` cobre só a CNN (`--array=0-9%1`).

### Etapa 4: análise e comparação

Energia total e por componente, energia por época e por imagem, curva de acurácia × energia acumulada, CO₂e e a comparação entre a estimativa do CCF e a medição real da GPU.

## Como será feita a medição

O escopo é **energia e carbono**. A pegada hídrica está fora do escopo.

### Princípio

A medição segue o método do artigo de referência, que **estima** a energia a partir de **telemetria de uso** com o modelo Cloud Carbon Footprint. Aqui, o "ambiente virtual" é o nó do NPAD alocado ao job. A coleta e o cálculo são separados: o job grava só dados brutos, e a análise aplica as fórmulas e as constantes de `configs/energy.yaml` depois. Corrigir uma constante não exige treinar de novo.

### O que é coletado

| Fonte | O quê | Situação |
|---|---|---|
| `run_<seed>_epocas.csv` | Por época: tempo total, tempo esperando dados, tempo de cálculo, img/s, perda e acurácia de treino e validação, memória máxima da GPU | Implementado |
| `run_<seed>_meta.json` | Argumentos, host, IDs do SLURM, GPU e UUID, versões, nº de parâmetros, tempo total, acurácia final | Implementado |
| `run_<seed>_gpu.csv` | `nvidia-smi` a cada 1 s: uso, memória, potência, temperatura, clock, por UUID | Implementado |
| `run_<seed>_vizinhos.txt` | Jobs no mesmo nó no início do treino | Implementado |
| Contador de energia do NVML nas fronteiras de época | Energia real da GPU por fase | A implementar |
| % de CPU e RSS do processo de treino e dos workers (psutil, 1 s) | Termos de CPU e memória do CCF | A implementar |
| Fase ociosa de referência (60 s antes do treino) | Potência mínima da GPU (`P_min`) | A implementar |
| Metadados do nó (`lscpu`, `nvidia-smi -q`, `scontrol show job`) e `sacct` | Caracterização do ambiente e segunda referência de energia | A implementar |

Com o pipeline de dados real, os workers do DataLoader gastam CPU e memória de verdade. Por isso o uso de CPU deve somar o processo principal **e os workers**.

### Fórmulas (CCF, como no artigo, mais o termo de GPU)

Para cada fase, com duração `t` em horas:

```
E_cpu     = (vCPU_min × N_vCPU + (vCPU_max − vCPU_min) × U_vCPU) × t
E_mem     = 0,000392 kWh/(GB·h) × memória média (GB) × t
E_gpu     = (P_min + (P_max − P_min) × U_gpu) × N_gpu × t          ← extensão (o artigo não tem GPU)
E_storage = 0,0012 kWh/(TB·h) × armazenamento reservado (TB) × t
E_net     = 0,001 kWh/GB × tráfego de rede (GB)

E_total   = (E_cpu + E_mem + E_gpu + E_storage + E_net) × PUE
```

As constantes e suas fontes estão em [docs/metodologia_energia.md](docs/metodologia_energia.md) e `configs/energy.yaml` (EPYC 4ª geração: 0,739 / 2,282 W por vCPU; H100: `P_max` = 700 W; PUE 1,17 até o NPAD informar o real).

### Carbono

```
CO2_operacional = E_total × intensidade de carbono (hora de início do job)
CO2_embutido    = 1,61079 tCO2e × (t / 4 anos) × (vCPUs alocadas / vCPUs do nó)
```

A intensidade horária vem do dataset aberto do ONS *Geração por Usina em Base Horária*, subsistema **Nordeste**, ponderada pelos fatores de ciclo de vida do IPCC AR5.

### Validação

O CCF é um modelo de estimativa. O contador de energia do NVML dá a **energia real da GPU**, e comparar as duas mede o erro do método do artigo quando estendido para GPU. Esse erro é um resultado do trabalho.

## Referências

- Saavedra, Mendes e Ferreira. *Environmental Impact of CI/CD Pipelines*. arXiv:2510.26413.
- Cloud Carbon Footprint: metodologia de estimativa de energia e carbono em nuvem.
- ONS: Dados Abertos, *Geração por Usina em Base Horária*.
- NPAD/UFRN: [hardware](https://npad.ufrn.br/npad/hardware), [comandos SLURM](https://npad.ufrn.br/tutorials/intermediate/slurm_commands/), [job array](https://npad.ufrn.br/tutorials/advanced/job_array/).
