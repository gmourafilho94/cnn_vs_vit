# Pendências, valores a confirmar e riscos

## A confirmar com o NPAD

| # | Pendência | Impacto | Como resolver |
|---|---|---|---|
| 1 | Os nós de computação têm acesso à internet? | Por padrão, tudo que precisa de rede roda no nó de login | Resposta do NPAD |
| 2 | Como o Python é provido (module, conda, container)? | Instalação do ambiente | Resposta do NPAD |
| 3 | Versão do driver NVIDIA nos nós H100 | Escolha da versão CUDA do PyTorch | Smoke test (`nvidia-smi`) |
| 4 | Tempo máximo da partição `gpu-8-h100` | `--time` do job array | `sinfo -p gpu-8-h100` |
| 5 | A contabilização de energia do SLURM está ativa? | Segunda referência de validação | `sacct -o ConsumedEnergy` no smoke test |
| 6 | PUE real do datacenter do NPAD | Substituir os valores das Américas do artigo | Perguntar ao NPAD |
| 7 | Leitura de RAPL nos nós (AMD) é permitida a usuários? | Possível medição real da CPU | Smoke test (`/sys/class/powercap`) |

## Valores a preencher em `configs/energy.yaml`

| Constante | Situação |
|---|---|
| `cpu.vcpu_min_w` / `vcpu_max_w` | **Resolvido:** CCF "EPYC 4th Gen" (AWS), 0,7391 / 2,2822 W. Confirmar no smoke test que o `lscpu` do nó mostra mesmo o EPYC 9654 |
| `datacenter.pue` | Ver item 6 acima |

## Riscos conhecidos

| Risco | Mitigação |
|---|---|
| **Nó compartilhado:** outros jobs no mesmo nó H100 afetam métricas do nó e podem afetar o desempenho (memória, PCIe, temperatura) | CCF usa métricas do processo e da GPU alocada; métricas do nó ficam registradas para detectar interferência; modelos intercalados no array |
| **Cota da home (100 GB flexível):** dataset (13,5 GB) + `.npy` de 512 (~79 GB) ficam perto do limite | Apagar os JPEGs após o pré-processamento ou gerar o `.npy` em scratch/NVMe local |
| **`.npy` num sistema de arquivos de rede:** a leitura dos workers vira tráfego de rede e pode limitar o treino (`t_dados_tr` alto) | Copiar o `.npy` para o NVMe local do nó no início do job, fora da medição |
| **ViT ainda não definido** para 512 px (patch 16 = 1.024 tokens; patch 32 = 256) | Definir com o outro integrante; manter a mesma receita da CNN |
| **Utilização ≠ potência na GPU:** o modelo linear do CCF pode errar bastante | É justamente o que a validação com o NVML mede; reportar o erro como resultado |
| **Acurácia baixa do ViT** com 80 imagens/classe do zero | Esperado; discutir. Não usar receitas diferentes por modelo |
| **Carbono pela produção, não pelo consumo** (intercâmbio entre subsistemas ignorado) | Declarar; comparar com o fator médio do SIN (MCTI) |
| **Dataset sem licença nem documentação** | Registrar no trabalho; versionar a lista exata de imagens usadas |
| **Carbono embutido rateado por vCPU** subestima um servidor com GPUs | Manter a fórmula do artigo como resultado principal e reportar o rateio por GPU como sensibilidade |

## Achados do teste local (10% dos dados, 512 px, RTX 3060 Ti)

| Achado | Impacto | Próximo passo |
|---|---|---|
| **Classes muito desbalanceadas:** de 32 (`geo94_1`) a 9.999 imagens (`geo11_1`), mediana 363; as 5 maiores somam 40% do dataset | Acurácia geral é dominada por poucas classes; "chutar sempre `geo11_1`" já dá ~10% | Reportar também acurácia balanceada (média por classe) e matriz de confusão |
| **ViT com patch 32 custa ~1/3 da CNN** (43 × 130 ms por lote de 64; 3,3 M × 4,8 M parâmetros) | A comparação é de energia por arquitetura com a mesma receita, mas com cargas de trabalho diferentes | Decidir se é um resultado (o ViT é mais barato) ou se ajustamos para custo parecido (patch 16, mais blocos) |
| **Prefixo do arquivo agrupa imagens do mesmo lugar:** 3.628 prefixos têm mais de uma imagem (até 78) | Vazamento leve entre treino e validação | Avaliar divisão por prefixo |
| **Atalhos visuais** (textos, alimentos, figuras humanas) | A acurácia pode não medir arquitetura | Análise posterior: Grad-CAM / atenção e um conjunto de validação limpo |
