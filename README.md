# Classificação de células sanguíneas com EfficientNetB0

**Equipe:** Felipe Brazão, Felipe Libório, Gabriel Góes e João Ricardo Almeida.

**Disciplina:** Inteligência Computacional / Machine Learning.

**Professora:** Polyana Santos Fonseca Nascimento.

**Estado:** experimento, avaliação final e testes externos concluídos. Faltam os slides.

Projeto acadêmico que classifica as oito classes de células do dataset PBC. Compara a base congelada com duas estratégias de fine-tuning (A e B) e usa Grad-CAM para explicar as previsões. A recomendação (fine-tuning B) foi registrada antes do teste. O modelo escolhido foi salvo, recarregado e aplicado a uma imagem externa. Também foi avaliado em duas bases de outros laboratórios. A discussão completa está no notebook e em `docs/discussao_final.md`.

## Preparar no Windows

Abra um terminal nesta pasta. Recomenda-se Python 3.12 e espaço livre para o dataset, o ambiente e os checkpoints.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name cnn-pbc --display-name "Python (CNN PBC)"
.\.venv\Scripts\python.exe -m jupyterlab
```

No Linux ou no macOS, os comandos são os mesmos, usando `.venv/bin/python`. Abra `CNN.ipynb` e selecione o kernel Python (CNN PBC). O código usa CUDA quando disponível. Para instalar uma edição do PyTorch compatível com sua GPU ou driver, consulte o seletor oficial: https://pytorch.org/get-started/locally/ . A instalação genérica pode usar apenas a CPU, conforme a plataforma.

## Dataset

1. Acesse https://data.mendeley.com/datasets/snkd93bnjr/1 e baixe os arquivos pela opção Download All.
2. Extraia em `data/raw`. Pode haver uma pasta intermediária como `PBC_dataset_normal_DIB`.
3. As imagens devem ficar dentro das pastas `basophil`, `eosinophil`, `erythroblast`, `ig`, `lymphocyte`, `monocyte`, `neutrophil` e `platelet`.
4. Execute o notebook na ordem. O inventário registra arquivos inválidos, canais e dimensões, e as cópias com pixels idênticos são removidas antes da divisão. Os manifestos em `data/splits` garantem a mesma divisão em qualquer máquina.

Não coloque o dataset no GitHub. Cite Acevedo et al. e preserve a atribuição CC BY 4.0. Os pesos ImageNet (cerca de 20 MB) são baixados pelo Torchvision na primeira execução e ficam em `models/pretrained`.

### Fontes externas (seção 13)

Ficam fora do Git, em `data/external/`:

1. **BCCD:** `git clone --depth 1 https://github.com/Shenggan/BCCD_Dataset.git data/external/bccd`
2. **Raabin-WBC:** baixe `TestA.rar` em https://dl.raabindata.com/Index%20of%20WBC%20Data/Index%20of%20WBC%20Cropped_double_labeled/ e extraia em `data/external/raabin/`, de modo a obter `data/external/raabin/TestA/<Classe>/*.jpg`. O arquivo está no formato RAR5. No Windows, o 7-Zip abre o arquivo. No Linux, use o `unrar` ou a libarchive, porque o `p7zip` das distribuições não abre RAR5.

## Execução

`CNN.ipynb` é o único arquivo de código. Em ordem, ele contém as definições, o treinamento, a análise, a recomendação, o teste, a inferência com imagem externa (seção 12) e o teste em fontes externas (seção 13). Cada função é definida na célula imediatamente anterior ao seu uso. Mantenha a estrutura de pastas.

As condições já treinadas são reaproveitadas a partir de `models/` e `results/metrics/`, sem novo treinamento. A execução completa leva cerca de 45 minutos na CPU. A recomendação já registrada é mantida.

No Colab, clone o repositório, instale o `requirements.txt` e selecione uma GPU. A célula de configuração encontra a raiz do projeto a partir da pasta atual. Salve dados e resultados em armazenamento persistente antes de encerrar a sessão.

## Usar o modelo salvo

`models/selected.pt` é o modelo recomendado (fine-tuning B). O arquivo contém o `state_dict`, a arquitetura, as classes, o tamanho de entrada e a normalização. Para usar o modelo sem treinar e sem o dataset, siga estes passos:

1. instale o `requirements.txt`;
2. em `CNN.ipynb`, execute a configuração inicial e as células de definição;
3. execute a seção 12, trocando `IMAGE_PATH` e `EXPECTED_CLASS` pela imagem desejada.

A função `predict` devolve as probabilidades das oito classes e mostra o Grad-CAM da classe prevista. O pré-processamento é o mesmo do treino: RGB, resize 224×224 bicúbico e normalização ImageNet. O modelo só é confiável para imagens no padrão do PBC; a seção 13 detalha as condições.

## Protocolo

| Condição | Base ajustada | Learning rate | Épocas |
|---|---|---:|---:|
| `frozen` | Nenhuma; somente o classificador | 0,001 | 15 |
| `ft_a` | `features[6:]` e classificador | 0,0001 | 12 |
| `ft_b` | `features[4:]` e classificador | 0,00001 | 12 |

AdamW, batch 32, weight decay 0,0001 e paciência 4, com checkpoint pelo macro F1 de validação. A e B recarregam, cada uma, o mesmo checkpoint congelado e usam um otimizador novo. As estatísticas do BatchNorm ficam fixas nas três condições. O seed é reiniciado em cada condição para controlar o embaralhamento e as transformações.

Holdout estratificado 70/15/15 com semente 42. RGB, resize 224×224 bicúbico, escala [0,1] e normalização ImageNet. O resize direto preserva a célula inteira; é uma escolha explícita, diferente do resize com recorte central do preset oficial. Flip e rotação de até 20° são aplicados somente no treino.

Seleção: maior macro F1 na validação. Em caso de empate exato, vence o menor tempo e, depois, o menor número de parâmetros. São medições em uma única divisão e uma única semente, sem teste de significância estatística.

## Resultados

| Condição | Macro F1 na validação | Macro F1 no teste | Macro F1 externo |
|---|---:|---:|---:|
| Base congelada | 89,31% | 89,69% | 10,92% |
| Fine-tuning A | 97,38% | 98,01% | 48,51% |
| Fine-tuning B (recomendado) | 98,19% | 98,25% | 23,44% |

Validação: 2.561 imagens; teste: 2.562 imagens do PBC. O tempo da A (cerca de 89 min) é uma estimativa, e a tabela do notebook identifica isso.

- **Imagem externa (seção 12):** neutrófilo do Wikimedia Commons, previsto como plaqueta com score de 86,45%. O erro foi mantido e discutido, sem alterar o modelo; os detalhes estão em `docs/demonstracao_externa.md`.
- **Fontes externas (seção 13):** 4.409 imagens do Raabin-WBC e do BCCD. Não há sinal de overfitting às imagens de treino, mas o modelo é fortemente especializado no estilo de imagem do PBC (coloração, nitidez, equipamento).

## Organização e entrega

| Arquivo/pasta | Finalidade |
|---|---|
| `CNN.ipynb` | Único arquivo de código: explicações, etapas executáveis e inferência |
| `data/splits` | Manifestos de treino, validação e teste |
| `models` | `frozen.pt`, `ft_a.pt`, `ft_b.pt` e `selected.pt` (versionados no Git, sem LFS) |
| `results` | Curvas, tabelas, previsões, configurações, mapas e `environment.json` com as versões usadas |
| `docs` | Auditoria do dataset, discussão final, demonstração externa e preparação para a defesa |
| `slides/roteiro.md` | Roteiro da apresentação de até 12 minutos |

O Git inclui os checkpoints e a fotografia externa. O dataset bruto, as fontes externas, o ambiente e o cache dos pesos ImageNet ficam fora dele.

## Limitações

- Não há separação por paciente, porque o dataset não traz identificadores de pacientes. Imagens do mesmo paciente em divisões distintas podem inflar o desempenho.
- A deduplicação exata não remove imagens apenas semelhantes.
- Os dados vêm de um único contexto de aquisição. A seção 13 mostra a queda de desempenho em outros laboratórios.
- O score softmax não é uma probabilidade clínica calibrada. Fora do PBC, 34% dos erros têm score acima de 0,90.
- O projeto classifica tipos celulares e não diagnostica doenças. O Grad-CAM dá uma localização aproximada e sugere hipóteses, mas não prova causalidade.

## Referências

- Acevedo et al. Dataset PBC, versão 1 (2020). https://doi.org/10.17632/snkd93bnjr.1
- Artigo associado ao dataset: https://doi.org/10.1016/j.cmpb.2019.105020
- Tan, M.; Le, Q. V. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019. https://arxiv.org/abs/1905.11946
- Torchvision EfficientNetB0: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html
- Selvaraju et al. Grad-CAM. ICCV, 2017. https://arxiv.org/abs/1610.02391
- Kouzehkanan et al. Raabin-WBC. Scientific Reports, 2022. https://doi.org/10.1038/s41598-021-04426-x
- BCCD Dataset (licença MIT). https://github.com/Shenggan/BCCD_Dataset
