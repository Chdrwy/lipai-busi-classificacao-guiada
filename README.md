# Classificação Guiada por Segmentação no Dataset BUSI

Projeto desenvolvido no programa **Onboarding LIPAI (2S-2026)** — Faculdade de Computação (FACOM), Universidade Federal de Uberlândia (UFU).

**Pergunta central:** recortar imagens de ultrassom mamário com base em máscaras previstas de segmentação melhora o desempenho da classificação (F1-macro) em comparação ao uso de imagens completas?

## Principais resultados (teste, `n = 117`, média ± DP em 3 sementes)

### Segmentação (Etapa 2 — U-Net + MobileNetV2, 6,63 M)
| Dice total | Dice sem vazias (`n = 97`) | IoU total | Dice normal | Dice benigna | Dice maligna | FP em normais (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0,7960 ± 0,0287 | 0,7677 ± 0,0241 | 0,7275 ± 0,0306 | 0,9333 ± 0,0577 | 0,7788 ± 0,0298 | 0,7441 ± 0,0161 | 6,67 ± 5,77 |

### Classificação (Etapa 1 vs. Etapa 3 — ResNet-18, 11,18 M, *transfer learning*)
| Entrada | Acurácia (%) | Acur. bal. (%) | F1-macro | Rev. normal | Rev. benigna | Rev. maligna | AUC-ROC (mal.) | McNemar *p* (S0 / S1 / S2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Imagem inteira (Etapa 1) | 85,47 ± 0,85 | 86,06 ± 2,27 | 0,8503 ± 0,0117 | 0,9167 ± 0,0764 | 0,8586 ± 0,0087 | 0,8065 ± 0,0000 | 0,9032 ± 0,0178 | — |
| Recorte, másc. prevista (Etapa 3) | 80,34 ± 0,86 | 81,12 ± 2,68 | 0,7905 ± 0,0141 | 0,9167 ± 0,0764 | 0,8182 ± 0,0303 | 0,6989 ± 0,0492 | 0,9052 ± 0,0047 | 0,1185 / 0,3833 / 0,2101 |
| Recorte, másc. real (controle) | 86,61 ± 1,30 | 87,71 ± 2,24 | 0,8688 ± 0,0171 | 0,9833 ± 0,0289 | 0,8737 ± 0,0350 | 0,7742 ± 0,0645 | 0,8886 ± 0,0127 | 1,0000 / 0,4807 / 1,0000 |

Os resultados não forneceram evidências suficientes para sustentar a hipótese de superioridade da classificação guiada (H1).

## Estrutura do repositório

    lipai-busi-classificacao-guiada/
    ├── README.md
    ├── LICENSE
    ├── splits.csv                                    # Divisão estratificada fixa 70/15/15 (780 imagens)
    ├── notebooks/
    │   ├── etapa1_classificacao_busi.ipynb
    │   ├── etapa2_segmentacao_busi.ipynb
    │   ├── etapa3_classificacao_guiada_busi.ipynb
    │   └── etapa4_figuras_e_estatisticas.ipynb       # Gera Fig. 1, Fig. 2, ZIPs train/val e métricas extras
    ├── planilhas/
    │   ├── P1_classificacao.xlsx
    │   ├── P2_segmentacao.xlsx
    │   ├── P3_guiada.xlsx
    │   └── P4_por_imagem.xlsx
    └── resultados/
        ├── etapa1/                                   # matriz_confusao_*.png
        ├── etapa2/                                   # painel_sobreposicoes_seed0/1/2.png + mascaras_previstas_teste.zip
        ├── etapa3/                                   # matriz_confusao_*.png, painel_recortes_etapa3_exemplos.png,
        │                                             # recortes_teste_etapa3.zip, recortes_train_val_seed0/1/2.zip,
        │                                             # registro_recortes_etapa3.csv, etapa3_predicoes_teste_controle_real.csv,
        │                                             # mudancas_decisao_por_classe.csv
        └── artigo/                                   # fig1_fluxo_v2.pdf, fig1_fluxo_v2.png, fig2_exemplos_4x4.png

## Rastreabilidade e dados

* **Dataset:** *Breast Ultrasound Images* (BUSI — Al-Dhabyani et al., *Data in Brief*, 2020, DOI: `10.1016/j.dib.2019.104863`), com 780 imagens (437 benignas, 210 malignas e 133 normais). As imagens originais **não** são redistribuídas neste repositório; baixe o dataset na fonte oficial e coloque como `busi.zip` na pasta raiz do projeto.
* **Partição fixa (`splits.csv`):** 546 treino (93N / 306B / 147M), 117 validação (20N / 65B / 32M) e 117 teste (20N / 66B / 31M), `random_state = 42`.
* **SHA-256 (`splits.csv`):** `7295bf4e90714c9ff6c6ce7ff77faa4648f0834bfca34ba51530970a1b0ad67f`
* **Checkpoints (`.pt`):** omitidos do GitHub pelo tamanho dos arquivos.

## Notas metodológicas e tempos computacionais

* **Ambiente:** Google Colab, GPU NVIDIA Tesla T4, PyTorch `2.14.1+cu130`, `torchvision 0.29.1+cu130`. Sementes fixas: `0, 1, 2`.
* **Equivalência experimental (Etapa 1 vs. Etapa 3):** arquitetura, inicialização, otimizador (`AdamW`), taxas de aprendizado (`3e-5` / `1e-4`), `batch_size = 32`, pesos por classe (`1,9570`, `0,5948`, `1,2381`) e limite de 50 épocas foram mantidos idênticos. Na transposição do código ocorreram duas pequenas divergências: `ColorJitter` de `±20%` (Etapa 1) vs. `±15%` (Etapa 3) e critério de melhoria do *early stopping* de `> 0` (Etapa 1) vs. `+1e-4` (Etapa 3).
* **Tempos de inferência (média ± DP):**
  * Etapa 1 (`DataLoader`, sem *warm-up*, imagens originais): `12,36 ± 3,11 ms/img`.
  * Etapa 2 (`DataLoader` + máscaras reais, com *warm-up*): `19,38 ± 0,61 ms/img`.
  * Etapa 3 — prevista (recortes pré-salvos `224×224`, com *warm-up*): `4,52 ± 1,27 ms/img` (`0,90 ± 0,02 ms/img` *forward* puro em GPU).
  * Etapa 3 — controle real: `3,68 ± 0,03 ms/img` (`0,90 ± 0,01 ms/img` *forward* puro em GPU).
  * *Em uso real, o custo da classificação guiada soma segmentação + geração do recorte + classificação.*

## Como reproduzir

1. Envie o `busi.zip` e o `splits.csv` para `Meu Drive/projeto_lipai/`.
2. Execute os notebooks em `notebooks/` na ordem `etapa1` → `etapa2` → `etapa3` (em GPU T4) e, por fim, `etapa4_figuras_e_estatisticas.ipynb` (em CPU).
3. Nos notebooks com trava `RETREINAR = False`, altere para `True` apenas se desejar sobrescrever checkpoints já salvos.

## Licença

O código deste repositório está sob licença **MIT** (ver `LICENSE`). Essa licença **não** se aplica ao dataset BUSI, que permanece sujeito aos termos definidos pelos autores originais.
