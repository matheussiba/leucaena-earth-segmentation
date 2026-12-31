# Checklist de auditoria do modelo — preparação para a defesa

> Data: 10 Dez 2026 · Projeto leucaena.earth (doutorado ESALQ/USP)
> Objetivo: responder, ponto a ponto, **como cada questão foi tratada no código**, e **o que ainda falta tratar**, para defender os resultados **F1 = 0.993 / IoU = 0.986**.

---

## 0. De onde vêm os números (ler antes de tudo)

Os valores **F1 0.993 / IoU 0.986** são do **benchmark de arquiteturas (MA‑Net)** do pipeline
**late‑fusion multitarefa** (`scripts/manet-latefusion-multitask/`, proposta `AIC2026/overleaf/main.tex`).
**Não** são do `exp_4` ResUNet de `reports/RESULTADOS.md` (aquele dá F1 leucaena ≈ 0.952).

Dois experimentos de seleção, ambos **no holdout rotulado da área piloto (Rio das Pedras)**:
- **Patch‑size (MA‑Net):** 256 px melhor → F1 0.999 / IoU 0.998.
- **Backbone (6 redes a 256 px):** MA‑Net melhor → **F1 0.993 / IoU 0.986**.

Enquadramento honesto (já está no `main.tex`, Seção "Scope and limitations"):
as métricas são **evidência relativa de seleção de modelo**, medidas **só onde há anotação**,
em **uma única área piloto** e com **um único run por configuração** — **não** são acurácia estadual.

Arquivos‑chave:
- `scripts/manet-latefusion-multitask/01_build_labels.py` — rótulos + split 80/20 por polígono.
- `scripts/manet-latefusion-multitask/02_train.py` — dataset on‑the‑fly, split em blocos, oversampling, loss, métricas.
- `scripts/manet-latefusion-multitask/run_02_train_docker.ps1` — hiperparâmetros do run.
- `AIC2026/overleaf/main.tex` — descrição metodológica.

Legenda de status: ✅ tratado · ⚠️ parcial · ❌ ainda não tratado.

---

## As 5 perguntas prioritárias (respostas prontas)

### 1) How did you prevent spatial leakage between training, validation and test?
**Como foi tratado (✅/⚠️):** Em dois níveis.
1. **Treino/teste = split 80/20 por polígono**, estratificado por classe, **polígonos inteiros** vão
   para um só conjunto (`01_build_labels.py`, `train_ratio=0.8`; gera `ITCs_labels_train.tif` e
   `ITCs_labels_test.tif` separados). Nenhum polígono é fatiado entre conjuntos.
2. **Treino/validação = split espacial em blocos de 1024×1024 px** (`02_train.py::_split_blocks`,
   `--val_fraction 0.2 --val_block_size 1024`). Blocos inteiros vão para treino **ou** validação;
   `_window_in_split` **descarta qualquer patch (256 px) que cruze a fronteira** entre blocos, então
   **nenhum pixel é compartilhado** entre treino e validação (exige patch ≤ bloco, 256 ≤ 1024). Os
   blocos são sorteados separadamente entre blocos **com** e **sem** rótulo, garantindo objetos e
   fundo em ambos os lados.

**O que falta (⚠️/❌):**
- O split treino/teste por polígono é **aleatório dentro da classe** — **não há buffer de distância**
  entre polígonos de treino e de teste. Polígonos vizinhos (autocorrelação espacial) podem cair em
  conjuntos diferentes. Falta um **split espacial em blocos também para o teste** (ou buffer).
- Falta uma **avaliação espacial totalmente independente** (outro município / outra cena) — é o
  próximo passo declarado na proposta.

### 2) How can you explain such high F1/IoU, and how did you rule out overfitting?
**Como foi tratado (⚠️):**
- As métricas são calculadas **só dentro dos pixels rotulados** (`ignore_index=0`, código 0 = não
  rotulado é excluído). Ou seja, o modelo é avaliado em polígonos de leucaena (classe 1) contra
  **negativos explícitos anotados** (códigos 2–5), não contra a paisagem aberta inteira. Isso é um
  problema **mais fácil** e explica parte dos números altos — e é por isso que você os trata como
  evidência relativa, não como acurácia operacional.
- Overfitting é monitorado comparando **loss e métricas de treino vs. validação por época**
  (`run_epoch` roda nos dois conjuntos; curvas registradas). Validação é **espacialmente disjunta**
  (blocos 1024), então val ≈ treino indica ausência de overfitting grave.
- Regularização presente: **label smoothing 0.1**, **soft Dice + CE**, **multitarefa** (cabeça de
  regressão de stand‑membership atua como regularizador), encoders **pré‑treinados (ImageNet)**.

**O que falta (❌):**
- **Cada número vem de um único run** → ler como ranking, não como diferença significativa. Falta
  **repetição com múltiplas seeds** e **intervalo de confiança**.
- Falta confirmar que os **números finais vêm do TESTE** (polígonos held‑out), e **não** do mesmo
  holdout usado para escolher patch‑size e backbone (senão a seleção é otimista). Hoje a proposta
  reporta "labeled holdout" para seleção **e** resultado — **separar seleção (validação) de reporte
  (teste)**.

### 3) How representative is the pilot of São Paulo's variability?
**Como foi tratado (⚠️):** Rio das Pedras é declarado explicitamente como **área piloto** para
desenvolver/validar o pipeline, não como amostra representativa do estado.
**O que falta (❌):** uma única área tem variabilidade limitada de solo, fenologia, atmosfera e
mosaico urbano/rural/florestal. Falta expandir rótulos pelos biomas de SP e rodar avaliação em
regiões independentes (domain shift). Declarado como próximo passo.

### 4) How did class imbalance affect training, and how did oversampling influence results?
**Como foi tratado (✅):**
- **Oversampling por classe** (`_oversample_coords`): replica os **centros de patch** das classes
  minoritárias **com reposição** até igualar a classe majoritária — aplicado **só no treino** e
  **dentro do split** (não vaza para validação). Replica **centros** (amostra patches diferentes com
  mais frequência), não pixels duplicados idênticos.
- **Pesos de classe por frequência inversa** no CE + **soft Dice** (robusto a desbalanceamento).
- Fundo não rotulado entra como `ignore_index` e não polui a loss.

**O que falta (⚠️):** quantificar a proporção original leucaena/negativos e fazer **ablação do
oversampling** (com vs. sem) para mostrar o efeito isolado nas métricas.

### 5) Can you confidently claim the model generalizes to geographically independent areas?
**Resposta honesta (❌):** **Não ainda.** Os resultados demonstram **capacidade de aprender a
assinatura óptico‑estrutural da leucaena na área piloto** e servem para **selecionar modelo**.
Generalização geográfica independente **ainda não foi medida** — é exatamente o objeto da avaliação
espacial independente planejada e da colaboração para expandir rótulos. Afirmar generalização agora
seria exagero; o correto é apresentar isso como hipótese a validar.

---

## Seção 1 — Split dos dados

**1. Separação por polígono** — ✅ `01_build_labels.py` separa 80/20 **por polígono inteiro**,
estratificado por classe (`grp.sample(frac=0.8)` por grupo), antes de rasterizar e extrair patches.
Rasters de treino e teste são arquivos distintos. *Falta:* confirmar que nenhuma classe pequena fica
sem representação no teste.

**2. Spatial leakage** — ⚠️ Mitigado no treino/val (blocos 1024 disjuntos, patches de fronteira
descartados). *Falta:* no treino/teste o split por polígono é aleatório, **sem buffer de distância**;
polígonos próximos podem estar em conjuntos diferentes. Tratar com split espacial em blocos / buffer
também no teste.

**3. Blocos espaciais 1024×1024** — ✅ `_split_blocks` divide o raster em blocos 1024; `frac=0.2` dos
blocos → validação, sorteados separadamente entre blocos com e sem rótulo. `_window_in_split`
**descarta patches que cruzam fronteira**. A 0.25 m, 1024 px = **256 × 256 m** por bloco — grande o
suficiente para conter maciços inteiros e manter autocorrelação local dentro de um mesmo bloco.
*Falta:* nada crítico; eventualmente reportar quantos blocos/área ficaram em cada lado.

**4. Independência treino/val/teste** — ⚠️
- Teste usado para ajustar o modelo? **Não deve** — é raster separado por polígono. *Confirmar que o
  teste não entrou na seleção de patch/backbone.*
- Validação usada para escolher backbone? **Sim** (é o papel dela) — correto, desde que o **teste**
  seja o número final reportado.
- Reuso/duplicação de patches entre conjuntos? **Não** entre treino/val (fronteira descartada);
  oversampling duplica centros **só dentro do treino**.
*Falta:* deixar explícito no texto qual conjunto gerou cada tabela (validação = seleção; teste =
reporte final).

---

## Seção 2 — Patches e imagens

**5. Overlapping patches** — ✅ Patches **256 px**, centros nos pixels rotulados, amostrados
on‑the‑fly. Entre treino/val, patches que cruzam a fronteira do bloco são **descartados** → patches
sobrepostos **não** caem em conjuntos diferentes. *Falta:* documentar o stride efetivo de amostragem
e checar sobreposição treino↔teste (ver ponto 2).

**6. Background e pixels não anotados** — ✅ Raster de rótulo com **6 códigos**: 0 = **não rotulado
(ignore)**, 1 = leucaena, 2–5 = negativos explícitos. `ignore_index` (código 0) é **excluído da loss
e das métricas** (NoData/ignore, **não** tratado como background). Pixels fora de polígono = 0 =
ignorados. *Consequência honesta:* as métricas **não medem falso positivo na paisagem aberta** (fora
de polígono). *Falta:* uma cena totalmente anotada ou negativos amostrados no fundo para medir FP
real.

**7. Qualidade das anotações** — ❌/⚠️ Rótulos vêm de *crowdmapping* revisado na plataforma; há
filtro de altura (**CHM ≤ 4 m recodificado como não rotulado**) para limpar sub‑bosque/gaps.
*Falta:* checar erros de delineamento, confusão com outras espécies, e se as anotações são da
**mesma data** da imagem; quantificar incerteza de borda (hoje modelada pela rampa de ±5 m da cabeça
de regressão).

---

## Seção 3 — Treinamento

**8. Class imbalance** — ✅ Ver pergunta 4 (oversampling por classe só no treino + pesos inverse‑freq
+ Dice). *Falta:* reportar a proporção bruta e ablação do oversampling.

**9. Overfitting** — ⚠️ Monitorado por train vs. val (loss, IoU, F1 por época) com validação
espacialmente disjunta. Benchmark roda **épocas fixas** (20 no paper; `--epochs 60` na v2 atual), sem
early stopping explícito. *Falta:* curvas publicadas por run, múltiplas seeds, early stopping/checkpoint
pelo melhor val.

**10. Escolha do backbone** — ✅ 6 backbones (U‑Net, U‑Net++, LinkNet, MA‑Net, ResUNet, BPAT‑UNet),
**mesmo patch (256), mesmas épocas (20), mesma LR (1e‑4), mesma loss, encoders pré‑treinados** — só
muda a arquitetura. MA‑Net vence em F1 e IoU. *Falta:* garantir que a escolha foi pela **validação**
e o número reportado pelo **teste**; idealmente média de seeds.

---

## Seção 4 — Métricas

**11. F1 e IoU** — ✅ Implementados em `scores_from_counts`:
`IoU = TP/(TP+FP+FN)`, `Precision = TP/(TP+FP)`, `Recall = TP/(TP+FN)`,
`F1 = 2·P·R/(P+R)`. Contagens de `compute_binary_class_counts` para a classe 1 (leucaena),
ignorando código 0.

**12. Métricas por classe** — ⚠️ F1/precision/recall/IoU calculados **para a classe leucaena (1)**;
mIoU médio sobre classes não‑ignore em `compute_segmentation_metrics`. *Falta:* reportar **matriz de
confusão** completa e métricas de **cada** classe (2–5), além de macro/weighted F1, no relatório da
defesa.

**13. Pixel vs. polígono** — ⚠️ Métricas são **por pixel, micro‑averaged** (somatório global de
TP/FP/FN). *Falta:* métrica **por polígono / por objeto** (ex.: desempenho em maciços pequenos vs.
grandes), que a banca pode pedir — hoje não existe.

---

## Seção 5 — Generalização espacial e geográfica

**14. Generalização para outras regiões** — ❌ Só testado na piloto. *Falta:* avaliar em municípios
com solos, fenologia e atmosfera diferentes; urbano/rural/florestal. Próximo passo declarado.

**15. Domain shift** — ❌ Não medido. *Falta:* testar robustez a iluminação, sazonalidade, estágio de
desenvolvimento, sensor/resolução; estratégias (normalização por domínio, aumento de cobertura de
rótulos, fine‑tuning por região).

---

## Seção 6 — Cuidados específicos da leucaena

**16. Confusão espectral** — ⚠️ Tratado por **design** (fusão óptico‑LiDAR: CHM separa leucaena de
herbáceas de cor parecida; óptico separa de arbóreas de altura parecida) e por **negativos explícitos
(códigos 2–5)**. *Falta:* quantificar quais classes mais confundem (análise da matriz de confusão).

**17. Resolução espacial** — ⚠️ 0.25 m; patch 256 px = 64 × 64 m. *Falta:* avaliar deteção de
**indivíduos isolados vs. maciços** (hoje o alvo é "stand/maciço", não copa isolada).

**18. Sazonalidade** — ❌ Não tratado. *Falta:* verificar mudança de assinatura espectral ao longo do
ano e efeito da data de aquisição.

**19. Escala de aplicação** — ✅ (conceitualmente) Diferenciado no texto: desempenho experimental na
piloto ≠ generalização ≠ operação estadual. *Falta:* execução tiled em área maior + avaliação
independente antes de qualquer alegação estadual.

---

## Checklist de auditoria (15 itens)

| # | Item | Status | Nota |
|---|------|:------:|------|
| 1 | Entendo o split 80/20 por polígono | ✅ | `01_build_labels.py`, `train_ratio=0.8`, por classe, polígono inteiro |
| 2 | Sei diferenciar treino/val/teste | ✅ | treino/teste por polígono; val = blocos 1024 dentro do treino |
| 3 | Polígonos não fatiados entre conjuntos | ✅ | split no nível do polígono antes de rasterizar |
| 4 | Patches sobrepostos não cruzam conjuntos | ✅/⚠️ | ok treino↔val (fronteira descartada); verificar treino↔teste |
| 5 | Entendo os blocos 1024×1024 | ✅ | `_split_blocks` + `_window_in_split`; 1024 px = 256 m |
| 6 | Sei explicar o F1 | ✅ | `scores_from_counts`, por pixel, classe 1 |
| 7 | Sei explicar o IoU | ✅ | TP/(TP+FP+FN), ignora código 0 |
| 8 | Conheço matriz de confusão e métricas por classe | ⚠️ | falta gerar/reportar matriz e classes 2–5 |
| 9 | Sei como foi o oversampling | ✅ | `_oversample_coords`, por classe, só no treino, com reposição |
| 10 | Sei avaliar overfitting | ⚠️ | train vs. val (val disjunta); falta seeds/early stopping |
| 11 | Critérios de seleção do backbone | ✅/⚠️ | mesma config, 256 px; falta garantir seleção=val, reporte=teste |
| 12 | Piloto ≠ acurácia estadual | ✅ | declarado explicitamente |
| 13 | Efeitos de sazonalidade / domain shift | ❌ | não medido |
| 14 | Limitações das anotações | ⚠️ | filtro CHM≤4 m; falta auditoria de qualidade/data |
| 15 | Generalização espacial | ❌ | não testada fora da piloto |

---

## Pendências priorizadas (o que atacar antes da defesa)

1. **Separar seleção de reporte:** escolher patch/backbone pela **validação**; reportar o número
   final **no teste** (polígonos held‑out). Deixar isso explícito em texto/tabela.
2. **Split espacial / buffer também no teste** (não só por polígono aleatório) → elimina
   autocorrelação residual entre treino e teste.
3. **Matriz de confusão + métricas por classe (2–5)** e **métrica por polígono/objeto**.
4. **Medir FP na paisagem aberta** (cena totalmente anotada ou negativos amostrados no fundo).
5. **Múltiplas seeds + intervalo de confiança** (hoje 1 run por config).
6. **Ablação do oversampling** e **ablação da fusão** (óptico‑only, LiDAR‑only, concat, gated,
   cross‑attention) — já planejadas.
7. **Avaliação espacial independente** (outro município) + estratégias de **domain shift** e
   **sazonalidade**.
8. **Auditoria de anotações:** data vs. imagem, erros de borda, confusão com espécies similares.

> Postura na banca (conselho‑chave): não defenda perfeição. Mostre que conhece as limitações, as
> fontes de viés e exatamente o que os números **permitem** concluir (seleção de modelo na piloto),
> e o que **ainda não** permitem (acurácia estadual / generalização). Isso é mais convincente que
> métricas altas.
