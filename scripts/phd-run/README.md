# Runner PhD (pool de tiles + AOI vetorial + registry)

Um motor (`02_train.py --arch ...`) para todas as redes, configurado por
`experiments/<rede>/<nome>/experiment.yaml` sob `PHD_RUN_ROOT`.

Esse YAML e o **rascunho** do proximo run. Ao iniciar `labels`/`train`/`predict`/`post`
com `-run run-00N`, o runner grava uma copia imutavel em
`experiments/<rede>/<nome>/run-00N/experiment.yaml` (+ `config:` no `run.yaml`).
Editar o rascunho para o run-002 **nao apaga** o que o run-001 usou.

Wrappers na **raiz do repo**: `run.ps1` / `run.cmd` (preferir `.cmd` no lab).

## PowerShell (lab / home)

Rode **sempre no PowerShell** a partir da raiz do repo. No lab a ExecutionPolicy
costuma bloquear `.ps1` e o Windows pode abrir o arquivo no editor — use o `.cmd`
(ou Bypass explícito):

```powershell
cd C:\Users\CMQ\Documents\MSB\0-GITHUB\leucaena-earth-segmentation   # lab
# cd <seu-clone>                                                      # home

# Preferido no lab:
.\run.cmd labels -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# Se precisar chamar o .ps1 direto:
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 labels -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001
```

Ordem típica (`all` já roda LiDAR python + 1–4):

```powershell
.\run.cmd all -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001
```

Ou por fase (LiDAR python é o default de `.\run_lidar.cmd`):

1. `.\run_lidar.cmd -aoi ...`   (ou incluso no `all`)
2. `.\run.cmd labels  ... -run run-001`
3. `.\run.cmd train   ... -run run-001`
4. `.\run.cmd predict ... -run run-001`
5. `.\run.cmd post    ... -run run-001`

## .env (por PC)

```dotenv
PHD_RUN_ROOT=E:/dados-msb/00_leucaena-earth-experiments   # lab
# PHD_RUN_ROOT=C:/00_PHD_MSB_RUN                           # home
TRAIN_PROFILE=lab   # home | lab  (batch/workers via profiles no experiment.yaml)
R_BIN=C:/Program Files/R/R-4.6.1/bin/Rscript.exe
```

## Mask de AOI (treino mais rapido / sem buraco)

So ativa com **`-mask`** (nao e automatico):

```powershell
# AOI full (sem mask)
.\run.cmd all -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# AOI recortado: le aois/261002-riodaspedras-mask.gpkg
.\run.cmd all -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001 -mask
```

O arquivo e sempre `aois/<nome-do-aoi>-mask.gpkg`. Se mudar `-aoi foo`,
procura `aois/foo-mask.gpkg` — nao reutiliza a mask de outro AOI.

Dataset separado: `datasets/<aoi>__lbl-v1__mask/`.
Path explicito: `-mask-gpkg caminho.gpkg`.

## Antes do treino: LiDAR do AOI

O MANet late-fusion precisa de `tiles/lidar/rasters/<tile>.tif` `[CHM, INTENSITY]`.

```powershell
cd <repo>
.\run_lidar.cmd -aoi 261002-riodaspedras                 # Engine python (default, PDAL)
.\run_lidar.cmd -aoi 261002-riodaspedras -Engine r       # lidR (TIN + lspikefree)
```

Debug / engines / buracos TIN: ver
[`scripts/lidar-products/README.md`](../lidar-products/README.md).

## Suite Sequencial Controlada IGARSS (`run_arch_batch.cmd`)

Executa em sequência, **sem sobrescrever execuções anteriores** (cada rodada ganha um `BatchId` datado próprio em `experiments/<BatchId>/`):

1. **Preparação única do dataset (`labels.version: 2`)**: divisão 80/20 espacialmente independente por blocos (`spatial_block_m: 512.0`), salvando IDs auditáveis em `polygon_splits.{json,csv}` e máscara simétrica L1 (`±5 m` = 10 m totais) em `ITCs_reg_mask_{train,test}.tif`.
2. **Estudo controlado de patches (`01_patch_study`)**: MA-Net com patches `128, 192, 256, 512` usando exatamente o mesmo batch efetivo (`effective_batch_size: 4`), `seed: 42`, `label_smoothing: 0.1`, `cudnn_benchmark: false` e pesos homocedásticos (`log_var_reg`, `log_var_seg`) otimizados no SGD.
3. **Benchmark controlado de arquiteturas (`02_arch_benchmark`)**: `manet, unet, unetplusplus, linknet, BPATUNet, resunet` em `256 px` sob as mesmas configurações e salvando metadados transparentes de encoder/inicialização em `config.json` e `config.yaml`.
4. **Avaliação Holdout Real (20% teste, 0% treino)**: avalia separadamente `Segmentation Head` (`pred_class.tif`) e `Regression Head` pós-processada/vetorizada (`pred_reg_post_mask.tif` / `pred_reg_post_polygons.gpkg`), gerando `batch_results_holdout.{csv,md}` e atualizando `reports/summary.{csv,md}`.

```powershell
cd <repo>

# 1. Smoke test rapido (1 epoca, 16 amostras treino / 8 val, overlap unico) p/ validar tudo antes do batch completo:
.\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -SmokeTest

# 2. Dry-run (gera YAMLs e valida todos os comandos sem treinar):
.\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -DryRun

# 3. Suite completa IGARSS (patches + 6 arquiteturas + avaliacao holdout):
.\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -profile lab

# 4. Rodar apenas uma etapa especifica (patches | architectures | eval_only):
.\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -Stage patches
.\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -Stage architectures
```

Saída isolada por batch:
- `experiments/<BatchId>/01_patch_study/manet/latefusion-multitask-p{128,192,256,512}/run-001/`
- `experiments/<BatchId>/02_arch_benchmark/<rede>/latefusion-multitask-p256/run-001/`
- `experiments/<BatchId>/batch_results_holdout.md` e `batch_results_holdout.csv`
- `experiments/_batch_logs/<BatchId>_<aoi>.log`

## Como rodar (raiz do repo)

No lab use **`.cmd`** (evita abrir `.ps1` no editor e a ExecutionPolicy):

```powershell
cd <repo>

# proc 1 - rotulos
.\run.cmd labels  -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# proc 2 - treino
.\run.cmd train   -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# proc 3 - predicao (mesma ou outra AOI; reusa pesos, NAO cria run novo)
.\run.cmd predict -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# proc 4 - pos-processo
.\run.cmd post    -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# tudo de uma vez
.\run.cmd all     -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001

# relatorio agregado
.\run.cmd report
```

Equivalente se precisar forçar Bypass:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run.ps1 all -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001
```

## Onde cai o resultado

```text
PHD_RUN_ROOT/
  datasets/<aoi>__lbl-v1/masks/
  experiments/manet/latefusion-multitask/
    experiment.yaml          # rascunho (editavel) do proximo run
    run-001/
      experiment.yaml        # snapshot imutavel da config usada neste run
      run.yaml               # registry (+ config + metrics leucaena pos-predict)
      models/
      predictions/<aoi>/     # pred_class.tif, pred_dist.tif, pred_dist_bin_*.tif
  reports/summary.md  summary.csv   # ranking F1/IoU/P/R/%cena cls foco
```

Apos `predict`, o `run.py` grava em `predictions[].metrics` (e `metrics_train` se AOI=treino):
`labeled_f1`, `labeled_iou`, `labeled_precision`, `labeled_recall`, `scene_pct_class`.

Para backfill de runs antigos:

```powershell
python scripts/phd-run/run.py eval
python scripts/phd-run/run.py report
```

## Docker

- Engine running basta; o runner sobe o container com `docker compose run --rm`.
- Imagem: `leucaena-segmentation:cuda`

```powershell
docker images leucaena-segmentation:cuda
# se faltar:
docker build -t leucaena-segmentation:cuda .
```

Compose: `scripts/phd-run/docker-compose.yml`  
Mounts: `/data/tiles`, `/data/aois`, `/data/annotations`, `/data/datasets`, `/data/experiments`, `/data/reports`.

## Experimentos semeados

| `-experiment` | rede | tarefa |
|---|---|---|
| `manet/latefusion-multitask` | manet | multitask |
| `resunet/latefusion` | resunet | classification |

Templates YAML: `scripts/phd-run/templates/`.

## Debug (labels / train)

### `Writing through VRTSourcedRasterBand is not supported`

Causa: o `01_build_labels.py` lia o mosaico AOI (`.vrt`) e copiava `driver=VRT`
para a saída. GDAL não grava em VRT.

Fix (já no repo): saídas de label/distância forçadas para **GeoTIFF**.
Atualize e rode de novo:

```powershell
git pull
.\run.cmd labels -aoi 261002-riodaspedras -experiment manet/latefusion-multitask -run run-001
```

### Warning `More than one layer found in 'annotations.gpkg'`

Inofensivo se a layer default for `annotations`. O resolve usa essa layer.

### Docker / imagem

```powershell
docker images leucaena-segmentation:cuda
# engine running basta; o runner sobe o container sozinho
```
