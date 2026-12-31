# =============================================================================
# Suite Sequencial Controlada IGARSS (run_arch_batch.ps1)
# -----------------------------------------------------------------------------
# Executa em sequencia (sem sobrescrever execucoes anteriores):
#   0) Preparacao unica do dataset com split espacial 80/20 (labels v2 + mascara L1 +-5 m)
#   1) Estudo controlado de tamanho de patches (128, 192, 256, 512 px) com MA-Net,
#      mesmo batch efetivo (effective_batch_size=4), seed=42, label_smoothing=0.1,
#      otimizador/scheduler/perfil padronizados
#   2) Benchmark controlado das 6 arquiteturas (manet, unet, unetplusplus, linknet,
#      BPATUNet, resunet) em 256 px sob condicoes identicas
#   3) Predicao + pos-processamento/vetorizacao + avaliacao HOLDOUT REAL (20% teste)
#      separada para Segmentation Head e Regression Head + relatorio consolidado
#
# Resultados isolados por BatchId datado:
#   PHD_RUN_ROOT/experiments/<BatchId>/
#     01_patch_study/manet/latefusion-multitask-p{128,192,256,512}/run-001/
#     02_arch_benchmark/{manet,unet,unetplusplus,linknet,BPATUNet,resunet}/latefusion-multitask-p256/run-001/
#     batch_manifest.json
#     batch_results_holdout.csv
#     batch_results_holdout.md
#   PHD_RUN_ROOT/experiments/_batch_logs/<BatchId>_<aoi>.log
#
# Uso (raiz do repo):
#   # 1. Smoke test rapido (1 epoca, poucos steps) p/ validar antes do batch completo:
#   .\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -SmokeTest
#
#   # 2. Dry-run (gera YAMLs e imprime todos os comandos sem treinar):
#   .\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -DryRun
#
#   # 3. Suite completa IGARSS (patches + 6 arquiteturas + avaliacao holdout):
#   .\run_arch_batch.cmd -aoi 261002-riodaspedras -mask -SkipLidar -profile lab
# =============================================================================
param(
    [Parameter(Mandatory = $true)]
    [string]$aoi,
    [string]$Root = "",
    [switch]$mask,
    [string]$maskGpkg = "",
    [ValidateSet("all", "patches", "architectures", "eval_only")]
    [string]$Stage = "all",
    [string]$BatchId = "",
    [string]$run = "run-001",
    [string]$profile = "lab",
    [string]$RefYaml = "",
    [string]$PatchStudyArch = "manet",
    [string]$PatchSizes = "128,192,256,512",
    [int]$RefPatchSize = 256,
    [string]$Architectures = "manet,unet,unetplusplus,linknet,BPATUNet,resunet",
    [int]$Epochs = 0,
    [int]$EpochsPatch = 30,
    [int]$EpochsArch = 20,
    [int]$PhysicalBatchSize = 4,
    [int]$EffectiveBatchSize = 4,
    [double]$LabelSmoothing = 0.1,
    [int]$Seed = 42,
    [ValidateSet("docker", "host")][string]$runtime = "docker",
    [ValidateSet("python", "r", "geotrees")][string]$lidarEngine = "python",
    [switch]$SkipLidar,
    [switch]$ForceLidar,
    [switch]$ForceResolve,
    [switch]$SkipLabels,
    [switch]$DryRun,
    [switch]$SmokeTest,
    [switch]$AllowResume,
    [switch]$SkipPredict,
    [switch]$SkipPost
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $repoRoot

function Set-OrInsertYamlScalar([string]$text, [string]$key, [string]$valStr) {
    $pat = '(?m)^(\s*)' + [regex]::Escape($key) + '\s*:.*$'
    if ([regex]::IsMatch($text, $pat)) {
        return [regex]::Replace($text, $pat, "`${1}${key}: ${valStr}", 1)
    }
    return "${key}: ${valStr}`r`n" + $text
}

function Set-ExtraArgValue([string]$text, [string]$flag, [string]$newVal) {
    $pat = '(?ms)(^\s*-\s*' + [regex]::Escape($flag) + '\s*\r?\n\s*-\s*)([^\r\n]+)'
    if ([regex]::IsMatch($text, $pat)) {
        return [regex]::Replace($text, $pat, "`${1}${newVal}", 1)
    }
    return $text
}

function Get-YamlScalar([string]$text, [string]$key, [string]$default = "") {
    $pat = '(?m)^\s*' + [regex]::Escape($key) + '\s*:\s*(.+?)\s*$'
    $m = [regex]::Match($text, $pat)
    if (-not $m.Success) { return $default }
    $v = $m.Groups[1].Value.Trim()
    if ($v -match '^["''](.*)["'']$') { $v = $Matches[1] }
    if ($v -match '^\#') { return $default }
    $hash = $v.IndexOf('#')
    if ($hash -ge 0) { $v = $v.Substring(0, $hash).Trim() }
    return $v
}

function Get-ExperimentSlug([string]$yamlText, [int]$patchPx) {
    $lfRaw = (Get-YamlScalar $yamlText "latefusion" "true").ToLowerInvariant()
    $fusionMode = if ($lfRaw -in @("true", "1", "yes", "on")) { "latefusion" } else { "single" }
    $task = (Get-YamlScalar $yamlText "task" "multitask").ToLowerInvariant()
    if ($task -notmatch '^[a-z0-9_-]+$') { $task = "multitask" }
    return ("{0}-{1}-p{2}" -f $fusionMode, $task, $patchPx)
}

# ---- .env -> PHD_RUN_ROOT (ou override via -Root) ----------------------------
if (-not [string]::IsNullOrWhiteSpace($Root)) {
    $root = ($Root -replace '/', '\').TrimEnd('\')
} else {
    $envFile = Join-Path $repoRoot ".env"
    if (-not (Test-Path $envFile)) { throw "Falta .env na raiz do repo (ou passe -Root)." }
    $vars = @{}
    Get-Content $envFile | ForEach-Object {
        $line = $_.Trim()
        if ($line -eq "" -or $line.StartsWith("#")) { return }
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
            $vars[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'")
        }
    }
    if (-not $vars.ContainsKey("PHD_RUN_ROOT") -or [string]::IsNullOrWhiteSpace($vars["PHD_RUN_ROOT"])) {
        throw "PHD_RUN_ROOT ausente no .env"
    }
    $root = ($vars["PHD_RUN_ROOT"] -replace '/', '\').TrimEnd('\')
}
$expRoot = Join-Path $root "experiments"
New-Item -ItemType Directory -Force -Path $expRoot | Out-Null

# ---- Template YAML base ------------------------------------------------------
$templateYaml = Join-Path $PSScriptRoot "templates\experiment-batch.yaml"
if ([string]::IsNullOrWhiteSpace($RefYaml)) {
    # Usa o template atualizado do repo como fonte primaria controlada
    $refYaml = $templateYaml
} else {
    $refYaml = $RefYaml
    if (-not [System.IO.Path]::IsPathRooted($refYaml)) {
        $candExp = Join-Path $expRoot $refYaml
        $candRepo = Join-Path $repoRoot $refYaml
        if (Test-Path $candExp) { $refYaml = $candExp }
        elseif (Test-Path $candRepo) { $refYaml = $candRepo }
    }
}
if (-not (Test-Path $refYaml)) {
    throw "Arquivo YAML de referencia nao encontrado: $refYaml"
}

if ($EffectiveBatchSize % $PhysicalBatchSize -ne 0) {
    throw "-EffectiveBatchSize ($EffectiveBatchSize) deve ser multiplo de -PhysicalBatchSize ($PhysicalBatchSize)."
}
$gradAccum = [int]($EffectiveBatchSize / $PhysicalBatchSize)

if ($Epochs -gt 0) {
    $EpochsPatch = $Epochs
    $EpochsArch = $Epochs
}

# ---- Modo SmokeTest (1 epoca, poucos steps, validacao end-to-end) ------------
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
if ($SmokeTest) {
    if (-not $PSBoundParameters.ContainsKey("PatchSizes")) {
        $PatchSizes = "128,256"
    }
    if (-not $PSBoundParameters.ContainsKey("Architectures")) {
        $Architectures = "manet,resunet"
    }
    $EpochsPatch = 1
    $EpochsArch = 1
}

if ([string]::IsNullOrWhiteSpace($BatchId)) {
    $prefix = if ($SmokeTest) { "smoke" } else { "igarss" }
    $BatchId = "${prefix}_${stamp}"
}

$batchDir = Join-Path $expRoot $BatchId
New-Item -ItemType Directory -Force -Path $batchDir | Out-Null

$logDir = Join-Path $expRoot "_batch_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$batchLog = Join-Path $logDir "${BatchId}_${aoi}.log"

function Write-BatchLog([string]$msg) {
    $ts = Get-Date -Format "yyyy-MM-ddTHH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $batchLog -Value $line -Encoding UTF8
}

$patchList = @($PatchSizes.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ } | ForEach-Object { [int]$_ })
$archList = @($Architectures.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ })

$baseYamlText = Get-Content -Raw -Encoding UTF8 $refYaml

function Build-ControlledYaml([string]$arch, [int]$patchPx, [int]$epCount) {
    $y = $baseYamlText
    $y = Set-OrInsertYamlScalar $y "network" $arch
    $y = Set-OrInsertYamlScalar $y "patch_size" "$patchPx"
    $y = Set-OrInsertYamlScalar $y "epochs" "$epCount"
    $y = Set-OrInsertYamlScalar $y "batch_size" "$PhysicalBatchSize"
    $y = Set-OrInsertYamlScalar $y "grad_accum_steps" "$gradAccum"
    $y = Set-OrInsertYamlScalar $y "effective_batch_size" "$EffectiveBatchSize"
    $y = Set-OrInsertYamlScalar $y "label_smoothing" ($LabelSmoothing.ToString([System.Globalization.CultureInfo]::InvariantCulture))
    $y = Set-OrInsertYamlScalar $y "seed" "$Seed"
    $y = Set-OrInsertYamlScalar $y "cudnn_benchmark" "false"
    $y = Set-OrInsertYamlScalar $y "reg_mask_source" "symmetric_band"
    if ($SmokeTest) {
        $y = Set-OrInsertYamlScalar $y "warmup_epochs" "1"
        $y = Set-ExtraArgValue $y "--samples" "16"
        $y = Set-ExtraArgValue $y "--val_samples" "8"
        $y = [regex]::Replace($y, '(?m)^(\s*overlaps:\s*)\[.*?\]', '${1}[0.0]', 1)
    }
    return $y
}

# ---- Monta a fila sequencial de experimentos ---------------------------------
$jobs = @()

if ($Stage -in @("all", "patches")) {
    foreach ($px in $patchList) {
        $slug = Get-ExperimentSlug $baseYamlText $px
        $expRel = "$BatchId/01_patch_study/$PatchStudyArch/$slug"
        $jobs += [PSCustomObject]@{
            StageGroup = "01_patch_study"
            Network    = $PatchStudyArch
            PatchSize  = $px
            Epochs     = $EpochsPatch
            ExpRel     = $expRel
            YamlText   = (Build-ControlledYaml $PatchStudyArch $px $EpochsPatch)
        }
    }
}

if ($Stage -in @("all", "architectures")) {
    foreach ($arch in $archList) {
        $slug = Get-ExperimentSlug $baseYamlText $RefPatchSize
        $expRel = "$BatchId/02_arch_benchmark/$arch/$slug"
        $jobs += [PSCustomObject]@{
            StageGroup = "02_arch_benchmark"
            Network    = $arch
            PatchSize  = $RefPatchSize
            Epochs     = $EpochsArch
            ExpRel     = $expRel
            YamlText   = (Build-ControlledYaml $arch $RefPatchSize $EpochsArch)
        }
    }
}

Write-BatchLog "============================================================"
Write-BatchLog " IGARSS CONTROLLED BATCH  BatchId=$BatchId  Stage=$Stage"
Write-BatchLog " AOI=$aoi  mask=$mask  profile=$profile  runtime=$runtime"
Write-BatchLog " PHD_RUN_ROOT=$root"
Write-BatchLog " RefYaml=$refYaml"
Write-BatchLog " Batch: physical=$PhysicalBatchSize x accum=$gradAccum => effective=$EffectiveBatchSize"
Write-BatchLog " Seed=$Seed  LabelSmoothing=$LabelSmoothing  SmokeTest=$SmokeTest  DryRun=$DryRun"
Write-BatchLog " Jobs agendados: $($jobs.Count)"
Write-BatchLog "============================================================"

# ---- Verifica protecao contra sobrescrita e grava experiment.yaml ------------
foreach ($job in $jobs) {
    $expDir = Join-Path $expRoot ($job.ExpRel -replace '/', '\')
    $runTargetDir = Join-Path $expDir $run
    if ((Test-Path (Join-Path $runTargetDir "run.yaml")) -and (-not $AllowResume) -and (-not $DryRun)) {
        throw "Execucao anterior detectada em $runTargetDir. Use novo -BatchId (padrao automatico) ou passe -AllowResume."
    }
    New-Item -ItemType Directory -Force -Path $expDir | Out-Null
    $destYaml = Join-Path $expDir "experiment.yaml"
    [System.IO.File]::WriteAllText($destYaml, $job.YamlText, [System.Text.UTF8Encoding]::new($false))
    Write-BatchLog "[yaml] preparado: $($job.ExpRel)/experiment.yaml (arch=$($job.Network), patch=$($job.PatchSize), ep=$($job.Epochs))"
}

# Salva manifesto do batch para auditoria
$manifestObj = [ordered]@{
    batch_id             = $BatchId
    started_at           = (Get-Date -Format o)
    aoi                  = $aoi
    masked               = [bool]$mask
    stage                = $Stage
    smoke_test           = [bool]$SmokeTest
    dry_run              = [bool]$DryRun
    profile              = $profile
    runtime              = $runtime
    physical_batch_size  = $PhysicalBatchSize
    grad_accum_steps     = $gradAccum
    effective_batch_size = $EffectiveBatchSize
    label_smoothing      = $LabelSmoothing
    seed                 = $Seed
    patch_sizes          = $patchList
    ref_patch_size       = $RefPatchSize
    architectures        = $archList
    epochs_patch_study   = $EpochsPatch
    epochs_arch_bench    = $EpochsArch
    jobs                 = @($jobs | ForEach-Object {
        [ordered]@{
            stage_group = $_.StageGroup
            network     = $_.Network
            patch_size  = $_.PatchSize
            epochs      = $_.Epochs
            experiment  = $_.ExpRel
            run         = $run
        }
    })
}
$manifestPath = Join-Path $batchDir "batch_manifest.json"
($manifestObj | ConvertTo-Json -Depth 6) | Set-Content -Path $manifestPath -Encoding UTF8

$runCmd = Join-Path $repoRoot "run.cmd"
function Invoke-Phd {
    param([Parameter(Mandatory = $true)][string[]]$ArgsList)
    $effectiveArgs = @($ArgsList)
    if ($DryRun -and ($effectiveArgs -notcontains "-dryRun")) {
        $effectiveArgs += "-dryRun"
    }
    Write-BatchLog ">> .\run.cmd $($effectiveArgs -join ' ')"
    $p = Start-Process -FilePath $runCmd -ArgumentList $effectiveArgs `
        -WorkingDirectory $repoRoot -Wait -PassThru -NoNewWindow
    if ($null -eq $p.ExitCode -or $p.ExitCode -ne 0) {
        throw "Falha (rc=$($p.ExitCode)): run.cmd $($effectiveArgs -join ' ')"
    }
}

$common = @("-aoi", $aoi, "-root", $root, "-run", $run, "-profile", $profile, "-runtime", $runtime)
if ($mask) { $common += "-mask" }
if ($maskGpkg) { $common += @("-maskGpkg", $maskGpkg) }

# ---- 0) Preparar dados (lidar / resolve / labels espacial v2) UMA vez --------
if ($Stage -ne "eval_only" -and $jobs.Count -gt 0) {
    $firstExp = $jobs[0].ExpRel
    Write-BatchLog "=== ETAPA 0: PREP (lidar / resolve / labels espacial) via $firstExp ==="

    if (-not $SkipLidar) {
        $la = @("lidar", "-aoi", $aoi, "-root", $root, "-lidarEngine", $lidarEngine)
        if ($ForceLidar) { $la += "-forceLidar" }
        Invoke-Phd -ArgsList $la
    }

    $ra = @("resolve", "-experiment", $firstExp) + $common
    if ($ForceResolve) { $ra += "-forceResolve" }
    Invoke-Phd -ArgsList $ra

    if (-not $SkipLabels) {
        Invoke-Phd -ArgsList (@("labels", "-experiment", $firstExp) + $common)
    }
}

# ---- 1 & 2) Execucao sequencial dos experimentos -----------------------------
$okCount = 0
$failCount = 0
foreach ($job in $jobs) {
    $exp = $job.ExpRel
    $t0Job = Get-Date
    Write-BatchLog "=== EXECUTANDO [$($job.StageGroup)] $exp (run=$run) ==="
    try {
        Invoke-Phd -ArgsList (@("train", "-experiment", $exp) + $common)
        if (-not $SkipPredict) {
            Invoke-Phd -ArgsList (@("predict", "-experiment", $exp) + $common)
        }
        if (-not $SkipPost -and (-not $SkipPredict)) {
            Invoke-Phd -ArgsList (@("post", "-experiment", $exp) + $common)
        }
        $dtMin = [math]::Round(((Get-Date) - $t0Job).TotalMinutes, 2)
        Write-BatchLog "[OK] $exp concluido em ${dtMin} min"
        $okCount += 1
    } catch {
        $dtMin = [math]::Round(((Get-Date) - $t0Job).TotalMinutes, 2)
        Write-BatchLog "[FAIL] $exp apos ${dtMin} min :: $($_.Exception.Message)"
        $failCount += 1
    }
}

# ---- 3) Avaliacao Holdout Consolidada + Relatorios do Batch e Global ---------
Write-BatchLog "=== ETAPA 3: AVALIACAO HOLDOUT E RELATORIOS CONSOLIDADOS ==="
Invoke-Phd -ArgsList @("eval", "-root", $root)

$reportScript = Join-Path $repoRoot "reports\build-registry-report.py"
if (-not $DryRun) {
    & python $reportScript --root $root --exp-subdir $BatchId --out-dir $batchDir --prefix "batch_results_holdout"
    & python $reportScript --root $root
} else {
    Write-BatchLog "[dry-run] python reports/build-registry-report.py --root $root --exp-subdir $BatchId --out-dir $batchDir --prefix batch_results_holdout"
}

Write-BatchLog "============================================================"
Write-BatchLog " BATCH FINALIZADO: BatchId=$BatchId | OK=$okCount | FAIL=$failCount"
Write-BatchLog " Log consolidado : $batchLog"
Write-BatchLog " Manifesto       : $manifestPath"
Write-BatchLog " Relatorio batch : $(Join-Path $batchDir 'batch_results_holdout.md')"
Write-BatchLog " Tabela CSV batch: $(Join-Path $batchDir 'batch_results_holdout.csv')"
Write-BatchLog "============================================================"

if ($failCount -gt 0) {
    exit 1
}
