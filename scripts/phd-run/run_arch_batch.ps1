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
    [ValidateSet("all", "patches", "architectures", "ablation", "paper_ablation", "eval_only")]
    [string]$Stage = "all",
    [switch]$IncludeAblation,
    [switch]$IncludePaperAblation,
    [string]$BatchId = "",
    [string]$run = "run-001",
    [string]$profile = "lab",
    [string]$RefYaml = "",
    [string]$PatchStudyArch = "manet",
    [string]$PatchSizes = "128,192,256,512",
    [int]$RefPatchSize = 256,
    [string]$Architectures = "manet,unet,unetplusplus,linknet,BPATUNet,resunet",
    [string]$AblationArch = "manet",
    [int]$Epochs = 0,
    [int]$EpochsPatch = 30,
    [int]$EpochsArch = 20,
    [int]$EpochsAblation = 20,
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
    [switch]$Resume,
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
    $EpochsAblation = $Epochs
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
    $EpochsAblation = 1
}

if ($Resume) {
    $AllowResume = $true
}

if ([string]::IsNullOrWhiteSpace($BatchId)) {
    if ($Resume) {
        $latestBatch = Get-ChildItem -Path $expRoot -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -ne "_batch_logs" -and (Test-Path (Join-Path $_.FullName "batch_manifest.json")) } |
            Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if ($null -ne $latestBatch) {
            $BatchId = $latestBatch.Name
        } else {
            throw "-Resume pedido sem -BatchId, mas nenhum batch anterior com batch_manifest.json foi encontrado em $expRoot."
        }
    } else {
        $prefix = if ($SmokeTest) { "smoke" } else { "igarss" }
        $BatchId = "${prefix}_${stamp}"
    }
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

function Build-ControlledYaml(
    [string]$arch,
    [int]$patchPx,
    [int]$epCount,
    [string]$rgbBands = "",
    [string]$lidarBands = "",
    [string]$latefusionOverride = ""
) {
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
    if (-not [string]::IsNullOrWhiteSpace($latefusionOverride)) {
        $y = Set-OrInsertYamlScalar $y "latefusion" $latefusionOverride
        if ($latefusionOverride -eq "false") {
            $y = Set-OrInsertYamlScalar $y "lidar_channels" "0"
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($rgbBands)) {
        $rbCount = @($rgbBands.Split(",") | Where-Object { $_.Trim() }).Count
        $y = Set-OrInsertYamlScalar $y "channels" "$rbCount"
        $y = Set-OrInsertYamlScalar $y "rgb_bands" "`"$rgbBands`""
    }
    if (-not [string]::IsNullOrWhiteSpace($lidarBands)) {
        $lbCount = @($lidarBands.Split(",") | Where-Object { $_.Trim() }).Count
        $y = Set-OrInsertYamlScalar $y "lidar_channels" "$lbCount"
        $y = Set-OrInsertYamlScalar $y "lidar_bands" "`"$lidarBands`""
    }
    if ($SmokeTest) {
        $y = Set-OrInsertYamlScalar $y "warmup_epochs" "1"
        $y = Set-ExtraArgValue $y "--samples" "16"
        $y = Set-ExtraArgValue $y "--val_samples" "8"
        $y = [regex]::Replace($y, '(?m)^(\s*overlaps:\s*)\[.*?\]', '${1}[0.0]', 1)
    }
    return $y
}

# ---- Helpers de retomada segura (crash-safe) e selecao do melhor patch -------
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

function Test-RunYamlPhaseFinished([string]$runYamlPath, [string]$phaseName) {
    if (-not (Test-Path $runYamlPath)) { return $false }
    $lines = Get-Content -Path $runYamlPath -Encoding UTF8 -ErrorAction SilentlyContinue
    $inPhase = $false
    foreach ($ln in $lines) {
        if ($ln -match ("^\s{2}" + [regex]::Escape($phaseName) + "\s*:\s*$")) {
            $inPhase = $true
            continue
        }
        if ($inPhase) {
            if ($ln -match "^\s{0,2}[A-Za-z0-9_]+\s*:") {
                $inPhase = $false
            } elseif ($ln -match "^\s{4,}finished\s*:\s*\S+") {
                return $true
            }
        }
    }
    return $false
}

function Test-JobPhaseDone([string]$expRel, [string]$phaseName) {
    if ($DryRun) { return $false }
    $rd = Join-Path (Join-Path $expRoot ($expRel -replace '/', '\')) $run
    $ry = Join-Path $rd "run.yaml"
    if (-not (Test-RunYamlPhaseFinished $ry $phaseName)) { return $false }
    if ($phaseName -eq "train") {
        $wdir = Join-Path $rd "models"
        $hasPth = @(Get-ChildItem -Path $wdir -Recurse -Filter "*.pth" -ErrorAction SilentlyContinue).Count -gt 0
        return $hasPth
    }
    if ($phaseName -eq "predict") {
        $pdir = Join-Path (Join-Path $rd "predictions") $aoi
        return ((Test-Path (Join-Path $pdir "pred_class.tif")) -or (Test-Path (Join-Path $pdir "pred_dist.tif")))
    }
    if ($phaseName -eq "postprocess") {
        $pdir = Join-Path (Join-Path $rd "predictions") $aoi
        return (Test-Path (Join-Path $pdir "pred_reg_post_mask.tif"))
    }
    return $true
}

function Select-BestPatchFromStage1($stage1Jobs, [int]$fallbackPx) {
    $selPath = Join-Path $batchDir "selected_patch_size.json"
    if ($DryRun) {
        Write-BatchLog "[patch-select][dry-run] Usando -RefPatchSize=$fallbackPx px como simulacao do vencedor do Estagio 1."
        return $fallbackPx
    }
    $selScript = Join-Path $PSScriptRoot "select_best_patch.py"
    $argsList = @($selScript, $expRoot, $aoi, $run, "$fallbackPx", $selPath)
    foreach ($j in $stage1Jobs) {
        $argsList += "$($j.PatchSize)=$($j.ExpRel)"
    }
    $rawOut = & python @argsList
    if ($LASTEXITCODE -ne 0) {
        Write-BatchLog "[patch-select][WARN] select_best_patch.py retornou exit $LASTEXITCODE; usando fallback=$fallbackPx px"
        return $fallbackPx
    }
    $winnerStr = (($rawOut | Select-Object -Last 1) -as [string]).Trim()
    $winnerPx = if ($winnerStr -match '^\d+$') { [int]$winnerStr } else { $fallbackPx }
    Write-BatchLog "[patch-select] Patch vencedor do Estagio 1: ${winnerPx} px (salvo em $selPath)"
    return $winnerPx
}

$common = @("-aoi", $aoi, "-root", $root, "-run", $run, "-profile", $profile, "-runtime", $runtime)
if ($mask) { $common += "-mask" }
if ($maskGpkg) { $common += @("-maskGpkg", $maskGpkg) }

$allScheduledJobs = @()
$manifestPath = Join-Path $batchDir "batch_manifest.json"
function Save-BatchManifest([int]$selectedPx) {
    $manifestObj = [ordered]@{
        batch_id             = $BatchId
        updated_at           = (Get-Date -Format o)
        aoi                  = $aoi
        masked               = [bool]$mask
        stage                = $Stage
        smoke_test           = [bool]$SmokeTest
        dry_run              = [bool]$DryRun
        resume_mode          = [bool]$AllowResume
        profile              = $profile
        runtime              = $runtime
        physical_batch_size  = $PhysicalBatchSize
        grad_accum_steps     = $gradAccum
        effective_batch_size = $EffectiveBatchSize
        label_smoothing      = $LabelSmoothing
        seed                 = $Seed
        patch_sizes          = $patchList
        selected_patch_size  = $selectedPx
        architectures        = $archList
        epochs_patch_study   = $EpochsPatch
        epochs_arch_bench    = $EpochsArch
        epochs_ablation      = $EpochsAblation
        jobs                 = @($allScheduledJobs | ForEach-Object {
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
    ($manifestObj | ConvertTo-Json -Depth 6) | Set-Content -Path $manifestPath -Encoding UTF8
}

$batchT0 = Get-Date
$script:TimedRunsCount = 0
$script:TimedRunsTotalMin = 0.0

function Prepare-And-Run-Jobs($jobList) {
    $okLocal = 0
    $failLocal = 0
    $skipLocal = 0
    $idxJob = 0
    $totalInList = @($jobList).Count
    foreach ($job in $jobList) {
        $idxJob += 1
        $exp = $job.ExpRel
        $expDir = Join-Path $expRoot ($exp -replace '/', '\')
        $runTargetDir = Join-Path $expDir $run
        $runYamlFile = Join-Path $runTargetDir "run.yaml"
        if ((Test-RunYamlPhaseFinished $runYamlFile "train") -and (-not $AllowResume) -and (-not $DryRun)) {
            throw "Execucao anterior detectada em $runTargetDir. Use novo -BatchId (padrao automatico) ou passe -Resume."
        }
        New-Item -ItemType Directory -Force -Path $expDir | Out-Null
        $destYaml = Join-Path $expDir "experiment.yaml"
        if (-not ($AllowResume -and (Test-Path $destYaml))) {
            [System.IO.File]::WriteAllText($destYaml, $job.YamlText, [System.Text.UTF8Encoding]::new($false))
            Write-BatchLog "[yaml] preparado: $exp/experiment.yaml (arch=$($job.Network), patch=$($job.PatchSize), ep=$($job.Epochs))"
        }

        $taskKind = (Get-YamlScalar $job.YamlText "task" "multitask").ToLowerInvariant()
        $needTrain = -not (Test-JobPhaseDone $exp "train")
        $needPred  = (-not $SkipPredict) -and (-not (Test-JobPhaseDone $exp "predict"))
        $needPost  = (-not $SkipPost) -and (-not $SkipPredict) -and ($taskKind -ne "classification") -and (-not (Test-JobPhaseDone $exp "postprocess"))

        if ((-not $needTrain) -and (-not $needPred) -and (-not $needPost)) {
            Write-BatchLog "[SKIP] [$($job.StageGroup)] $exp (run=$run) ja totalmente concluido."
            $skipLocal += 1
            $okLocal += 1
            continue
        }

        $t0Job = Get-Date
        Write-BatchLog "=== EXECUTANDO ($idxJob/$totalInList) [$($job.StageGroup)] $exp (run=$run | train=$needTrain pred=$needPred post=$needPost) ==="
        $tTrainMin = 0.0; $tPredMin = 0.0; $tPostMin = 0.0
        try {
            if ($needTrain) {
                $tP0 = Get-Date
                Invoke-Phd -ArgsList (@("train", "-experiment", $exp) + $common)
                $tTrainMin = [math]::Round(((Get-Date) - $tP0).TotalMinutes, 2)
                Write-BatchLog "  [TIME] train concluido em ${tTrainMin} min ($exp)"
            } else {
                Write-BatchLog "  [SKIP] train ja concluido para $exp"
            }
            if ($needPred) {
                $tP0 = Get-Date
                Invoke-Phd -ArgsList (@("predict", "-experiment", $exp) + $common)
                $tPredMin = [math]::Round(((Get-Date) - $tP0).TotalMinutes, 2)
                Write-BatchLog "  [TIME] predict concluido em ${tPredMin} min ($exp)"
            } elseif (-not $SkipPredict) {
                Write-BatchLog "  [SKIP] predict ja concluido para $exp"
            }
            if ($needPost) {
                $tP0 = Get-Date
                Invoke-Phd -ArgsList (@("post", "-experiment", $exp) + $common)
                $tPostMin = [math]::Round(((Get-Date) - $tP0).TotalMinutes, 2)
                Write-BatchLog "  [TIME] post concluido em ${tPostMin} min ($exp)"
            } elseif (-not $SkipPost -and -not $SkipPredict -and $taskKind -ne "classification") {
                Write-BatchLog "  [SKIP] post ja concluido para $exp"
            }
            $dtMin = [math]::Round(((Get-Date) - $t0Job).TotalMinutes, 2)
            $script:TimedRunsCount += 1
            $script:TimedRunsTotalMin += $dtMin
            $avgMin = [math]::Round($script:TimedRunsTotalMin / [math]::Max(1, $script:TimedRunsCount), 1)
            $elapH = [math]::Round(((Get-Date) - $batchT0).TotalHours, 2)
            $remInList = [math]::Max(0, $totalInList - $idxJob)
            $etaStageH = [math]::Round(($remInList * $avgMin) / 60.0, 2)
            $etaClock = (Get-Date).AddMinutes($remInList * $avgMin).ToString("dd/MM HH:mm")
            Write-BatchLog "[OK] $exp | train=${tTrainMin}m pred=${tPredMin}m post=${tPostMin}m | total=${dtMin}m"
            Write-BatchLog "[PROGRESS] bloco $idxJob/$totalInList | decorrido=${elapH}h | media/run=${avgMin}m | restante_bloco=~${etaStageH}h (prev. $etaClock)"
            $okLocal += 1
        } catch {
            $dtMin = [math]::Round(((Get-Date) - $t0Job).TotalMinutes, 2)
            Write-BatchLog "[FAIL] $exp apos ${dtMin} min :: $($_.Exception.Message)"
            $failLocal += 1
        }
    }
    return @{ Ok = $okLocal; Fail = $failLocal; Skipped = $skipLocal }
}

# ---- Monta Estagio 1 (Patches) -----------------------------------------------
$stage1Jobs = @()
if ($Stage -in @("all", "patches")) {
    foreach ($px in $patchList) {
        $slug = Get-ExperimentSlug $baseYamlText $px
        $expRel = "$BatchId/01_patch_study/$PatchStudyArch/$slug"
        $stage1Jobs += [PSCustomObject]@{
            StageGroup = "01_patch_study"
            Network    = $PatchStudyArch
            PatchSize  = $px
            Epochs     = $EpochsPatch
            ExpRel     = $expRel
            YamlText   = (Build-ControlledYaml $PatchStudyArch $px $EpochsPatch)
        }
    }
}

Write-BatchLog "============================================================"
Write-BatchLog " IGARSS CONTROLLED BATCH  BatchId=$BatchId  Stage=$Stage  Resume=$AllowResume"
Write-BatchLog " AOI=$aoi  mask=$mask  profile=$profile  runtime=$runtime"
Write-BatchLog " PHD_RUN_ROOT=$root"
Write-BatchLog " RefYaml=$refYaml"
Write-BatchLog " Batch: physical=$PhysicalBatchSize x accum=$gradAccum => effective=$EffectiveBatchSize"
Write-BatchLog " Seed=$Seed  LabelSmoothing=$LabelSmoothing  SmokeTest=$SmokeTest  DryRun=$DryRun"
Write-BatchLog "============================================================"

# ---- 0) Preparar dados (lidar / resolve / labels espacial v2) UMA vez --------
$prepMarker = Join-Path $batchDir "prep_done.json"
$needPrep = ($Stage -ne "eval_only") -and (-not ($AllowResume -and (Test-Path $prepMarker) -and (-not $ForceLidar) -and (-not $ForceResolve)))
if ($needPrep) {
    $prepExpRel = "$BatchId/_prep"
    $prepExpDir = Join-Path $expRoot ($prepExpRel -replace '/', '\')
    New-Item -ItemType Directory -Force -Path $prepExpDir | Out-Null
    $prepYamlPath = Join-Path $prepExpDir "experiment.yaml"
    if (-not (Test-Path $prepYamlPath)) {
        $py0 = if ($stage1Jobs.Count -gt 0) { $stage1Jobs[0].YamlText } else { Build-ControlledYaml $PatchStudyArch $RefPatchSize $EpochsArch }
        [System.IO.File]::WriteAllText($prepYamlPath, $py0, [System.Text.UTF8Encoding]::new($false))
    }
    Write-BatchLog "=== ETAPA 0: PREP (lidar / resolve / labels espacial) via $prepExpRel ==="
    if (-not $SkipLidar) {
        $la = @("lidar", "-aoi", $aoi, "-root", $root, "-lidarEngine", $lidarEngine)
        if ($ForceLidar) { $la += "-forceLidar" }
        Invoke-Phd -ArgsList $la
    }
    $ra = @("resolve", "-experiment", $prepExpRel) + $common
    if ($ForceResolve) { $ra += "-forceResolve" }
    Invoke-Phd -ArgsList $ra
    if (-not $SkipLabels) {
        Invoke-Phd -ArgsList (@("labels", "-experiment", $prepExpRel) + $common)
    }
    if (-not $DryRun) {
        (@{ completed_at = (Get-Date -Format o); aoi = $aoi } | ConvertTo-Json) | Set-Content -Path $prepMarker -Encoding UTF8
    }
} elseif ($Stage -ne "eval_only") {
    Write-BatchLog "[SKIP] ETAPA 0 (PREP) ja concluida anteriormente ($prepMarker)."
}

$okCount = 0
$failCount = 0

# ---- Executa Estagio 1 (Patches) e seleciona automaticamente o patch vencedor --
$selectedPatchPx = $RefPatchSize
$selPatchFile = Join-Path $batchDir "selected_patch_size.json"
if ($stage1Jobs.Count -gt 0) {
    $allScheduledJobs += $stage1Jobs
    Save-BatchManifest $selectedPatchPx
    $r1 = Prepare-And-Run-Jobs $stage1Jobs
    $okCount += $r1.Ok
    $failCount += $r1.Fail
    $selectedPatchPx = Select-BestPatchFromStage1 $stage1Jobs $RefPatchSize
} elseif (Test-Path $selPatchFile) {
    try {
        $spObj = Get-Content -Raw -Encoding UTF8 $selPatchFile | ConvertFrom-Json
        if ($spObj.selected_patch_size) {
            $selectedPatchPx = [int]$spObj.selected_patch_size
            Write-BatchLog "[patch-select] Carregado patch vencedor salvo em ${selPatchFile}: ${selectedPatchPx} px"
        }
    } catch {
        Write-BatchLog "[patch-select][WARN] Nao leu $selPatchFile; usando -RefPatchSize=$RefPatchSize px"
    }
}

# ---- Monta Estagios 2, 3 e 4 usando o patch vencedor ($selectedPatchPx) ------
$downstreamJobs = @()
$hasStage1Baseline = ($stage1Jobs.Count -gt 0) -or (Test-Path $selPatchFile)
$reuseArchBaseline = $hasStage1Baseline -and ($EpochsArch -eq $EpochsPatch)
$reuseAblBaseline  = $hasStage1Baseline -and ($EpochsAblation -eq $EpochsPatch) -and ($AblationArch -eq $PatchStudyArch)
$bothAblations     = ($Stage -eq "all" -and $IncludeAblation -and $IncludePaperAblation)

if ($Stage -in @("all", "architectures")) {
    foreach ($arch in $archList) {
        if ($reuseArchBaseline -and ($arch -eq $PatchStudyArch)) {
            Write-BatchLog "[dedup] Estagio 2: pulando '$arch' p${selectedPatchPx} (identico ao baseline ja treinado no Estagio 1 com ${EpochsPatch} epocas)."
            continue
        }
        $slug = Get-ExperimentSlug $baseYamlText $selectedPatchPx
        $expRel = "$BatchId/02_arch_benchmark/$arch/$slug"
        $downstreamJobs += [PSCustomObject]@{
            StageGroup = "02_arch_benchmark"
            Network    = $arch
            PatchSize  = $selectedPatchPx
            Epochs     = $EpochsArch
            ExpRel     = $expRel
            YamlText   = (Build-ControlledYaml $arch $selectedPatchPx $EpochsArch)
        }
    }
}

if ($Stage -eq "ablation" -or ($Stage -eq "all" -and $IncludeAblation)) {
    $ablationCases = @(
        @{ Name = "ab01-full-opt4-lidar3";       Rgb = "1,2,3,4"; Lidar = "1,2,3"; Lf = "true"  },
        @{ Name = "ab02-lidar-chm-only";         Rgb = "1,2,3,4"; Lidar = "1";     Lf = "true"  },
        @{ Name = "ab03-lidar-chm-rpp";          Rgb = "1,2,3,4"; Lidar = "1,2";   Lf = "true"  },
        @{ Name = "ab04-lidar-chm-groundratio";  Rgb = "1,2,3,4"; Lidar = "1,3";   Lf = "true"  },
        @{ Name = "ab05-opt4-nolidar";           Rgb = "1,2,3,4"; Lidar = "";      Lf = "false" },
        @{ Name = "ab06-opt3-drop-nir";          Rgb = "1,2,3";   Lidar = "1,2,3"; Lf = "true"  },
        @{ Name = "ab07-opt3-drop-blue";         Rgb = "2,3,4";   Lidar = "1,2,3"; Lf = "true"  },
        @{ Name = "ab08-opt3-drop-green";        Rgb = "1,3,4";   Lidar = "1,2,3"; Lf = "true"  },
        @{ Name = "ab09-opt3-drop-red";          Rgb = "1,2,4";   Lidar = "1,2,3"; Lf = "true"  }
    )
    if ($SmokeTest) {
        $ablationCases = $ablationCases[0, 1, 5]
    }
    foreach ($ac in $ablationCases) {
        if ($reuseAblBaseline -and ($ac.Name -eq "ab01-full-opt4-lidar3")) {
            Write-BatchLog "[dedup] Estagio 3: pulando 'ab01-full-opt4-lidar3' (identico ao baseline do Estagio 1 com ${EpochsPatch} epocas)."
            continue
        }
        $expRel = "$BatchId/03_band_ablation/$AblationArch/$($ac.Name)-p$selectedPatchPx"
        $downstreamJobs += [PSCustomObject]@{
            StageGroup = "03_band_ablation"
            Network    = $AblationArch
            PatchSize  = $selectedPatchPx
            Epochs     = $EpochsAblation
            ExpRel     = $expRel
            YamlText   = (Build-ControlledYaml $AblationArch $selectedPatchPx $EpochsAblation $ac.Rgb $ac.Lidar $ac.Lf)
        }
    }
}

if ($Stage -eq "paper_ablation" -or ($Stage -eq "all" -and $IncludePaperAblation)) {
    $paperCases = @(
        @{ Name = "pa01-baseline-late-concat";   Task = "multitask";      Fusion = "concat"; Lf = "true";  ConcatReg = "true";  Oversample = "True";  LearnW = "True";  Pre = "true"  },
        @{ Name = "pa02-fusion-gated";           Task = "multitask";      Fusion = "gated";  Lf = "true";  ConcatReg = "true";  Oversample = "True";  LearnW = "True";  Pre = "true"  },
        @{ Name = "pa03-fusion-xattn";           Task = "multitask";      Fusion = "xattn";  Lf = "true";  ConcatReg = "true";  Oversample = "True";  LearnW = "True";  Pre = "true"  },
        @{ Name = "pa04-optical-only-M1";        Task = "multitask";      Fusion = "concat"; Lf = "false"; ConcatReg = "true";  Oversample = "True";  LearnW = "True";  Pre = "true"  },
        @{ Name = "pa05-seg-only-T2";            Task = "classification"; Fusion = "concat"; Lf = "true";  ConcatReg = "false"; Oversample = "True";  LearnW = "False"; Pre = "true"  },
        @{ Name = "pa06-aux-reg-noconcat-T3";    Task = "multitask";      Fusion = "concat"; Lf = "true";  ConcatReg = "false"; Oversample = "True";  LearnW = "True";  Pre = "true"  },
        @{ Name = "pa07-no-oversample-O2";       Task = "multitask";      Fusion = "concat"; Lf = "true";  ConcatReg = "true";  Oversample = "False"; LearnW = "True";  Pre = "true"  },
        @{ Name = "pa08-fixed-weights-U2";       Task = "multitask";      Fusion = "concat"; Lf = "true";  ConcatReg = "true";  Oversample = "True";  LearnW = "False"; Pre = "true"  },
        @{ Name = "pa09-no-pretrain-B2";         Task = "multitask";      Fusion = "concat"; Lf = "true";  ConcatReg = "true";  Oversample = "True";  LearnW = "True";  Pre = "false" }
    )
    if ($SmokeTest) {
        $paperCases = $paperCases[0, 1, 5]
    }
    foreach ($pc in $paperCases) {
        if ($reuseAblBaseline -and ($pc.Name -eq "pa01-baseline-late-concat")) {
            Write-BatchLog "[dedup] Estagio 4: pulando 'pa01-baseline-late-concat' (identico ao baseline do Estagio 1 com ${EpochsPatch} epocas)."
            continue
        }
        if ($bothAblations -and ($pc.Name -eq "pa04-optical-only-M1")) {
            Write-BatchLog "[dedup] Estagio 4: pulando 'pa04-optical-only-M1' (identico ao 'ab05-opt4-nolidar' do Estagio 3)."
            continue
        }
        $yt = Build-ControlledYaml $AblationArch $selectedPatchPx $EpochsAblation "" "" $pc.Lf
        $yt = Set-OrInsertYamlScalar $yt "task" $pc.Task
        $yt = Set-OrInsertYamlScalar $yt "fusion" $pc.Fusion
        $yt = Set-OrInsertYamlScalar $yt "concat_reg_to_seg" $pc.ConcatReg
        $yt = Set-OrInsertYamlScalar $yt "pretrained" $pc.Pre
        $yt = Set-ExtraArgValue $yt "--oversample" "`"$($pc.Oversample)`""
        $yt = Set-ExtraArgValue $yt "--learn_task_weights" "`"$($pc.LearnW)`""
        $expRel = "$BatchId/04_paper_ablation/$AblationArch/$($pc.Name)-p$selectedPatchPx"
        $downstreamJobs += [PSCustomObject]@{
            StageGroup = "04_paper_ablation"
            Network    = $AblationArch
            PatchSize  = $selectedPatchPx
            Epochs     = $EpochsAblation
            ExpRel     = $expRel
            YamlText   = $yt
        }
    }
}

if ($downstreamJobs.Count -gt 0) {
    $allScheduledJobs += $downstreamJobs
    Save-BatchManifest $selectedPatchPx
    Write-BatchLog "=== ESTAGIOS 2/3/4 COM PATCH VENCEDOR = ${selectedPatchPx} px ($($downstreamJobs.Count) jobs) ==="
    $r2 = Prepare-And-Run-Jobs $downstreamJobs
    $okCount += $r2.Ok
    $failCount += $r2.Fail
}

# ---- 5) Avaliacao Holdout Consolidada + Relatorios do Batch e Global ---------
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
