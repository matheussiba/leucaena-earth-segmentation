# =============================================================================
# Orquestrador LiDAR: AOI (NOMENC) -> [CHM, INTENSITY] no pool
# -----------------------------------------------------------------------------
# Engines (-Engine):
#   python   (default) prep-lidar-scene.py (PDAL: 1st return + p99) via Docker
#   r        R/lidR (MDT TIN + CHM lspikefree) -> align Docker
#   geotrees protocolo GeoTrees/GCA (Fischer 2024; testes IGC) -> align Docker
#            DSM 1º retorno + lspikefree, CHM=DSM-DTM (make_lidar_products_geotrees.R)
#
# Exemplo:
#   .\run_lidar_pipeline.ps1 -aoi 261002-riodaspedras
#   .\run_lidar_pipeline.ps1 -aoi 261002-riodaspedras -Engine r
#   .\run_lidar_pipeline.ps1 -aoi 261002-riodaspedras -Engine geotrees -Force
#   .\run_lidar_pipeline.ps1 -aoi 261002-riodaspedras -Engine r -Mode products
#
# .env: PHD_RUN_ROOT, R_BIN (Engine r|geotrees), LASTOOLS_PATH (opcional, catalog)
# =============================================================================
param(
    [Parameter(Mandatory = $true)]
    [string]$aoi,
    [ValidateSet("r", "python", "geotrees")]
    [string]$Engine = "python",
    [ValidateSet("all", "products", "align")]
    [string]$Mode = "all",
    [switch]$Force,
    [switch]$NoOptical,
    [switch]$NoIntensity,
    [double]$Res = -1,       # -1 = default por engine (python/geotrees:1.0, r:0.5)
    [double]$ChmMax = 120,
    [double]$MaxEdge = 50,   # TIN (r|geotrees)
    [int]$Workers = 4,       # r|geotrees
    [int]$Threads = 12,      # r|geotrees
    [ValidateSet("perfile", "catalog")]
    [string]$GeotreesProtocol = "perfile",
    [string]$AlsRoot = "",
    [ValidateSet("structural3", "pulsedensity", "pointdensity", "none")]
    [string]$AlsProducts = "structural3",
    [switch]$NoAlsSync
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# ---- .env -------------------------------------------------------------------
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$envFile = Join-Path $repoRoot ".env"
if (-not (Test-Path $envFile)) { throw "Falta $envFile (copie de .env.example)." }
$vars = @{}
Get-Content $envFile | ForEach-Object {
    $line = $_.Trim()
    if ($line -eq "" -or $line.StartsWith("#")) { return }
    if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$') {
        $vars[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'")
    }
}
if (-not $vars.ContainsKey("PHD_RUN_ROOT") -or [string]::IsNullOrWhiteSpace($vars["PHD_RUN_ROOT"])) {
    throw "PHD_RUN_ROOT ausente no .env ($envFile)"
}
$root = ($vars["PHD_RUN_ROOT"] -replace '/', '\').TrimEnd('\')
Write-Host "env: $envFile"
Write-Host "PHD_RUN_ROOT: $root"
if (-not (Test-Path $root)) {
    throw "PHD_RUN_ROOT nao existe: $root (ajuste no .env)"
}
$Rbin = "Rscript"
if ($vars.ContainsKey("R_BIN") -and -not [string]::IsNullOrWhiteSpace($vars["R_BIN"])) {
    $Rbin = $vars["R_BIN"].Trim()
}

if ($Res -lt 0) {
    $Res = if ($Engine -eq "r") { 0.5 } else { 1.0 }  # python + geotrees: 1 m
}
if ($Engine -eq "geotrees" -and $ChmMax -eq 120) {
    # GeoTrees paper / ALS_processing.R usam height_lim=125 por default
    $ChmMax = 125
}

# ---- sync sob demanda de O:\ALS_IGC (default: ativo; roda no host) ----------
if (-not $NoAlsSync) {
    $syncScript = Join-Path $repoRoot "pipeline\sync_als_igc.py"
    if (Test-Path $syncScript) {
        $syncArgs = @($syncScript, "--root", $root, "--aoi", $aoi, "--products", $AlsProducts)
        if (-not [string]::IsNullOrWhiteSpace($AlsRoot)) {
            $syncArgs += @("--als-root", $AlsRoot)
        }
        if ($Force) { $syncArgs += "--force" }
        Write-Host "Verificando/sincronizando produtos LiDAR ($AlsProducts) de ALS_IGC (padrao O:\ALS_IGC)..."
        & python @syncArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[WARN] sync_als_igc.py retornou exit $LASTEXITCODE; continuando com pool local."
        }
    }
}

# ---- resolve AOI -> optical tiles + laz/chm stems (NOMENC) ------------------
Write-Host "Resolvendo AOI '$aoi' em $root ..."
$resolveJson = & python (Join-Path $PSScriptRoot "resolve_aoi_lidar.py") --root $root --aoi $aoi
if ($LASTEXITCODE -ne 0) { throw "resolve_aoi_lidar.py falhou" }
$info = $resolveJson | ConvertFrom-Json
if ($info.n_optical -lt 1) {
    throw "AOI nao resolveu nenhum tile optico. Cheque NOMENC_* vs tiles/optical/rgbnir/*.tif."
}
# paths.rgbnir = PHD_RUN_ROOT/tiles/optical/rgbnir
$RGB_HOST = ($info.paths.rgbnir -replace '/', '\')
$RGB_CONT = ($info.paths.rgbnir -replace '\\', '/')
# container: /data/tiles/...  (TILES_HOST monta tiles/)
if ($RGB_CONT -match '[/\\]tiles[/\\](.+)$') {
    $RGB_CONT = "/data/tiles/" + $Matches[1].Replace('\', '/')
} else {
    $RGB_CONT = "/data/tiles/optical/rgbnir"
}
$chmStems = @($info.chm_stems)
if ($info.n_laz -lt 1 -and $chmStems.Count -lt 1) {
    throw "AOI nao resolveu nenhum LAZ (tiles/lidar/raw) nem CHM pre-processado (tiles/lidar/products / O:\ALS_IGC)."
}

$optical = @($info.optical_tiles)
$lazStems = @($info.laz_stems)
$lazNamesCsv = ($lazStems -join ",")
$LAZ_HOST  = $info.paths.laz  -replace '/', '\'
$PROD_HOST = $info.paths.products -replace '/', '\'
$RAS_HOST  = $info.paths.rasters -replace '/', '\'

Write-Host "AOI: $aoi | via $($info.resolved_via) | Engine=$Engine"
Write-Host "  optical ($($optical.Count)): $($optical -join ', ')"
Write-Host "  laz     ($($lazStems.Count)): $($lazStems -join ', ')"
Write-Host "  chm     ($($chmStems.Count)): $($chmStems -join ', ')"
Write-Host "Mode: $Mode | Force=$Force | Res=$Res | ChmMax=$ChmMax"
if ($Engine -eq "r" -or $Engine -eq "geotrees") {
    Write-Host "Workers=$Workers | Threads=$Threads | MaxEdge=$MaxEdge m (TIN)"
    Write-Host "R: $Rbin"
    if ($Engine -eq "geotrees") {
        Write-Host "GeoTrees protocol=$GeotreesProtocol | ChmMax=$ChmMax (height_lim)"
    }
}

New-Item -ItemType Directory -Force -Path $PROD_HOST, $RAS_HOST | Out-Null
$env:TILES_HOST = ($root + "\tiles") -replace '\\', '/'

function Get-TileLaz([string]$tile) {
    return @($lazStems | Where-Object { $_ -eq $tile -or $_.StartsWith(("{0}-" -f $tile)) })
}

function Get-TileChm([string]$tile) {
    return @($chmStems | Where-Object { $_ -eq $tile -or $_.StartsWith(("{0}-" -f $tile)) })
}

function Test-Aoi-R-Products {
    $targetStems = if ($lazStems.Count -gt 0) { $lazStems } else { $chmStems }
    if ($targetStems.Count -eq 0) { return $false }
    foreach ($stem in $targetStems) {
        if (-not (Test-Path (Join-Path $PROD_HOST "${stem}_CHM.tif"))) { return $false }
    }
    return $true
}

# =============================================================================
# Engine = python  (prep-lidar-scene.py com LAZ; ou align direto se vier de O:\ALS_IGC)
# =============================================================================
if ($Engine -eq "python") {
    if ($NoOptical) {
        throw "-Engine python exige optico (prep-lidar-scene.py). Sem -NoOptical."
    }
    if ($Mode -eq "align") {
        Write-Host "[WARN] -Engine python nao tem passo align separado (tudo em prep-lidar-scene). Rodando pipeline completo."
    }

    Write-Host ("`n[Engine python] Docker (TILES_HOST={0})" -f $env:TILES_HOST)

    foreach ($tile in $optical) {
        $outHost = Join-Path $RAS_HOST ("{0}.tif" -f $tile)
        if ((Test-Path $outHost) -and -not $Force) {
            Write-Host ("  ja existe {0}.tif -> pulando (use -Force p/ refazer)" -f $tile)
            continue
        }
        $tileLaz = Get-TileLaz $tile
        $tileChm = Get-TileChm $tile
        if ($tileChm.Count -gt 0) {
            # Usa CHMs pre-processados (ex.: transferidos de O:\ALS_IGC -> tiles/lidar/products)
            $chmGlob = "{0}*_CHM.tif" -f $tile
            $pyargs = @(
                "scripts/lidar-products/align_lidar_to_optical.py",
                "--chm-dir", "/data/tiles/lidar/products",
                "--chm-glob", $chmGlob,
                "--optical", ("{0}/{1}.tif" -f $RGB_CONT.TrimEnd('/'), $tile),
                "--out", ("/data/tiles/lidar/rasters/{0}.tif" -f $tile)
            )
            $hasRpp = @(Get-ChildItem -Path $PROD_HOST -Filter ("{0}*_RET_PER_PULSE.tif" -f $tile) -ErrorAction SilentlyContinue).Count -gt 0
            $hasGr  = @(Get-ChildItem -Path $PROD_HOST -Filter ("{0}*_GROUND_RATIO.tif" -f $tile) -ErrorAction SilentlyContinue).Count -gt 0
            if (-not $NoIntensity -and $AlsProducts -eq "structural3" -and $hasRpp -and $hasGr) {
                $pyargs += @(
                    "--band2-dir", "/data/tiles/lidar/products",
                    "--band2-glob", ("{0}*_RET_PER_PULSE.tif" -f $tile),
                    "--band2-name", "RET_PER_PULSE",
                    "--band3-dir", "/data/tiles/lidar/products",
                    "--band3-glob", ("{0}*_GROUND_RATIO.tif" -f $tile),
                    "--band3-name", "GROUND_RATIO"
                )
                Write-Host ("  [INFO] {0}: montando 3 bandas estruturais [CHM, RET_PER_PULSE, GROUND_RATIO]" -f $tile)
            } elseif ($tileLaz.Count -gt 0 -and -not $NoIntensity) {
                $pyargs += @("--laz-dir", "/data/tiles/lidar/raw", "--laz-names", ($tileLaz -join ","))
            } elseif (-not $NoIntensity -and $AlsProducts -ne "none" -and $AlsProducts -ne "structural3") {
                $b2Tag = if ($AlsProducts -eq "pointdensity") { "POINTDENSITY" } else { "PULSEDENSITY" }
                $pyargs += @(
                    "--band2-dir", "/data/tiles/lidar/products",
                    "--band2-glob", ("{0}*_{1}.tif" -f $tile, $b2Tag),
                    "--band2-name", $b2Tag
                )
                Write-Host ("  [INFO] {0}: sem LAZ -> usando {1} (de O:\ALS_IGC) como banda 2" -f $tile, $b2Tag)
            } else {
                $pyargs += "--no-intensity"
            }
            Write-Host ("  align ALS_IGC {0} ({1} CHM, {2} LAZ)" -f $tile, $tileChm.Count, $tileLaz.Count)
            docker compose run --rm lidar-align python @pyargs
            if ($LASTEXITCODE -ne 0) { throw ("align_lidar_to_optical falhou para {0} (exit {1})" -f $tile, $LASTEXITCODE) }
            Write-Host ("  -> {0}" -f $outHost)
            continue
        }
        if ($tileLaz.Count -eq 0) {
            Write-Host ("  [WARN] nenhum LAZ nem CHM para tile {0} - pulando" -f $tile)
            continue
        }
        $lazArgs = @()
        foreach ($stem in $tileLaz) {
            $lazArgs += "/data/tiles/lidar/raw/{0}.laz" -f $stem
        }
        $pyargs = @(
            "prep-lidar-scene.py",
            "--optical", ("{0}/{1}.tif" -f $RGB_CONT.TrimEnd('/'), $tile),
            "--out", ("/data/tiles/lidar/rasters/{0}.tif" -f $tile),
            "--resolution", ("{0}" -f $Res).Replace(",", "."),
            "--chm-max-m", $ChmMax,
            "--laz"
        ) + $lazArgs

        Write-Host ("  prep-lidar-scene {0} (opt={1}/{0}.tif, {2} LAZ, res={3} m)" -f $tile, $RGB_CONT.TrimEnd('/'), $tileLaz.Count, $Res)
        docker compose run --rm lidar-align python @pyargs
        if ($LASTEXITCODE -ne 0) { throw ("prep-lidar-scene falhou para {0} (exit {1})" -f $tile, $LASTEXITCODE) }
        Write-Host ("  -> {0}" -f $outHost)
    }

    Write-Host ("`nLiDAR do AOI '{0}' pronto (engine=python) em: {1}" -f $aoi, $RAS_HOST)
    return
}

# =============================================================================
# Engine = r | geotrees: R products -> align_lidar_to_optical.py
# =============================================================================
if ($Mode -eq "products" -or $Mode -eq "all") {
    $have = Test-Aoi-R-Products
    if ($have -and -not $Force -and $Mode -eq "all") {
        Write-Host "CHM do AOI ja existem em $PROD_HOST -> pulando R (use -Force p/ refazer)."
    } else {
        if (-not (Test-Path $Rbin) -and -not (Get-Command $Rbin -ErrorAction SilentlyContinue)) {
            throw "Rscript nao encontrado ('$Rbin'). Ajuste R_BIN no .env."
        }
        if ($Engine -eq "geotrees") {
            $rargs = @(".\make_lidar_products_geotrees.R",
                       "--laz-dir", $LAZ_HOST,
                       "--out-dir", $PROD_HOST,
                       "--names", $lazNamesCsv,
                       "--res", ("{0}" -f $Res).Replace(",", "."),
                       "--max-edge", ("{0}" -f $MaxEdge).Replace(",", "."),
                       "--chm-max", $ChmMax,
                       "--workers", $Workers,
                       "--threads", $Threads,
                       "--protocol", $GeotreesProtocol)
            if ($Force) { $rargs += "--force" }
            if ($vars.ContainsKey("LASTOOLS_PATH") -and $vars["LASTOOLS_PATH"]) {
                $rargs += @("--path-lastools", $vars["LASTOOLS_PATH"])
            }
            Write-Host "`n[PASSO 1 - GeoTrees] $Rbin $($rargs -join ' ')"
            & $Rbin @rargs
            if ($LASTEXITCODE -ne 0) { throw "make_lidar_products_geotrees.R falhou (exit $LASTEXITCODE)" }
        } else {
            $rargs = @(".\make_lidar_products.R",
                       "--laz-dir", $LAZ_HOST,
                       "--out-dir", $PROD_HOST,
                       "--names", $lazNamesCsv,
                       "--res", ("{0}" -f $Res).Replace(",", "."),
                       "--max-edge", ("{0}" -f $MaxEdge).Replace(",", "."),
                       "--chm-max", $ChmMax,
                       "--workers", $Workers,
                       "--threads", $Threads)
            if ($Force) { $rargs += "--force" }
            Write-Host "`n[PASSO 1 - R] $Rbin $($rargs -join ' ')"
            & $Rbin @rargs
            if ($LASTEXITCODE -ne 0) { throw "make_lidar_products.R falhou (exit $LASTEXITCODE)" }
        }
    }
}

if ($Mode -eq "products") {
    Write-Host "`nSo passo R/GeoTrees concluido. Produtos em: $PROD_HOST"
    return
}

if (-not (Test-Aoi-R-Products)) {
    throw "Sem CHM do AOI em $PROD_HOST. Rode -Mode products (ou all) primeiro."
}

Write-Host ("`n[PASSO 2 - Docker] align por tile optico (TILES_HOST={0})" -f $env:TILES_HOST)

foreach ($tile in $optical) {
    $outHost = Join-Path $RAS_HOST ("{0}.tif" -f $tile)
    if ((Test-Path $outHost) -and -not $Force -and -not $NoOptical) {
        Write-Host ("  ja existe {0}.tif -> pulando align (use -Force p/ refazer)" -f $tile)
        continue
    }
    $tileLaz = Get-TileLaz $tile
    if ($tileLaz.Count -eq 0) {
        Write-Host ("  [WARN] nenhum LAZ para tile {0} - pulando" -f $tile)
        continue
    }
    $tileLazCsv = ($tileLaz -join ",")
    $chmGlob = "{0}*_CHM.tif" -f $tile

    $pyargs = @(
        "scripts/lidar-products/align_lidar_to_optical.py",
        "--chm-dir", "/data/tiles/lidar/products",
        "--chm-glob", $chmGlob,
        "--laz-dir", "/data/tiles/lidar/raw",
        "--laz-names", $tileLazCsv,
        "--out", ("/data/tiles/lidar/rasters/{0}.tif" -f $tile)
    )
    if ($NoOptical) { $pyargs += "--no-optical" }
    else { $pyargs += @("--optical", ("{0}/{1}.tif" -f $RGB_CONT.TrimEnd('/'), $tile)) }
    if ($NoIntensity) { $pyargs += "--no-intensity" }

    Write-Host ("  align {0} ({1} LAZ)" -f $tile, $tileLaz.Count)
    docker compose run --rm lidar-align python @pyargs
    if ($LASTEXITCODE -ne 0) { throw ("align falhou para {0} (exit {1})" -f $tile, $LASTEXITCODE) }
    Write-Host ("  -> {0}" -f $outHost)
}

Write-Host ("`nLiDAR do AOI '{0}' pronto (engine={1}) em: {2}" -f $aoi, $Engine, $RAS_HOST)
