param(
    [ValidateSet("approach", "mount", "partial", "full", "teacher-mount", "teacher-full", "teacher-top-goal", "teacher-top-goal-easy", "teacher-top-goal-ramp", "paper-teacher-ramp", "paper-teacher-easy", "paper-teacher-generated-ladder", "paper-teacher-generated-ladder-lidar")]
    [string]$Stage = "paper-teacher-ramp",

    [int]$NumEnvs = 16,
    [int]$MaxIterations = 2,
    [int]$VideoLength = 64,
    [int]$VideoInterval = 1,
    [string]$RunName = "",
    [string]$Viz = "none",
    [string]$RenderingMode = "performance",
    [switch]$NoIsolateKitCache,
    [switch]$UseRemoteAssets
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if ($RunName -eq "") {
    $RunName = "repro_train_video_${Stage}_${NumEnvs}env_${MaxIterations}iter_${RenderingMode}"
}

$kitArgs = ""
if (-not $NoIsolateKitCache) {
    $safeRunName = $RunName -replace "[^a-zA-Z0-9_.-]", "_"
    $isolationRoot = Join-Path $repoRoot "outputs\kit_repro_isolation\$safeRunName"
    $fakeUserProfile = Join-Path $isolationRoot "userprofile"
    $localAppData = Join-Path $fakeUserProfile "AppData\Local"
    $appData = Join-Path $fakeUserProfile "AppData\Roaming"
    $documents = Join-Path $fakeUserProfile "Documents"
    $tempDir = Join-Path $isolationRoot "temp"
    $kitUserConfig = Join-Path $isolationRoot "kit_user.config.json"
    $kitRegistryCache = Join-Path $isolationRoot "kit_registry_cache"
    $optixCache = Join-Path $localAppData "NVIDIA\OptixCache"
    $warpCache = Join-Path $isolationRoot "warp_cache"

    @(
        $fakeUserProfile,
        $localAppData,
        $appData,
        $documents,
        (Join-Path $documents "Kit\apps\IsaacLab\scripts\new_stage"),
        (Join-Path $documents "Kit\shared"),
        $tempDir,
        $kitRegistryCache,
        $optixCache,
        $warpCache
    ) | ForEach-Object { New-Item -ItemType Directory -Force -Path $_ | Out-Null }

    if (-not (Test-Path $kitUserConfig)) {
        "{}" | Set-Content -Path $kitUserConfig -Encoding ascii
    }

    $env:USERPROFILE = $fakeUserProfile
    $env:LOCALAPPDATA = $localAppData
    $env:APPDATA = $appData
    $env:TEMP = $tempDir
    $env:TMP = $tempDir
    $env:OPTIX_CACHE_PATH = $optixCache
    $env:WARP_CACHE_PATH = $warpCache

    $kitArgs = "--/app/userConfigPath=$kitUserConfig --/exts/omni.kit.registry.nucleus/cachePath=$kitRegistryCache --/app/file/ignoreUnsavedOnExit=true"

    Write-Output "[INFO] Isolated Kit repro root: $isolationRoot"
    Write-Output "[INFO] Isolated OptiX cache: $optixCache"
}

$trainArgs = @{
    Stage = $Stage
    RunName = $RunName
    MaxIterations = $MaxIterations
    NumEnvs = $NumEnvs
    VideoLength = $VideoLength
    VideoInterval = $VideoInterval
    Viz = $Viz
    RenderingMode = $RenderingMode
    NoResume = $true
}

if ($kitArgs -ne "") {
    $trainArgs.KitArgs = $kitArgs
}

if ($UseRemoteAssets) {
    $trainArgs.UseRemoteAssets = $true
}

$env:OMNI_KIT_ACCEPT_EULA = "YES"

Write-Output "[INFO] Running ladder MoB train-video repro."
Write-Output "[INFO] Stage: $Stage"
Write-Output "[INFO] NumEnvs: $NumEnvs"
Write-Output "[INFO] MaxIterations: $MaxIterations"
Write-Output "[INFO] VideoLength: $VideoLength"
Write-Output "[INFO] VideoInterval: $VideoInterval"
Write-Output "[INFO] RenderingMode: $RenderingMode"
Write-Output "[INFO] RunName: $RunName"

& "$PSScriptRoot\train_ladder_mob_stage.ps1" @trainArgs
