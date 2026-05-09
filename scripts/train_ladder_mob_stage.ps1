param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("approach", "mount", "partial", "full", "teacher-mount", "teacher-full", "teacher-top-goal", "teacher-top-goal-easy", "teacher-top-goal-ramp", "paper-teacher-ramp", "paper-teacher-easy", "paper-teacher-generated-ladder", "paper-teacher-generated-ladder-lidar")]
    [string]$Stage,

    [Parameter(Mandatory = $true)]
    [string]$RunName,

    [string]$LoadRun = "",
    [string]$Checkpoint = "",
    [int]$MaxIterations = 300,
    [int]$NumEnvs = 2048,
    [int]$VideoLength = 400,
    [int]$VideoInterval = 24000,
    [string]$Viz = "none",
    [string]$RenderingMode = "",
    [string]$KitArgs = "",
    [switch]$NoResume,
    [switch]$NoVideo,
    [switch]$UseRemoteAssets
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:WARP_CACHE_PATH = Join-Path $repoRoot "outputs\warp_cache_ladder_mob_train_$Stage"
New-Item -ItemType Directory -Force -Path $env:WARP_CACHE_PATH | Out-Null

if (-not $UseRemoteAssets) {
    $env:LADDER_MOB_LOCAL_TERRAIN = "1"
    $localGo2UsdPath = Join-Path (Split-Path -Parent $repoRoot) "assets\robots\unitree\Go2\go2.usd"
    if (Test-Path $localGo2UsdPath) {
        $env:LADDER_MOB_GO2_USD_PATH = $localGo2UsdPath
    }
}

$taskByStage = @{
    approach      = "Isaac-Ladder-MoB-Approach-Unitree-Go2-v0"
    mount         = "Isaac-Ladder-MoB-Mount-Unitree-Go2-v0"
    partial       = "Isaac-Ladder-MoB-Partial-Climb-Unitree-Go2-v0"
    full          = "Isaac-Ladder-MoB-Full-Climb-Unitree-Go2-v0"
    "teacher-mount" = "Isaac-Ladder-MoB-Teacher-Mount-Unitree-Go2-v0"
    "teacher-full"  = "Isaac-Ladder-MoB-Teacher-Full-Climb-Unitree-Go2-v0"
    "teacher-top-goal" = "Isaac-Ladder-MoB-Teacher-Top-Goal-Unitree-Go2-v0"
    "teacher-top-goal-easy" = "Isaac-Ladder-MoB-Teacher-Top-Goal-Easy-Unitree-Go2-v0"
    "teacher-top-goal-ramp" = "Isaac-Ladder-MoB-Teacher-Top-Goal-Ramp-Unitree-Go2-v0"
    "paper-teacher-ramp" = "Isaac-Ladder-Paper-Teacher-Ramp-Unitree-Go2-v0"
    "paper-teacher-easy" = "Isaac-Ladder-Paper-Teacher-Easy-Unitree-Go2-v0"
    "paper-teacher-generated-ladder" = "Isaac-Ladder-Paper-Teacher-Generated-Ladder-Unitree-Go2-v0"
    "paper-teacher-generated-ladder-lidar" = "Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-v0"
}

$argsList = @(
    ".\scripts\rsl_rl\train.py",
    "--task", $taskByStage[$Stage],
    "--run_name", $RunName,
    "--max_iterations", $MaxIterations,
    "--num_envs", $NumEnvs,
    "--viz", $Viz
)

if ($RenderingMode -ne "") {
    $argsList += @("--rendering_mode", $RenderingMode)
}

if ($KitArgs -ne "") {
    $argsList += @("--kit_args", $KitArgs)
}

if (-not $NoVideo) {
    $argsList += @(
        "--video",
        "--video_length", $VideoLength,
        "--video_interval", $VideoInterval
    )
}

if (-not $NoResume) {
    $argsList += "--resume"
    if ($LoadRun -ne "") {
        $argsList += @("--load_run", $LoadRun)
    }
    if ($Checkpoint -ne "") {
        $argsList += @("--checkpoint", $Checkpoint)
    }
}

& "C:\Users\yajie\env_isaaclab\Scripts\python.exe" $argsList
