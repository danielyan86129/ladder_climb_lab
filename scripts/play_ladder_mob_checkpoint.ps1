param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("approach", "mount", "partial", "full", "teacher-mount", "teacher-full", "teacher-top-goal", "teacher-top-goal-easy", "teacher-top-goal-ramp", "paper-teacher-ramp", "paper-teacher-easy", "paper-teacher-generated-ladder", "paper-teacher-generated-ladder-lidar")]
    [string]$Stage,

    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,

    [int]$VideoLength = 0,
    [int]$NumEnvs = 1,
    [string]$Viz = "",
    [string]$Go2UsdPath = "",
    [string]$FrameRunName = "",
    [int]$FrameCount = 6,
    [switch]$DebugHeightScan
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:LADDER_MOB_LOCAL_TERRAIN = "1"
$env:WARP_CACHE_PATH = Join-Path $repoRoot "outputs\warp_cache_ladder_mob_play_$Stage"
New-Item -ItemType Directory -Force -Path $env:WARP_CACHE_PATH | Out-Null

if ($Go2UsdPath -eq "") {
    $localGo2UsdPath = Join-Path (Split-Path -Parent $repoRoot) "assets\robots\unitree\Go2\go2.usd"
    if (Test-Path $localGo2UsdPath) {
        $env:LADDER_MOB_GO2_USD_PATH = $localGo2UsdPath
    }
} else {
    $env:LADDER_MOB_GO2_USD_PATH = $Go2UsdPath
}

$taskByStage = @{
    approach      = "Isaac-Ladder-MoB-Approach-Unitree-Go2-Play-v0"
    mount         = "Isaac-Ladder-MoB-Mount-Unitree-Go2-Play-v0"
    partial       = "Isaac-Ladder-MoB-Partial-Climb-Unitree-Go2-Play-v0"
    full          = "Isaac-Ladder-MoB-Full-Climb-Unitree-Go2-Play-v0"
    "teacher-mount" = "Isaac-Ladder-MoB-Teacher-Mount-Unitree-Go2-Play-v0"
    "teacher-full"  = "Isaac-Ladder-MoB-Teacher-Full-Climb-Unitree-Go2-Play-v0"
    "teacher-top-goal" = "Isaac-Ladder-MoB-Teacher-Top-Goal-Unitree-Go2-Play-v0"
    "teacher-top-goal-easy" = "Isaac-Ladder-MoB-Teacher-Top-Goal-Easy-Unitree-Go2-Play-v0"
    "teacher-top-goal-ramp" = "Isaac-Ladder-MoB-Teacher-Top-Goal-Ramp-Unitree-Go2-Play-v0"
    "paper-teacher-ramp" = "Isaac-Ladder-Paper-Teacher-Ramp-Unitree-Go2-Play-v0"
    "paper-teacher-easy" = "Isaac-Ladder-Paper-Teacher-Easy-Unitree-Go2-Play-v0"
    "paper-teacher-generated-ladder" = "Isaac-Ladder-Paper-Teacher-Generated-Ladder-Unitree-Go2-Play-v0"
    "paper-teacher-generated-ladder-lidar" = "Isaac-Ladder-Paper-Teacher-Generated-Ladder-Lidar-Unitree-Go2-Play-v0"
}

$playArgs = @(
    ".\scripts\rsl_rl\play.py",
    "--task", $taskByStage[$Stage],
    "--checkpoint", $Checkpoint,
    "--num_envs", $NumEnvs
)

if ($VideoLength -gt 0) {
    $playArgs += @("--video", "--video_length", $VideoLength)
    if ($FrameRunName -ne "") {
        $videoRecordDir = Join-Path (Split-Path -Parent $repoRoot) "outputs\ladder_mob_eval_videos\$FrameRunName"
        New-Item -ItemType Directory -Force -Path $videoRecordDir | Out-Null
        $playArgs += @("--video_dir", $videoRecordDir, "--video_name", $FrameRunName)
    }
}

if ($Viz -eq "") {
    $Viz = if ($VideoLength -gt 0) { "none" } else { "kit" }
}
$playArgs += @("--viz", $Viz)

if ($DebugHeightScan) {
    $playArgs += "--debug_height_scan"
}

$checkpointDir = Split-Path -Parent $Checkpoint
& "C:\Users\yajie\env_isaaclab\Scripts\python.exe" $playArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if (($VideoLength -gt 0) -and ($FrameRunName -ne "")) {
    $videoDir = Join-Path (Split-Path -Parent $repoRoot) "outputs\ladder_mob_eval_videos\$FrameRunName"
    $video = Get-ChildItem -Path $videoDir -Filter "*.mp4" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if ($null -ne $video) {
        $frameDir = Join-Path (Split-Path -Parent $repoRoot) "outputs\ladder_mob_debug_frames\$FrameRunName"
        & "C:\Users\yajie\env_isaaclab\Scripts\python.exe" ".\scripts\tools\extract_video_frames.py" `
            --video $video.FullName `
            --output_dir $frameDir `
            --count $FrameCount
        Write-Output "[INFO] Kept eval video: $($video.FullName)"
        Write-Output "[INFO] Extracted eval frames: $frameDir"
    }
}
