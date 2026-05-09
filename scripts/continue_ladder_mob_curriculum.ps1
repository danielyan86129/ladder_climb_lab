param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRunDir,

    [int]$DelaySeconds = 3600,
    [string]$NextStage = "paper-teacher-generated-ladder",
    [string]$NextRunName = "paper_teacher_generated_ladder_30_45deg_from_stable_ramp_latest_4096env_10000iter_novideo",
    [int]$MaxIterations = 10000,
    [int]$NumEnvs = 4096,
    [int]$MonitorIntervalSec = 1800,
    [string]$TrainTmuxTarget = "ladder_mob:train_resume",
    [string]$MonitorTmuxTarget = "ladder_mob:monitor_30min",
    [string]$LogPath = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

if ($LogPath -eq "") {
    $LogPath = Join-Path $repoRoot "outputs\ladder_mob_curriculum_handoff.log"
}
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $LogPath) | Out-Null

function Write-HandoffLog {
    param([string]$Message)
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Write-Output $line
    Add-Content -Path $LogPath -Value $line
}

Write-HandoffLog "[handoff] Waiting $DelaySeconds seconds before ladder curriculum handoff."
Start-Sleep -Seconds $DelaySeconds

$source = Resolve-Path $SourceRunDir
$checkpoint = Get-ChildItem -Path $source -Filter "model_*.pt" |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($null -eq $checkpoint) {
    throw "No checkpoint found in $source"
}

Write-HandoffLog "[handoff] Selected checkpoint: $($checkpoint.FullName)"
Write-HandoffLog "[handoff] Stopping current train pane: $TrainTmuxTarget"
tmux send-keys -t $TrainTmuxTarget C-c
Start-Sleep -Seconds 20

$trainCommand = ".\scripts\train_ladder_mob_stage.ps1 -Stage $NextStage -RunName $NextRunName -Checkpoint `"$($checkpoint.FullName)`" -MaxIterations $MaxIterations -NumEnvs $NumEnvs -NoVideo"
Write-HandoffLog "[handoff] Starting next train: $trainCommand"
tmux send-keys -t $TrainTmuxTarget "Set-Location $repoRoot" Enter
tmux send-keys -t $TrainTmuxTarget $trainCommand Enter

Start-Sleep -Seconds 180

$experimentByStage = @{
    "paper-teacher-easy" = "ladder_mob_go2_paper_teacher_easy"
    "paper-teacher-generated-ladder" = "ladder_mob_go2_paper_teacher_generated_ladder"
}
$experimentName = $experimentByStage[$NextStage]
if ($null -eq $experimentName) {
    throw "No experiment mapping configured for stage '$NextStage'"
}
$nextRunDir = Get-ChildItem -Path (Join-Path $repoRoot "logs\rsl_rl\$experimentName") -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like "*$NextRunName*" } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

if ($null -eq $nextRunDir) {
    Write-HandoffLog "[handoff] Next run dir not found yet. Monitor not restarted."
    exit 0
}

$monitorCommand = "C:\Users\yajie\env_isaaclab\Scripts\python.exe .\scripts\tools\monitor_ladder_mob_run.py --run-dir `"$($nextRunDir.FullName)`" --interval-sec $MonitorIntervalSec --eval-latest-on-snapshot --eval-stage $NextStage --eval-video-length 300 --eval-frame-count 6 --eval-prefix paper_teacher_generated_ladder_30min --debug-height-scan"
Write-HandoffLog "[handoff] Restarting monitor: $monitorCommand"
tmux send-keys -t $MonitorTmuxTarget C-c
Start-Sleep -Seconds 3
tmux send-keys -t $MonitorTmuxTarget "Set-Location $repoRoot" Enter
tmux send-keys -t $MonitorTmuxTarget $monitorCommand Enter

Write-HandoffLog "[handoff] Handoff complete."
