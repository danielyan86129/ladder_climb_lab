$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:WARP_CACHE_PATH = Join-Path $repoRoot "outputs\warp_cache_go2_unitree_mimic_rough_from_mild"
New-Item -ItemType Directory -Force -Path $env:WARP_CACHE_PATH | Out-Null

Start-Transcript -Path ".\outputs\go2_unitree_mimic_rough_from_mild_train.log" -Force

& C:\Users\yajie\env_isaaclab\Scripts\python.exe .\scripts\rsl_rl\train.py `
    --task Isaac-Go2-Unitree-Mimic-Rough-v0 `
    --resume `
    --load_run seed_from_mild_rough_5792 `
    --checkpoint model_5792.pt `
    --run_name rough_smoother_mix_from_5792_stable `
    --max_iterations 500 `
    --num_envs 1024 `
    --headless

Stop-Transcript
