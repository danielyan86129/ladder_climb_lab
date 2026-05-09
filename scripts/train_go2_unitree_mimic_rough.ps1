$ErrorActionPreference = "Stop"

Set-Location "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:WARP_CACHE_PATH = "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab\outputs\warp_cache_go2_unitree_mimic_rough"

New-Item -ItemType Directory -Force ".\outputs" | Out-Null
New-Item -ItemType Directory -Force $env:WARP_CACHE_PATH | Out-Null

Start-Transcript -Path ".\outputs\go2_unitree_mimic_rough_train.log" -Force

& "C:\Users\yajie\env_isaaclab\Scripts\python.exe" `
    ".\scripts\rsl_rl\train.py" `
    --task Isaac-Go2-Unitree-Mimic-Rough-v0 `
    --resume `
    --load_run seed_from_mimic_plane_3297 `
    --checkpoint model_3297.pt `
    --max_iterations 300 `
    --num_envs 1024 `
    --headless

Stop-Transcript
