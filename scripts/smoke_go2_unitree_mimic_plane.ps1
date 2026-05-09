$ErrorActionPreference = "Stop"

Set-Location "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:WARP_CACHE_PATH = "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab\outputs\warp_cache_go2_unitree_mimic_plane_smoke"

New-Item -ItemType Directory -Force ".\outputs" | Out-Null
New-Item -ItemType Directory -Force $env:WARP_CACHE_PATH | Out-Null

& "C:\Users\yajie\env_isaaclab\Scripts\python.exe" `
    ".\scripts\rsl_rl\train.py" `
    --task Isaac-Go2-Unitree-Mimic-Plane-v0 `
    --resume `
    --load_run seed_from_better_walk_2998 `
    --checkpoint model_2998.pt `
    --max_iterations 1 `
    --num_envs 16 `
    --headless
