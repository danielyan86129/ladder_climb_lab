$ErrorActionPreference = "Stop"

Set-Location "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$env:WARP_CACHE_PATH = "C:\Users\yajie\robot_climb_ladder_issac\ladder_climb_lab\outputs\warp_cache_go2_unitree_mimic_plane"

New-Item -ItemType Directory -Force ".\outputs" | Out-Null
New-Item -ItemType Directory -Force $env:WARP_CACHE_PATH | Out-Null

Start-Transcript -Path ".\outputs\go2_unitree_mimic_plane_train.log" -Force

& "C:\Users\yajie\env_isaaclab\Scripts\python.exe" `
    ".\scripts\rsl_rl\train.py" `
    --task Isaac-Go2-Unitree-Mimic-Plane-v0 `
    --resume `
    --load_run 2026-05-02_19-18-17_plane_posture_from_4295_2048env `
    --checkpoint model_4794.pt `
    --run_name plane_foot_clearance_from_4794_2048env `
    --max_iterations 500 `
    --num_envs 2048 `
    --headless

Stop-Transcript
