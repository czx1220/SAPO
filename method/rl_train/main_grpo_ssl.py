#!/usr/bin/env python3
"""
SSL GRPO 自监督训练入口: 复用 verl main_ppo 的 hydra config, 只把 TaskRunner 换成 SSLTaskRunner。

run_ppo(driver 进程) 用模块全局 TaskRunner 造 ray.remote actor; 这里在 driver 里 patch
verl.trainer.main_ppo.TaskRunner = SSLTaskRunner, 之后 SSLTaskRunner 在 actor 进程内再把
worker / trainer 换成 SSL 版(见 ssl_ray_trainer.SSLTaskRunner)。

用法与 verl.trainer.main_ppo 完全一致(同一套 hydra 覆盖), 见 train_grpo_charades.sh。
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/train 上 PYTHONPATH

print("[SSL-MAIN] main_grpo_ssl.py starting...", flush=True)

try:
    import verl.trainer.main_ppo as mp  # noqa: E402
    print("[SSL-MAIN] verl.trainer.main_ppo imported OK", flush=True)
except Exception as e:
    print(f"[SSL-MAIN] FATAL: cannot import verl.trainer.main_ppo: {e}", flush=True)
    traceback.print_exc()
    sys.exit(1)

try:
    from ssl_ray_trainer import SSLTaskRunner  # noqa: E402
    print("[SSL-MAIN] ssl_ray_trainer.SSLTaskRunner imported OK", flush=True)
except Exception as e:
    print(f"[SSL-MAIN] FATAL: cannot import ssl_ray_trainer: {e}", flush=True)
    traceback.print_exc()
    sys.exit(1)

# driver 进程: run_ppo 会 ray.remote(num_cpus=1)(TaskRunner) —— 换成 SSL 版
mp.TaskRunner = SSLTaskRunner
print(f"[SSL-MAIN] TaskRunner patched to {SSLTaskRunner}", flush=True)

if __name__ == "__main__":
    try:
        mp.main()  # 复用 verl 的 @hydra.main(config_path="config", config_name="ppo_trainer")
    except Exception as e:
        print(f"[SSL-MAIN] FATAL in mp.main(): {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)
