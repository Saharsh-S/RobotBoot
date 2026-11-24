"""Closed-loop LIBERO-Object rollouts (Spec 05 step 7; reused by Specs 06-07). LINUX ONLY (Kaggle).

LeRobot's `hf-libero` dependency installs only on Linux (lerobot 0.7.0 metadata), so this cannot run
on the Mac. It reuses LeRobot's own evaluator (`lerobot.scripts.lerobot_eval.eval_policy_all`) and
only supplies our policy + processors (same loader, features, rename map and TRAIN-split stats as the
offline harness).

  MUJOCO_GL=egl python scripts/rollout_libero.py --checkpoint pretrained --out results/baseline

Protocol (fixed; docs/metrics.md §Rollouts): suite libero_object, all 10 tasks, 10 episodes per task,
start_seed 0, 256x256 rendering (= training images), max 280 steps (LeRobot's suite limit), one
predicted action per 20 Hz sim step, chunks of 50 executed open-loop (n_action_steps = 50).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROTOCOL = {"suite": "libero_object", "episodes_per_task": 10, "start_seed": 0, "n_envs": 5,
            "observation_hw": [256, 256], "control_hz": 20, "n_action_steps": 50, "protocol_version": 1}


def orientation_check(env_cfg, spec, splits, out_png: Path) -> dict:
    """Compare the first sim observation (as the policy receives it) with a TRAIN frame of the same task.

    Correlation of grayscale pixels with the dataset frame as-is vs rotated 180 degrees: the higher one
    tells which orientation the sim matches (scenes differ only in object placement).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from lerobot.envs import close_envs, make_env
    from lerobot.envs.utils import prepare_canonical_observation

    from robotboot.data.ingest import load_episodes

    envs = make_env(env_cfg, n_envs=1)
    env = next(iter(next(iter(envs.values())).values()))  # {suite: {task_id: vec_env}}
    obs, _ = env.reset(seed=[0])
    o = prepare_canonical_observation(obs)
    task_text = list(env.call("task_description"))[0]
    close_envs(envs)
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(spec.repo_id, revision=spec.revision)
    tidx = {str(t): int(i) for t, i in zip(meta.tasks.index, meta.tasks["task_index"])}.get(task_text)
    if tidx is None or tidx not in splits.per_task:
        return {"error": f"sim task {task_text!r} not found among the dataset's LIBERO-Object tasks"}
    ep = load_episodes(spec, episodes=[splits.per_task[tidx]["train"][0]])[0]  # one TRAIN episode only
    res = {"task": task_text, "dataset_episode": ep.episode_index, "cameras": {}}
    keys = [k for k in o if k.startswith("observation.images.")]
    fig, axes = plt.subplots(len(keys), 3, figsize=(7.5, 2.6 * len(keys)))
    for r, k in enumerate(sorted(keys)):
        sim = o[k][0].float()
        sim = sim / 255.0 if sim.max() > 1.5 else sim  # (C,H,W) in [0,1]
        data = torch.from_numpy(ep.frames(k, [0])[0]).float() / 255.0
        gray = lambda t: t.mean(0).flatten().numpy()  # noqa: E731
        c_same = float(np.corrcoef(gray(sim), gray(data))[0, 1])
        c_rot = float(np.corrcoef(gray(sim), gray(torch.flip(data, dims=[1, 2])))[0, 1])
        res["cameras"][k] = {"corr_same_orientation": c_same, "corr_rotated_180": c_rot,
                             "verdict": "same" if c_same > c_rot else "rotated_180", "sim_shape": list(sim.shape)}
        for c, (img, title) in enumerate(((sim, "sim (policy input)"), (data, f"dataset ep {ep.episode_index} frame 0"),
                                          (torch.flip(data, dims=[1, 2]), "dataset rotated 180°"))):
            axes[r, c].imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
            axes[r, c].set_title(f"{k.split('.')[-1]}: {title}", fontsize=7)
            axes[r, c].axis("off")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100, bbox_inches="tight")
    plt.close(fig)
    res["figure"] = str(out_png.relative_to(ROOT))
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="pretrained")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--episodes-per-task", type=int, default=PROTOCOL["episodes_per_task"])
    p.add_argument("--smoke", action="store_true", help="1 task x 1 episode, to check the setup only")
    args = p.parse_args()
    if platform.system() != "Linux":
        sys.exit("rollouts need Linux: lerobot[libero] (hf-libero) installs only on Linux. Run on Kaggle (kaggle/README.md).")

    import torch
    import yaml
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.scripts.lerobot_eval import eval_policy_all

    from robotboot.data.ingest import DatasetSpec
    from robotboot.data.splits import load_splits
    from robotboot.data.stats import load_train_stats
    from robotboot.embodiment.adapter import smolvla_features
    from robotboot.embodiment.load import load_robot_config
    from robotboot.model import load_policy_for_robot
    from robotboot.repro import environment_info, set_seed

    set_seed(PROTOCOL["start_seed"])
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    figdir = ROOT / "reports" / "figures" / out.name
    spec, splits = DatasetSpec.from_yaml(), load_splits()
    h, w = PROTOCOL["observation_hw"]
    env_cfg = LiberoEnvConfig(task=PROTOCOL["suite"], observation_height=h, observation_width=w,
                              fps=PROTOCOL["control_hz"], task_ids=[0] if args.smoke else None)

    orient = orientation_check(env_cfg, spec, splits, figdir / "orientation_check.png")
    print("orientation:", json.dumps(orient, indent=1))

    rename = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    inp, outp = smolvla_features(load_robot_config(ROOT / "configs/robots/libero_panda.yaml"), rename)
    ckpt_dir = None if args.checkpoint == "pretrained" else ROOT / args.checkpoint
    loaded = load_policy_for_robot(input_features=inp, output_features=outp, rename_map=rename,
                                   stats=load_train_stats(), device=args.device, checkpoint_dir=ckpt_dir)
    assert loaded.config.n_action_steps == PROTOCOL["n_action_steps"]

    n_eps = 1 if args.smoke else args.episodes_per_task
    envs = make_env(env_cfg, n_envs=1 if args.smoke else PROTOCOL["n_envs"])
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=loaded.config)
    t0 = time.time()
    with torch.no_grad():
        info = eval_policy_all(envs=envs, policy=loaded.policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                               preprocessor=loaded.preprocessor, postprocessor=loaded.postprocessor,
                               n_episodes=n_eps, max_episodes_rendered=10, videos_dir=out / "videos",
                               start_seed=PROTOCOL["start_seed"])
    close_envs(envs)
    result = {
        "label": "measured (closed-loop LIBERO simulation success; NOT real-robot success)",
        "checkpoint": args.checkpoint, "smoke_test": args.smoke,
        "protocol": {**PROTOCOL, "episodes_per_task": n_eps},
        "overall": info.get("overall"),
        "per_group": {k: v for k, v in info.items() if k not in ("overall", "per_task")},
        "per_task": info.get("per_task"),
        "orientation_check": orient,
        "seconds": time.time() - t0,
        "environment": environment_info(),
    }
    name = "rollouts_smoke.json" if args.smoke else "rollouts.json"
    (out / name).write_text(json.dumps(result, indent=1, default=str) + "\n")
    ov = info["overall"]
    print(f"success {ov.get('n_success')}/{ov.get('n_episodes')} ({ov.get('pc_success')}%), 95% CI {ov.get('pc_success_ci95')}")
    print(f"-> {out / name}")


if __name__ == "__main__":
    main()
