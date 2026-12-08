"""Spec 11: the whole RobotBoot pipeline from one command.

  source scripts/env.sh
  python scripts/run_pipeline.py --robot configs/robots/libero_panda.yaml --quick     # ~5 min on an M1
  python scripts/run_pipeline.py --robot configs/robots/libero_panda.yaml --full --dry-run

--quick  SMOKE RUN, not a result. Config -> compatibility check -> load a few episodes -> validate them ->
         reuse the frozen splits -> baseline eval (1 test episode) -> 10-step fine-tune on 2 train episodes ->
         eval of that checkpoint (same episode) -> report. Everything goes to
         outputs/pipeline_quick/<robot>/ (gitignored); real reports and results are never touched. The checkpoint is deleted afterwards
         unless --keep-checkpoint.
--full   Re-runs the Mac-side steps that produced the reported results, from the saved configs, writing to
         the real locations (results/, reports/). Training and rollouts need a GPU / Linux and run on Kaggle
         (kaggle/finetune.sh, kaggle/demo_efficiency.sh); --full prints those steps instead of running them.
         Expect hours (offline test evals take ~26-85 min each on the M1). --dry-run prints the commands only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QUICK = ROOT / "outputs" / "pipeline_quick"
BANNER = "SMOKE RUN — tiny step count and a handful of episodes. These numbers are NOT results."


def step(name: str, log: list[dict]):
    print(f"\n=== {name}", flush=True)
    rec = {"step": name, "t0": time.time()}
    log.append(rec)
    return rec


def quick(robot_path: str, device: str, keep: bool) -> None:
    global QUICK
    QUICK = QUICK / Path(robot_path).stem  # one smoke folder per robot config
    import numpy as np
    import yaml

    from robotboot.data.ingest import DatasetSpec, load_episodes
    from robotboot.data.splits import assert_splits_disjoint, load_splits
    from robotboot.data.stats import load_train_stats
    from robotboot.data.validate import ValidationConfig, build_context, validate_episodes
    from robotboot.embodiment.adapter import smolvla_features
    from robotboot.embodiment.compat import check
    from robotboot.embodiment.facts import dataset_facts_from_config, model_io_from_checkpoint, software_facts
    from robotboot.embodiment.load import load_robot_config
    from robotboot.eval.offline import EvalConfig, evaluate, open_eval_dataset
    from robotboot.model import load_policy_for_robot
    from robotboot.repro import environment_info, set_seed
    from robotboot.train.run import TrainRequest, run_training

    set_seed(0)
    if QUICK.exists():
        shutil.rmtree(QUICK)
    QUICK.mkdir(parents=True)
    log: list[dict] = []
    out: dict = {"label": "SMOKE RUN (not a result)", "robot": robot_path, "device": device}

    s = step("1. robot config + compatibility check", log)
    robot = load_robot_config(ROOT / robot_path)
    rep = check(robot, dataset_facts_from_config(ROOT / "configs" / "dataset.yaml"), model_io_from_checkpoint(), software_facts())
    d = rep.to_dict()
    out["compat"] = {"counts": d["counts"], "verdict": d["verdict"]}
    (QUICK / "compat.json").write_text(json.dumps(d, indent=1))
    print(json.dumps(out["compat"], indent=1))
    s["seconds"] = time.time() - s["t0"]
    if d["verdict"].get("fine_tune_on_this_dataset", "").startswith("BLOCKED"):
        out["stopped"] = "compatibility check blocks fine-tuning on this dataset for this robot"
        (QUICK / "report.json").write_text(json.dumps(out, indent=1))
        print(f"STOP: {out['stopped']} (see {QUICK / 'compat.json'})")
        return

    s = step("2. frozen splits (reused, never regenerated)", log)
    sp = load_splits()
    assert_splits_disjoint(sp)
    train_ids, test_ids = sorted(sp.train)[:2], sorted(sp.test)[:1]
    out["splits"] = {"train": len(sp.train), "val": len(sp.val), "test": len(sp.test),
                     "quick_train_ids": train_ids, "quick_test_ids": test_ids}
    s["seconds"] = time.time() - s["t0"]

    s = step("3. load + validate the quick episodes", log)
    spec = DatasetSpec.from_yaml()
    eps = load_episodes(spec, episodes=train_ids + test_ids)
    cfg = ValidationConfig(spec)
    build_context(eps, cfg, n_random_video=3, seed=0)
    vr = validate_episodes(eps, cfg)
    out["validation"] = {"episodes": len(eps), "errors": sum(1 for i in vr.issues if i.severity == "ERROR"),
                         "warnings": sum(1 for i in vr.issues if i.severity == "WARNING"),
                         "note": "length/duplicate outlier rules use only these few episodes as context"}
    print(out["validation"])
    if out["validation"]["errors"]:
        raise SystemExit("validation found ERRORs in the quick episodes; stopping")
    s["seconds"] = time.time() - s["t0"]

    rename = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    inp, outp = smolvla_features(robot, rename)
    stats = load_train_stats()
    ecfg = EvalConfig(seed=0, device=device)
    ds = open_eval_dataset(spec, test_ids, ecfg.horizon)

    def run_eval(ckpt, tag):
        loaded = load_policy_for_robot(input_features=inp, output_features=outp, rename_map=rename, stats=stats,
                                       device=device, checkpoint_dir=ckpt)
        res = evaluate(loaded, spec, test_ids, ecfg, split="test", splits=sp, stats=stats, ds=ds, progress=False)
        del loaded
        return {"normalized_mae": res.metrics["normalized"]["mae"]["overall_episode_mean"],
                "raw_mae": res.metrics["raw"]["mae"]["overall_episode_mean"],
                "gripper_sign_agreement": res.gripper_sign_agreement, "chunks": int(len(res.arrays["frame"])),
                "label": f"SMOKE ({tag}, {len(test_ids)} test episode)"}

    s = step("4. baseline eval (pretrained, 1 test episode)", log)
    out["baseline_eval"] = run_eval(None, "pretrained")
    print(out["baseline_eval"])
    s["seconds"] = time.time() - s["t0"]

    s = step("5. short fine-tune (10 steps, batch 2, 2 train episodes)", log)
    run_dir = QUICK / "train"
    req = TrainRequest(train_ids=tuple(train_ids), output_dir=str(run_dir), steps=10, batch_size=2, device=device,
                       mixed_precision="no", num_workers=0, log_freq=5, eval_steps=10, save_freq=10, max_eval_samples=8,
                       run_label="pipeline_quick")
    run_training(req)
    ckpt = run_dir / "checkpoints" / "last" / "pretrained_model"
    losses_path = run_dir.parent / "train_robotboot" / "losses.jsonl"
    out["train"] = {"steps": 10, "losses": [json.loads(x) for x in losses_path.read_text().splitlines()] if losses_path.exists() else None}
    s["seconds"] = time.time() - s["t0"]

    s = step("6. fine-tuned eval (same test episode)", log)
    out["finetuned_eval"] = run_eval(ckpt, "10-step fine-tune")
    print(out["finetuned_eval"])
    s["seconds"] = time.time() - s["t0"]

    s = step("7. report", log)
    if not keep:
        shutil.rmtree(run_dir / "checkpoints", ignore_errors=True)
    out["steps"] = [{"step": r["step"], "seconds": round(r.get("seconds", 0.0), 1)} for r in log]
    out["environment"] = environment_info()
    (QUICK / "report.json").write_text(json.dumps(out, indent=1, default=float))
    b, f = out["baseline_eval"], out["finetuned_eval"]
    md = [f"# Pipeline quick run\n\n**{BANNER}**\n", f"Robot `{robot_path}`, device `{device}`.\n",
          "| step | seconds |", "|---|---|", *[f"| {x['step']} | {x['seconds']} |" for x in out["steps"]], "",
          f"Compatibility: {out['compat']['counts']} — {out['compat']['verdict']}", "",
          f"Validation of {out['validation']['episodes']} episodes: {out['validation']['errors']} errors, "
          f"{out['validation']['warnings']} warnings.", "",
          "| model (SMOKE) | normalized MAE | raw MAE | chunks |", "|---|---|---|---|",
          f"| pretrained | {b['normalized_mae']:.3f} | {b['raw_mae']:.3f} | {b['chunks']} |",
          f"| 10-step fine-tune | {f['normalized_mae']:.3f} | {f['raw_mae']:.3f} | {f['chunks']} |", "",
          "The real results are in `reports/baseline_vs_finetuned.md` and `reports/demo_efficiency.md`."]
    (QUICK / "report.md").write_text("\n".join(md) + "\n")
    s["seconds"] = time.time() - s["t0"]
    print(f"\n{BANNER}\n-> {QUICK / 'report.md'}")


def full(robot_path: str, device: str, dry: bool) -> None:
    py = sys.executable
    cmds = [
        [py, "scripts/validate_dataset.py"],  # rewrites splits.json only if identical (test split frozen)
        [py, "scripts/check_compat.py", "--robot", "configs/robots/libero_panda.yaml"],
        [py, "scripts/check_compat.py", "--robot", "configs/robots/so101_follower.yaml"],
        [py, "scripts/eval.py", "--checkpoint", "pretrained", "--split", "test", "--out", "results/baseline", "--device", device],
    ]
    ft = ROOT / "outputs" / "finetune_full" / "best" / "pretrained_model"
    if ft.exists():
        cmds += [[py, "scripts/eval.py", "--checkpoint", str(ft.relative_to(ROOT)), "--split", "test",
                  "--out", "results/finetune_full", "--device", device], [py, "scripts/compare_runs.py"]]
    else:
        print("note: outputs/finetune_full missing; run kaggle/finetune.sh on Kaggle and unzip its result first")
    if any((ROOT / "outputs" / "demo_efficiency").glob("n??_s?")):
        cmds.append(["bash", "scripts/eval_demo_efficiency.sh"])
    cmds += [[py, "scripts/outcome_predictor.py"], [py, "scripts/control_analysis.py"],
             [py, "scripts/build_skill_registry.py"]]
    if ft.exists():
        cmds.append([py, "scripts/run_planner_replay.py", "--device", device])
    print("GPU / Linux steps (run on Kaggle, see kaggle/README.md):\n"
          "  bash kaggle/push_kernel.sh spec06            # fine-tune + select + rollouts (protocol v1)\n"
          "  bash kaggle/push_kernel.sh spec07 'a|b'      # demo-count runs, two per session\n")
    for c in cmds:
        print("$", " ".join(c), flush=True)
        if not dry:
            subprocess.run(c, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="configs/robots/libero_panda.yaml")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--dry-run", action="store_true", help="--full only: print the commands")
    ap.add_argument("--keep-checkpoint", action="store_true", help="--quick only")
    a = ap.parse_args()
    if a.quick:
        quick(a.robot, a.device, a.keep_checkpoint)
    else:
        full(a.robot, a.device, a.dry_run)


if __name__ == "__main__":
    main()
