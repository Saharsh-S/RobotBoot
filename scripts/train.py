"""Fine-tune SmolVLA on our TRAIN episodes with LeRobot's training loop (Spec 06; reused by Spec 07).

  # full run (Kaggle GPU; recipe: docs/training_recipe.md)
  python scripts/train.py --out outputs/train/finetune_full --steps 6000
  # smoke test (Mac)
  python scripts/train.py --out outputs/train/smoke --smoke --device mps

Writes LeRobot's run dir <out>/ (checkpoints/<step>/pretrained_model, train_config.json) and
<out>_robotboot/ (manifest.json with episodes, hashes, versions; losses.jsonl with train/val loss).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.data.splits import load_splits  # noqa: E402
from robotboot.train.run import TrainRequest, run_training  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="LeRobot output dir (must not exist)")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--mixed-precision", default="auto", choices=["auto", "no", "fp16", "bf16"],
                   help="auto = recipe v2: fp16 AMP on CUDA, none elsewhere (MPS smoke tests)")
    p.add_argument("--policy-dtype", default="float32", choices=["native", "float32"],
                   help="recipe v2: float32 (SmolVLA loads in bf16; a T4 has no bf16 tensor cores)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-steps", type=int, default=500)
    p.add_argument("--save-freq", type=int, default=1000)
    p.add_argument("--max-eval-samples", type=int, default=0)
    p.add_argument("--log-freq", type=int, default=50)
    p.add_argument("--episodes-file", default=None,
                   help="JSON list of train episode ids (Spec 07 subsets); default = the whole train split")
    p.add_argument("--stats-source", default="train_split", choices=["train_split", "train_ids"])
    p.add_argument("--label", default="")
    p.add_argument("--smoke", action="store_true",
                   help="20 steps, batch 2, val every 10 steps on 8 samples, no workers")
    p.add_argument("--subset", default=None, metavar="SEED:N",
                   help="Spec 07 subset from experiments/demo_efficiency/subsets.json, e.g. 0:5")
    a = p.parse_args()

    if a.subset and a.episodes_file:
        p.error("use --subset or --episodes-file, not both")
    if a.subset:
        from robotboot.data.subsets import load_subset

        seed, n = (int(x) for x in a.subset.split(":"))
        ids = load_subset(seed, n)
    else:
        ids = json.loads(Path(a.episodes_file).read_text()) if a.episodes_file else load_splits().train
    kw = dict(steps=a.steps, batch_size=a.batch_size, num_workers=a.num_workers, eval_steps=a.eval_steps,
              save_freq=a.save_freq, max_eval_samples=a.max_eval_samples, log_freq=a.log_freq)
    if a.smoke:
        kw = dict(steps=20, batch_size=2, num_workers=0, eval_steps=10, save_freq=10, max_eval_samples=8,
                  log_freq=5)
    mp = a.mixed_precision if a.mixed_precision != "auto" else ("fp16" if a.device == "cuda" else "no")
    req = TrainRequest(train_ids=tuple(sorted(ids)), output_dir=str(ROOT / a.out), seed=a.seed,
                       device=a.device, mixed_precision=mp, policy_dtype=a.policy_dtype,
                       stats_source=a.stats_source,
                       run_label=a.label, **kw)
    out = run_training(req)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
