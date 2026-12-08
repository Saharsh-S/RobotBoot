"""Pick the best-VALIDATION checkpoint of a run and copy it (plus `last`) out for download.

  python scripts/select_checkpoint.py --run /tmp/runs/finetune_full --dest /kaggle/working/finetune_full

Writes <dest>/best/pretrained_model, <dest>/last/pretrained_model, <dest>/selection.json and copies
the run's manifest.json + losses.jsonl. Selection uses validation loss only (never test).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.train.run import best_val_step  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="LeRobot output dir of the run")
    p.add_argument("--dest", required=True)
    a = p.parse_args()
    run, dest = Path(a.run), Path(a.dest)
    side = run.parent / f"{run.name}_robotboot"
    ck = run / "checkpoints"
    saved = sorted(int(d.name) for d in ck.iterdir() if d.is_dir() and d.name.isdigit())
    last = (ck / "last").resolve()
    best, loss = best_val_step(side / "losses.jsonl", saved)
    dest.mkdir(parents=True, exist_ok=True)
    for name, src in (("best", ck / f"{best:06d}"), ("last", last)):
        shutil.copytree(src / "pretrained_model", dest / name / "pretrained_model", dirs_exist_ok=True)
    for f in ("manifest.json", "losses.jsonl"):
        shutil.copy2(side / f, dest / f)
    sel = {"label": "measured", "rule": "lowest validation loss among saved checkpoints",
           "best_step": best, "best_val_loss": loss, "last_step": int(last.name), "saved_steps": saved}
    (dest / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    print(json.dumps(sel))


if __name__ == "__main__":
    main()
