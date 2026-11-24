"""Spec 02 steps 1-2: metadata-only inspection of candidate datasets (no video, no frame data).

Downloads meta/info.json, meta/tasks.parquet and meta/episodes/*.parquet at a pinned revision and
writes reports/dataset_candidates_meta.json.
Usage: python scripts/probe_dataset_candidates.py <repo_id> [<repo_id> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

OUT = Path(__file__).resolve().parents[1] / "reports" / "dataset_candidates_meta.json"
SKIP = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def probe(api: HfApi, repo_id: str) -> dict:
    """Metadata summary for one dataset repo, pinned to its current commit."""
    d = api.dataset_info(repo_id, files_metadata=True)
    if d.gated:
        return {"gated": d.gated, "sha": d.sha, "note": "gated: metadata needs approved access"}

    def get(path: str) -> str:
        return hf_hub_download(repo_id, path, repo_type="dataset", revision=d.sha)

    info = json.loads(Path(get("meta/info.json")).read_text())
    files = [s.rfilename for s in d.siblings]
    rec: dict = {
        "sha": d.sha,
        "created": str(d.created_at)[:10],
        "last_modified": str(d.last_modified)[:10],
        "license": [t.split(":", 1)[1] for t in d.tags if t.startswith("license:")],
        "size_gb": round(sum(s.size or 0 for s in d.siblings) / 1e9, 3),
        "video_gb": round(sum(s.size or 0 for s in d.siblings if s.rfilename.endswith(".mp4")) / 1e9, 3),
        "codebase_version": info.get("codebase_version"),
        "robot_type": info.get("robot_type"),
        "info_total_episodes": info.get("total_episodes"),
        "info_total_frames": info.get("total_frames"),
        "fps": info.get("fps"),
        "info_total_tasks": info.get("total_tasks"),
        "features": {},
        "cameras": {},
    }
    for key, feat in info["features"].items():
        if key in SKIP:
            continue
        names = feat.get("names")
        if isinstance(names, dict):
            names = next(iter(names.values()))
        rec["features"][key] = {"dtype": feat["dtype"], "shape": feat["shape"], "names": names}
        if feat["dtype"] == "video":
            vi = feat.get("info") or {}
            rec["cameras"][key] = {
                "hw": feat["shape"][:2],
                "codec": vi.get("video.codec"),
                "fps": vi.get("video.fps"),
            }
    try:
        tasks = pd.read_parquet(get("meta/tasks.parquet"))
        rec["tasks"] = [str(t) for t in (tasks["task"] if "task" in tasks.columns else tasks.index)]
    except Exception as e:  # report, don't hide
        rec["tasks_error"] = f"{type(e).__name__}: {e}"[:200]
    ep_files = sorted(f for f in files if f.startswith("meta/episodes/") and f.endswith(".parquet"))
    if ep_files:
        ep = pd.concat([pd.read_parquet(get(f)) for f in ep_files])
        lengths = ep["length"]
        rec["episodes_meta"] = {
            "rows": len(ep),
            "unique_episode_index": int(ep["episode_index"].nunique()),
            "duplicated_index_rows": int(ep["episode_index"].duplicated().sum()),
            "length_frames": {
                "min": int(lengths.min()),
                "median": float(lengths.median()),
                "max": int(lengths.max()),
            },
        }
    return rec


def main() -> None:
    api = HfApi()
    out = {}
    for rid in sys.argv[1:]:
        try:
            out[rid] = probe(api, rid)
        except Exception as e:
            out[rid] = {"error": f"{type(e).__name__}: {e}"[:300]}
        print(rid, json.dumps({k: v for k, v in out[rid].items() if k not in ("features", "tasks")})[:400])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"-> wrote {OUT}")


if __name__ == "__main__":
    main()
