"""Spec 08: state-level outcome predictor (forward dynamics) and residual-based anomaly detection.

  source scripts/env.sh && python scripts/outcome_predictor.py
-> results/outcome_predictor/{metrics.json, linear_h*.npz, mlp_h*.pt, mlp_h*_log.json}
   reports/figures/outcome_predictor/*.png

Data: TRAIN episodes fit the models, VALIDATION picks history / MLP epoch / detection threshold,
TEST is used once for the final numbers. Corruptions are synthetic (robotboot/dynamics/anomalies.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.data.ingest import DatasetSpec, load_episodes  # noqa: E402
from robotboot.data.splits import SPLITS_PATH, assert_no_leakage, assert_splits_disjoint, load_splits  # noqa: E402
from robotboot.dynamics.anomalies import KINDS, inject  # noqa: E402
from robotboot.dynamics.data import Normalizer, build_transitions, episode_transitions  # noqa: E402
from robotboot.dynamics.detect import (auroc, best_f1_threshold, precision_recall, residual_scale,  # noqa: E402
                                       scores, window_max)
from robotboot.dynamics.models import MLP, LinearLS, MLPConfig, ZeroChange  # noqa: E402
from robotboot.repro import environment_info, set_seed  # noqa: E402

OUT = ROOT / "results" / "outcome_predictor"
FIG = ROOT / "reports" / "figures" / "outcome_predictor"
DIMS = ["x", "y", "z", "aa_x", "aa_y", "aa_z", "finger_l", "finger_r"]
COLORS = {"zero_change": "#8a8984", "linear": "#2a78d6", "mlp": "#d9711c"}
plt.rcParams.update({"axes.grid": True, "grid.color": "#e4e3df", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 8, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb"})
VAL_ANOMALY_SEED, TEST_ANOMALY_SEED = 1, 0


def mae(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(pred - gt).mean(0)


def corrupted_set(episodes, seed: int, s_std, a_std) -> list[dict]:
    """One corrupted copy per (episode, kind, magnitude)."""
    out = []
    for ki, (kind, mags) in enumerate(KINDS.items()):
        for mi, m in enumerate(mags):
            for e in episodes:
                rng = np.random.default_rng([seed, e.episode_index, ki, mi])
                c = inject(e.state, e.action, kind, m, rng, s_std, a_std)
                out.append({"episode": e.episode_index, "kind": kind, "magnitude": m, "info": c.info,
                            "tr": episode_transitions(c.state, c.action, e.episode_index),
                            "label": c.transition_labels()})
    return out


def fig_pred_vs_actual(models: dict, test_eps, norm, out: Path) -> list[int]:
    picks = [test_eps[0], test_eps[len(test_eps) // 2]]
    fig, axes = plt.subplots(len(picks), 8, figsize=(16, 4.2), sharex="row")
    for r, e in enumerate(picks):
        tr = episode_transitions(e.state, e.action, e.episode_index)
        for d in range(8):
            ax = axes[r, d]
            ax.plot(tr.t, tr.ds[:, d], color="#1f1e1c", lw=1.2, label="actual Δs")
            for name in ("linear", "mlp"):
                ax.plot(tr.t, models[name].predict(tr)[:, d], color=COLORS[name], lw=0.9, label=name)
            ax.set_title(f"ep {e.episode_index}  Δ{DIMS[d]}", fontsize=7)
            if r == len(picks) - 1:
                ax.set_xlabel("step t")
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.suptitle("Predicted vs actual Δs on two TEST episodes (zero-change predicts 0 everywhere)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return [e.episode_index for e in picks]


def roc_points(score, label, n=200):
    th = np.quantile(score, np.linspace(0, 1, n))[::-1]
    P, N = label.sum(), (~label).sum()
    return [float(((score > t) & ~label).sum() / N) for t in th], [float(((score > t) & label).sum() / P) for t in th]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-epochs", type=int, default=MLPConfig.max_epochs)
    args = ap.parse_args()
    t0 = time.time()
    set_seed(0)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    spec, sp = DatasetSpec.from_yaml(), load_splits()
    assert_splits_disjoint(sp)
    assert_no_leakage(sp.train, sp.test)
    assert_no_leakage(sp.val, sp.test)
    eps = {k: load_episodes(spec, episodes=sorted(getattr(sp, k))) for k in ("train", "val", "test")}
    for k, v in eps.items():
        if sorted(e.episode_index for e in v) != sorted(getattr(sp, k)):
            raise RuntimeError(f"loaded {k} episodes differ from splits.json")
    tr = {k: build_transitions(v) for k, v in eps.items()}
    norm = Normalizer.fit(tr["train"])
    print({k: len(v) for k, v in tr.items()}, "transitions")

    # ---- models: history chosen on VALIDATION normalized MSE --------------------------------------
    cfg = MLPConfig(max_epochs=args.max_epochs)
    candidates = {"zero_change": [ZeroChange()],
                  "linear": [LinearLS(norm, h).fit(tr["train"]) for h in (0, 1)],
                  "mlp": [MLP(norm, h, cfg).fit(tr["train"], tr["val"]) for h in (0, 1)]}

    def nmse(m, split):
        return float((((m.predict(tr[split]) - tr[split].ds) / norm.ds_std) ** 2).mean())

    variants, models = {}, {}
    for name, ms in candidates.items():
        for m in ms:
            variants[f"{name}_h{m.history}"] = {
                "model": name, "history": m.history,
                **{f"{s}_nmse": nmse(m, s) for s in ("train", "val", "test")},
                "test_mae_raw": mae(m.predict(tr["test"]), tr["test"].ds).tolist()}
        models[name] = min(ms, key=lambda m: nmse(m, "val"))
    for name, m in models.items():
        print(name, "history", m.history, "val nmse", round(nmse(m, "val"), 4), "test nmse", round(nmse(m, "test"), 4))

    for m in candidates["linear"]:
        np.savez(OUT / f"linear_h{m.history}.npz", W=m.W)
    for m in candidates["mlp"]:
        torch.save(m.net.state_dict(), OUT / f"mlp_h{m.history}.pt")
        (OUT / f"mlp_h{m.history}_log.json").write_text(json.dumps({**m.describe(), "log": m.log}, indent=1))

    accuracy = {name: {"history": m.history,
                       "test_mae_raw": mae(m.predict(tr["test"]), tr["test"].ds).tolist(),
                       "test_mae_norm": mae(m.predict(tr["test"]) / norm.ds_std, tr["test"].ds / norm.ds_std).tolist(),
                       "test_nmse": nmse(m, "test")} for name, m in models.items()}
    picked = fig_pred_vs_actual(models, eps["test"], norm, FIG / "pred_vs_actual.png")

    # per-dim accuracy figure
    fig, ax = plt.subplots(figsize=(7, 3))
    w = 0.27
    for i, name in enumerate(models):
        ax.bar(np.arange(8) + (i - 1) * w, accuracy[name]["test_mae_norm"], w, color=COLORS[name],
               label=f"{name} (h={models[name].history})")
    ax.set_xticks(range(8), [f"Δ{d}" for d in DIMS])
    ax.set_ylabel("test MAE of Δs (units of train Δs std)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "accuracy_per_dim.png", dpi=130)
    plt.close(fig)

    # ---- anomaly detection ------------------------------------------------------------------------
    s_std, a_std = tr["train"].s.std(0), tr["train"].a.std(0)
    scale = {n: residual_scale(m.predict(tr["train"]) - tr["train"].ds) for n, m in models.items()}

    def score_of(name, t):
        return scores(models[name].predict(t) - t.ds, scale[name])

    sets = {"val": corrupted_set(eps["val"], VAL_ANOMALY_SEED, s_std, a_std),
            "test": corrupted_set(eps["test"], TEST_ANOMALY_SEED, s_std, a_std)}
    clean = {k: [episode_transitions(e.state, e.action, e.episode_index) for e in eps[k]] for k in ("val", "test")}

    detection: dict = {}
    for name in models:
        sc = {k: [score_of(name, c["tr"]) for c in sets[k]] for k in sets}
        clean_sc = {k: [score_of(name, t) for t in clean[k]] for k in clean}
        th = best_f1_threshold(np.concatenate(sc["val"]), np.concatenate([c["label"] for c in sets["val"]]))
        # second operating point: 1% false alarms on CLEAN validation steps (usable as a runtime bound)
        th1 = float(np.quantile(np.concatenate(clean_sc["val"]), 0.99))
        d = {"threshold_from_val": th, "threshold_fa1_from_val": th1, "per_condition": [], "per_kind": {}}
        clean_test = np.concatenate(clean_sc["test"])
        d["clean_test_false_alarm_rate"] = float((clean_test > th).mean())
        d["clean_test_false_alarm_rate_fa1"] = float((clean_test > th1).mean())
        for kind, mags in KINDS.items():
            kind_s, kind_l = [], []
            for m in mags:
                idx = [i for i, c in enumerate(sets["test"]) if c["kind"] == kind and c["magnitude"] == m]
                s = np.concatenate([sc["test"][i] for i in idx])
                lab = np.concatenate([sets["test"][i]["label"] for i in idx])
                ep_pos = [window_max(sc["test"][i]) for i in idx]
                ep_neg = [window_max(x) for x in clean_sc["test"]]
                row = {"kind": kind, "magnitude": m, "n_copies": len(idx), "n_pos": int(lab.sum()),
                       "n_neg": int((~lab).sum()), "auroc_step": auroc(s, lab),
                       "auroc_episode": auroc(np.r_[ep_pos, ep_neg], np.r_[np.ones(len(ep_pos), bool), np.zeros(len(ep_neg), bool)]),
                       **{f"test_{k}": v for k, v in precision_recall(s, lab, th).items()},
                       **{f"fa1_{k}": v for k, v in precision_recall(s, lab, th1).items()}}
                if kind in ("frozen_state", "offset_step"):  # where it fails: by corrupted dim
                    by_dim = {}
                    for dd in range(8):
                        j = [i for i in idx if sets["test"][i]["info"]["dim"] == dd]
                        if j:
                            by_dim[DIMS[dd]] = {"n": len(j), "auroc_step": auroc(
                                np.concatenate([sc["test"][i] for i in j]),
                                np.concatenate([sets["test"][i]["label"] for i in j]))}
                    row["by_dim"] = by_dim
                d["per_condition"].append(row)
                kind_s.append(s)
                kind_l.append(lab)
            s, lab = np.concatenate(kind_s), np.concatenate(kind_l)
            d["per_kind"][kind] = {"auroc_step": auroc(s, lab), **precision_recall(s, lab, th),
                                   "fa1": precision_recall(s, lab, th1)}
        all_s = np.concatenate(sc["test"])
        all_l = np.concatenate([c["label"] for c in sets["test"]])
        d["pooled_test"] = {"auroc_step": auroc(all_s, all_l), **precision_recall(all_s, all_l, th),
                            "fa1": precision_recall(all_s, all_l, th1)}
        d["_roc"] = {kind: roc_points(
            np.concatenate([sc["test"][i] for i, c in enumerate(sets["test"]) if c["kind"] == kind]),
            np.concatenate([c["label"] for c in sets["test"] if c["kind"] == kind])) for kind in KINDS}
        detection[name] = d
        print(name, "pooled test AUROC", round(d["pooled_test"]["auroc_step"], 3),
              "P/R", round(d["pooled_test"]["precision"], 3), round(d["pooled_test"]["recall"], 3))

    # ROC figure per kind
    fig, axes = plt.subplots(1, len(KINDS), figsize=(16, 3.3))
    for ax, kind in zip(axes, KINDS):
        for name in models:
            fpr, tpr = detection[name]["_roc"][kind]
            ax.plot(fpr, tpr, color=COLORS[name], lw=1.4,
                    label=f"{name} AUROC {detection[name]['per_kind'][kind]['auroc_step']:.2f}")
        ax.plot([0, 1], [0, 1], color="#c3c2bd", lw=0.8, ls="--")
        ax.set_title(f"{kind} (all magnitudes)", fontsize=8)
        ax.set_xlabel("false positive rate (steps)")
        ax.legend(frameon=False, fontsize=6, loc="lower right")
    axes[0].set_ylabel("true positive rate (steps)")
    fig.tight_layout()
    fig.savefig(FIG / "roc_per_kind.png", dpi=130)
    plt.close(fig)

    # AUROC vs magnitude
    fig, axes = plt.subplots(1, len(KINDS), figsize=(16, 3.0), sharey=True)
    for ax, kind in zip(axes, KINDS):
        for name in models:
            rows = [r for r in detection[name]["per_condition"] if r["kind"] == kind]
            ax.plot([str(r["magnitude"]) for r in rows], [r["auroc_step"] for r in rows], marker="o",
                    color=COLORS[name], label=name)
        ax.axhline(0.5, color="#c3c2bd", ls="--", lw=0.8)
        ax.set_title(kind, fontsize=8)
        ax.set_xlabel("magnitude (see KINDS)")
    axes[0].set_ylabel("step-level AUROC (test)")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "auroc_vs_magnitude.png", dpi=130)
    plt.close(fig)

    for d in detection.values():
        d.pop("_roc")
    doc = {
        "label": "measured", "spec": "08", "metrics_note": "offline, synthetic corruptions; not real failure detection",
        "splits_sha256": hashlib.sha256(SPLITS_PATH.read_bytes()).hexdigest(), "dataset_revision": spec.revision,
        "n_transitions": {k: len(v) for k, v in tr.items()},
        "n_episodes": {k: len(v) for k, v in eps.items()},
        "state_dims": DIMS, "normalizer": norm.to_dict(),
        "mlp_config": candidates["mlp"][0].describe()["config"],
        "mlp_runs": {f"h{m.history}": {k: v for k, v in m.describe().items() if k != "config"} for m in candidates["mlp"]},
        "variants": variants, "selected": {n: m.history for n, m in models.items()},
        "residual_scale_train": {n: v.tolist() for n, v in scale.items()},
        "accuracy": accuracy, "plotted_test_episodes": picked,
        "corruptions": {k: list(v) for k, v in KINDS.items()},
        "anomaly_seeds": {"val": VAL_ANOMALY_SEED, "test": TEST_ANOMALY_SEED},
        "detection": detection, "environment": environment_info(), "wall_seconds": round(time.time() - t0, 1),
    }
    (OUT / "metrics.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", OUT / "metrics.json", "in", doc["wall_seconds"], "s")


if __name__ == "__main__":
    main()
