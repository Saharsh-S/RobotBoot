"""RobotBoot dashboard (Spec 10). Read-only window onto saved artifacts.

  source scripts/env.sh && streamlit run app/main.py

Every number shown comes from a file under results/, reports/, experiments/ or configs/; its path
is printed under it. Missing artifacts show "Not yet run - produced by Spec XX". The app never trains,
evaluates or edits results. (The validation drill-down reads raw episode data from the pinned dataset
on request; it shows recorded values, not results.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.artifacts import Missing, load, markdown_section  # noqa: E402

st.set_page_config(page_title="RobotBoot", layout="wide")
MEASURED = ":green-background[measured]"
STATE_NAMES = ["x", "y", "z", "aa_x", "aa_y", "aa_z", "finger_l", "finger_r"]
ACTION_NAMES = ["Δx", "Δy", "Δz", "Δrx", "Δry", "Δrz", "gripper"]


@st.cache_data(show_spinner=False)
def get(key: str):
    return load(key)


def need(key: str):
    """Return the data, or render the 'not yet run' notice and return None."""
    r = get(key)
    if isinstance(r, Missing):
        st.info(r.message())
        return None
    return r.data


def src(*keys: str) -> None:
    paths = [get(k).path for k in keys]
    st.caption("Source: " + ", ".join(f"`{p}`" for p in paths))


def image(key: str, caption: str | None = None) -> None:
    d = need(key)
    if d is not None:
        st.image(d, caption=caption, width="stretch")
        src(key)


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


# ---------------------------------------------------------------------------------------------------
def page_overview() -> None:
    st.title("RobotBoot")
    st.markdown("Onboarding a new robot onto a pretrained robot foundation model: validate the "
                "demonstration data, check data / robot / model compatibility, post-train SmolVLA, evaluate "
                "against the pretrained baseline, and measure **how many demonstrations adaptation needs**.")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style=rounded, fontsize=10];
 data [label="LIBERO-Object demos\\n(video, state, action, language)"]; val [label="Ingest + validate\\n18 rules, frozen split"];
 comp [label="Robot config +\\ncompatibility check"]; base [label="Baseline eval\\n(pretrained SmolVLA)"];
 ft [label="Fine-tune\\n(Kaggle T4)"]; ev [label="Offline eval +\\nsim rollouts"]; exp [label="Demo-count\\nexperiment"];
 ext [label="Extensions: outcome predictor,\\ncontrol layer, planner"];
 data -> val -> comp -> base -> ft -> ev -> exp; ev -> ext; }""")
    md = need("status")
    if md:
        sec = markdown_section(md, "1. Spec progress")
        st.subheader("Project status")
        st.markdown(sec or "(section not found)")
        src("status")
        nd = markdown_section(md, "7. Not yet demonstrated")
        if nd:
            st.subheader("Not yet demonstrated")
            st.markdown(nd)


def page_compat() -> None:
    st.header("Robot config & compatibility")
    robot = st.selectbox("Robot config", ["libero_panda", "so101_follower"],
                         format_func=lambda r: {"libero_panda": "Robot A: LIBERO Franka Panda (the dataset's robot)",
                                                "so101_follower": "Robot B: SO-101 follower (SmolVLA's pretraining family)"}[r])
    c = need(f"compat_{robot}")
    if c is None:
        return
    cols = st.columns(4)
    for col, k in zip(cols, ["PASS", "NEEDS_MAPPING", "UNKNOWN", "FAIL"]):
        col.metric(k, c["counts"].get(k, 0))
    st.markdown(f"Dataset `{c['dataset']}`, model `{c['model']}`. {MEASURED}")
    st.subheader("Verdict per use case")
    for use, v in c["verdict"].items():
        (st.error if v.startswith("BLOCKED") else st.warning if "REVIEW" in v else st.success)(f"**{use}**: {v}")
    df = pd.DataFrame([{"id": x["check_id"], "level": x["level"], "check": x["name"], "status": x["status"],
                        "evidence": "; ".join(map(str, x["evidence"])) if isinstance(x["evidence"], list) else str(x["evidence"]),
                        "action": x["action"]} for x in c["checks"]])
    failed = df[df.status == "FAIL"]
    if len(failed):
        st.error(f"{len(failed)} failed check(s): " + ", ".join(failed.id))
    show = st.multiselect("Show statuses", ["FAIL", "NEEDS_MAPPING", "UNKNOWN", "PASS"], default=["FAIL", "NEEDS_MAPPING", "UNKNOWN", "PASS"])
    st.dataframe(df[df.status.isin(show)], hide_index=True, width="stretch")
    src(f"compat_{robot}")
    with st.expander("Robot config (values with provenance)"):
        cfg = need("robot_libero" if robot == "libero_panda" else "robot_so101")
        if cfg:
            st.json(cfg, expanded=False)


def page_dataset() -> None:
    st.header("Dataset")
    d, cfg = need("dataset_inspection"), need("dataset_cfg")
    if d is None or cfg is None:
        return
    c = st.columns(5)
    c[0].metric("Episodes", d["episodes_loaded"])
    c[1].metric("Frames", f"{d['frames']:,}")
    c[2].metric("Tasks", len(d["tasks"]))
    c[3].metric("State / action dims", f"{d['state']['dim']} / {d['action']['dim']}")
    c[4].metric("Control rate", "20 Hz", help="1 frame = 1 LIBERO control step (Spec 04); metadata says fps 10")
    st.markdown(f"`{cfg['repo_id']}` @ `{cfg['revision'][:8]}`, suite **{cfg['suite']}**, episodes "
                f"{cfg['episodes']['first']}–{cfg['episodes']['last']}. Labeled fps in metadata: {d['fps']} "
                "(converter artifact; see Spec 04). " + MEASURED)
    st.dataframe(pd.DataFrame([{"task_index": k, "instruction": v["text"], "episodes": v["episodes"]} for k, v in d["tasks"].items()]),
                 hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame([{"camera": k, **v} for k, v in d["cameras"].items()]), hide_index=True)
    a, b = st.columns(2)
    a.markdown("**State per dim**")
    a.dataframe(pd.DataFrame(d["state"]["per_dim"])[["name", "min", "max", "mean", "std", "nan"]], hide_index=True)
    b.markdown("**Action per dim**")
    b.dataframe(pd.DataFrame(d["action"]["per_dim"])[["name", "min", "max", "mean", "std", "nan"]], hide_index=True)
    st.caption(f"Episode length (frames): min {d['episode_length_frames']['min']}, median {d['episode_length_frames']['median']}, "
               f"max {d['episode_length_frames']['max']}")
    src("dataset_inspection", "dataset_cfg")


@st.cache_resource(show_spinner="Loading episode from the pinned dataset…")
def _episode(ep: int):
    from robotboot.data.ingest import DatasetSpec, load_episodes
    return load_episodes(DatasetSpec.from_yaml(), episodes=[ep])[0]


def page_validation() -> None:
    st.header("Validation")
    v = need("validation")
    if v is None:
        return
    c = st.columns(4)
    c[0].metric("Episodes checked", v["dataset"]["n_episodes"])
    c[1].metric("Valid (no ERROR)", v["valid_episodes"])
    c[2].metric("Invalid (ERROR → excluded)", v["invalid_episodes"])
    c[3].metric("Warnings only", v["episodes_with_warnings_only"])
    if v["invalid_episodes"]:
        st.error(f"{v['invalid_episodes']} episode(s) have ERRORs and are excluded from every split.")
    rules = pd.DataFrame([{"rule": r, "severity": v["rule_descriptions"][r][0], "description": v["rule_descriptions"][r][1],
                           "episodes": cnt["episodes"], "issues": cnt["issues"]} for r, cnt in v["counts_by_rule"].items()])
    st.subheader("Issues per rule")
    st.dataframe(rules, hide_index=True, width="stretch")
    st.caption("Splits: " + ", ".join(f"{k} {v['splits'][k]}" for k in ("train", "val", "test", "excluded")) +
               f"; max demos per task in train: {v['splits']['max_train_demos_per_task']}. " + MEASURED)
    src("validation")
    a, b = st.columns(2)
    with a:
        image("fig_sync", "Video sync offsets (all frames)")
    with b:
        image("fig_issues", "Issues per rule")

    st.subheader("Per-episode drill-down")
    eps = list(range(v["dataset"]["episodes"][0], v["dataset"]["episodes"][1] + 1))
    flagged = sorted(int(k) for k in v["issues_per_episode"])
    only = st.toggle("Only episodes with issues", value=True)
    ep = st.selectbox("Episode", flagged if only else eps)
    issues = v["issues_per_episode"].get(str(ep), [])
    if issues:
        st.warning(f"{len(issues)} issue(s) for episode {ep}")
        st.dataframe(pd.DataFrame(issues), hide_index=True, width="stretch")
    else:
        st.success(f"Episode {ep}: no issues.")
    if st.button("Load trajectories and frames for this episode (reads the pinned dataset)"):
        e = _episode(int(ep))
        st.markdown(f"**{e.task}**, {e.n_frames} frames")
        s1, s2 = st.columns(2)
        s1.line_chart(pd.DataFrame(e.state[:, :3], columns=STATE_NAMES[:3]), x_label="frame (20 Hz step)", y_label="eef position (m)")
        s2.line_chart(pd.DataFrame(e.action, columns=ACTION_NAMES), x_label="frame (20 Hz step)", y_label="action (normalized)")
        pos = [int(round(x)) for x in pd.Series(range(6)) * (e.n_frames - 1) / 5]
        for cam in e.cameras:
            imgs = e.frames(cam, pos)
            st.image([im.transpose(1, 2, 0) for im in imgs], caption=[f"{cam.split('.')[-1]} frame {p}" for p in pos], width=150)
        st.caption("Raw recorded data from `configs/dataset.yaml`'s pinned revision (not a result).")


def page_adaptation() -> None:
    st.header("Model adaptation (fine-tuning)")
    plan, sel, losses, man = need("plan"), need("selection"), need("losses"), need("manifest")
    if plan and man:
        req = man["request"]
        c = st.columns(6)
        c[0].metric("Steps", plan["steps"])
        c[1].metric("Batch size", req["batch_size"])
        c[2].metric("Epochs (equivalent)", f"{man['epochs_equivalent']:.2f}")
        c[3].metric("Seconds / step (T4)", f"{plan['seconds_per_step_batch32']:.2f}")
        if sel:
            c[4].metric("Selected step (best val)", sel["best_step"])
            c[5].metric("Val loss at selected step", f"{sel['best_val_loss']:.3f}")
        st.caption(f"Recipe v{man['recipe_version']}, {man['n_train_episodes']} train episodes, precision "
                   f"{req['policy_dtype']} + {req['mixed_precision']} AMP. Selection rule: "
                   + (sel["rule"] if sel else "n/a") + ". " + MEASURED)
        src("plan", "manifest", "selection")
    if losses:
        df = pd.DataFrame(losses)
        wide = df.pivot_table(index="step", columns="kind", values="loss")
        st.line_chart(wide, x_label="training step", y_label="flow-matching loss")
        st.caption("Train loss = window mean; val loss = all 30 validation episodes every 500 steps.")
        src("losses")
    if man:
        with st.expander("Run manifest (config, versions, hardware)"):
            st.json(man, expanded=False)
    rec = need("recipe")
    if rec:
        with st.expander("Training recipe (docs/training_recipe.md)"):
            st.markdown(rec)


def page_evaluation() -> None:
    st.header("Evaluation: pretrained baseline vs fine-tuned")
    st.caption("Offline action error on 50 held-out TEST episodes is NOT task success. Success comes only from "
               "LIBERO simulation rollouts (below). Nothing here is real-robot success.")
    b, f, cmp_ = need("baseline_metrics"), need("finetuned_metrics"), need("comparison")
    if b is None or f is None:
        return
    rows = []
    for name, m in (("pretrained", b), ("fine-tuned (step 2,000)", f)):
        rows.append({"model": name, "normalized MAE": m["summary_episode_mean"]["normalized"]["mae"],
                     "raw MAE": m["summary_episode_mean"]["raw"]["mae"], "normalized MSE": m["summary_episode_mean"]["normalized"]["mse"],
                     "gripper sign agreement": m["gripper_sign_agreement"],
                     "latency p50 (s/chunk, MPS)": m["latency_per_chunk"]["p50_s"]})
    rows.append({"model": "reference: constant train-mean action",
                 "normalized MAE": b["reference_constant_mean"]["summary_episode_mean"]["normalized"]["mae"],
                 "raw MAE": b["reference_constant_mean"]["summary_episode_mean"]["raw"]["mae"],
                 "normalized MSE": b["reference_constant_mean"]["summary_episode_mean"]["normalized"]["mse"],
                 "gripper sign agreement": b["reference_constant_mean"]["gripper_sign_agreement"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if cmp_:
        p = cmp_["paired_normalized_mae"]
        st.markdown(f"Paired difference (fine-tuned − pretrained), normalized MAE: **{p['mean_delta']:+.3f}**, 95 % CI "
                    f"[{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}], better in {p['n_improved']}/{p['n_episodes']} episodes → "
                    f"**{p['verdict']}** (rule: {cmp_['rule']}). " + MEASURED)
    src("baseline_metrics", "finetuned_metrics", "comparison")
    a, c = st.columns(2)
    pd_dim = pd.DataFrame({"pretrained": b["metrics"]["normalized"]["mae"]["per_dim_episode_mean"],
                           "fine-tuned": f["metrics"]["normalized"]["mae"]["per_dim_episode_mean"]}, index=ACTION_NAMES)
    a.bar_chart(pd_dim, stack=False, x_label="action dim", y_label="normalized MAE (test)")
    pd_pos = pd.DataFrame({"pretrained": b["metrics"]["normalized"]["mae"]["per_position_pooled"],
                           "fine-tuned": f["metrics"]["normalized"]["mae"]["per_position_pooled"]})
    c.line_chart(pd_pos, x_label="position in the 50-step chunk", y_label="normalized MAE (test)")

    st.subheader("LIBERO simulation rollouts (protocol v1, 10 tasks × 10 episodes)")
    rb, rf = need("baseline_rollouts"), need("finetuned_rollouts")
    if rb and rf:
        c = st.columns(2)
        for col, name, r in ((c[0], "pretrained", rb), (c[1], "fine-tuned", rf)):
            o = r["overall"]
            col.metric(f"{name}: success", f"{o['n_success']}/{o['n_episodes']}",
                       help=f"95 % CI {o['pc_success_ci95'][0]:.1f}–{o['pc_success_ci95'][1]:.1f} %")
        per = pd.DataFrame({"task": [t["task_id"] for t in rf["per_task"]],
                            "pretrained": [t["n_success"] for t in rb["per_task"]],
                            "fine-tuned": [t["n_success"] for t in rf["per_task"]]}).set_index("task")
        st.bar_chart(per, stack=False, x_label="LIBERO-Object task id", y_label="successes out of 10")
        src("baseline_rollouts", "finetuned_rollouts")


def page_demo_efficiency() -> None:
    st.header("Demo efficiency: how many demonstrations does adaptation need?")
    cfg = need("de_config")
    if cfg:
        st.markdown(f"Pre-registered: N = {cfg['conditions']['demos_per_task']} demos per task, chains "
                    f"{cfg['seeds']['chains']}, recipe v{cfg['recipe']['recipe_version']}, best-val checkpoint, "
                    "same steps for every N (fixed compute budget).")
        src("de_config")
    summ = need("de_summary")
    if summ is not None:
        st.subheader("Per condition (mean / min / max over chains)")
        st.dataframe(pd.DataFrame(summ), hide_index=True, width="stretch")
        src("de_summary")
    for k, cap in (("fig_de_mae", "N vs test normalized MAE"), ("fig_de_success", "N vs LIBERO success rate"),
                   ("fig_de_gap", "N vs overfitting gap"), ("fig_de_wall", "N vs training wall time"),
                   ("fig_de_dims", "Per-dim error vs N"), ("fig_de_val", "Validation loss vs step, every run")):
        if not isinstance(get(k), Missing):
            image(k, cap)
    rows = need("de_results")
    if rows is not None:
        with st.expander("All runs (results.csv)"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    rep = need("de_report")
    if rep:
        f = markdown_section(rep, "Interpretation") or markdown_section(rep, "Findings") or markdown_section(rep, "Analysis") or markdown_section(rep, "Results")
        if f:
            st.subheader("Written findings (from the report)")
            st.markdown(f)
        src("de_report")


def page_extensions() -> None:
    st.header("Extensions")
    t1, t2, t3 = st.tabs(["Outcome predictor (Spec 08)", "Control layer (Spec 08B)", "Planner trace (Spec 09)"])
    with t1:
        m = need("op_metrics")
        if m:
            st.caption("Synthetic corruptions, offline: a component evaluation, not real failure detection.")
            acc = pd.DataFrame([{"model": n, "history": a["history"], "test Δs nMSE": a["test_nmse"]} for n, a in m["accuracy"].items()])
            st.dataframe(acc, hide_index=True)
            det = pd.DataFrame([{"model": n, "corruption": r["kind"], "magnitude": r["magnitude"], "step AUROC": r["auroc_step"],
                                 "episode AUROC": r["auroc_episode"]} for n, d in m["detection"].items() for r in d["per_condition"]])
            st.dataframe(det.pivot_table(index=["corruption", "magnitude"], columns="model", values="step AUROC"), width="stretch")
            st.caption("Step-level AUROC on TEST (0.5 = chance).")
            src("op_metrics")
            image("fig_op_auroc")
    with t2:
        m = need("control_metrics")
        if m:
            t = m["timing"]["per_model"]["finetuned"]
            c = st.columns(3)
            c[0].metric("Inference p95 (M1, s/chunk)", f"{t['p95_s']:.3f}")
            c[1].metric("= control periods", f"{t['p95_over_T']:.1f}")
            c[2].metric("Min n_action_steps for async", t["min_n_async_feasible_p95"])
            v = m["results"]["finetuned"]["variants"]
            st.dataframe(pd.DataFrame([{"variant": k, "tracking MAE": x["tracking_mae_motion"], "smoothness": x["smoothness_motion"],
                                        "lag (steps)": x["lag_steps_median"],
                                        "episodes worse than clamp+rate": x["episodes_tracking_worse_than_clamp_rate"]}
                                       for k, x in v.items()]), hide_index=True, width="stretch")
            st.caption("Fine-tuned TEST predictions replayed open-loop; not closed-loop control.")
            src("control_metrics")
            image("fig_control")
    with t3:
        tr = need("planner_trace")
        if tr:
            st.caption("Replay on recorded TEST observations: data flow and contracts only, no task completion.")
            reqs = [r["request"] for r in tr if r["kind"] == "request"]
            i = st.selectbox("Request", range(len(reqs)), format_func=lambda j: f"{j + 1}. {reqs[j]}")
            starts = [k for k, r in enumerate(tr) if r["kind"] == "request"] + [len(tr)]
            for r in tr[starts[i]:starts[i + 1]]:
                k = r["kind"]
                if k == "plan":
                    (st.success if r["ok"] else st.error)(f"Planner {r['planner']}: {'valid plan' if r['ok'] else r['error']}")
                    for a in r.get("attempts") or []:
                        st.code(f"attempt {a['attempt']}: {a['raw']}\n→ {a['error'] or 'valid'}", language="text")
                elif k == "subtask_start":
                    st.markdown(f"**Subtask {r['index']}**: `{r['subtask']['instruction']}` — replay episode {r['replay_episode']}")
                elif k in ("precondition", "postcondition"):
                    st.dataframe(pd.DataFrame(r["results"]), hide_index=True, width="stretch")
                elif k == "policy_call":
                    st.text(f"frame {r['frame']}: inputs {r['input']} → chunk {r['output']['shape']}, "
                            f"gripper mean {r['output']['gripper_mean']:+.2f}, MAE vs recorded {r['mae_vs_recorded_actions']:.3f}")
                elif k == "predictor":
                    st.text(f"outcome predictor: {len(r['flagged_steps'])}/{r['n_steps']} steps flagged (threshold {r['threshold']:.2f})")
                elif k == "subtask_end":
                    st.markdown(f"**Status: {r['status']}**")
            src("planner_trace")


def page_export() -> None:
    st.header("Export")
    st.markdown("Download the reports and configs behind this dashboard.")
    from app.artifacts import REGISTRY
    for k, a in REGISTRY.items():
        if a.kind in ("md", "yaml", "json", "csv", "jsonl") and (ROOT / a.path).exists():
            st.download_button(f"{a.path}", (ROOT / a.path).read_bytes(), file_name=Path(a.path).name, key=f"dl_{k}")


PAGES = {"Overview": page_overview, "Robot & compatibility": page_compat, "Dataset": page_dataset,
         "Validation": page_validation, "Model adaptation": page_adaptation, "Evaluation": page_evaluation,
         "Demo efficiency": page_demo_efficiency, "Extensions": page_extensions, "Export": page_export}
choice = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Every number is read from a saved artifact; its path is shown below it. "
                   "Missing artifacts say which spec produces them.")
PAGES[choice]()
