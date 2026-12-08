"""Spec 09: instruction -> plan -> subtask -> System 1 policy calls, on RECORDED test observations.

  source scripts/env.sh && python scripts/run_planner_replay.py
-> reports/planner_trace.jsonl (every handoff), reports/planner_trace.md (readable)

What this is: a demonstration of the interface and data flow. Each subtask is replayed on a recorded
TEST episode of its task; the policy is called every 50 frames (protocol v1 chunk length) on the recorded
observation, and its chunk is NOT executed (the next observation comes from the recording). Conditions
are therefore evaluated on the recorded demonstration, not on anything the policy did.
It shows no task completion and no closed-loop behaviour.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robotboot.data.ingest import DatasetSpec, load_episodes  # noqa: E402
from robotboot.data.splits import load_splits  # noqa: E402
from robotboot.data.stats import load_train_stats  # noqa: E402
from robotboot.dynamics.data import episode_transitions  # noqa: E402
from robotboot.dynamics.load import load_outcome_predictor  # noqa: E402
from robotboot.embodiment.adapter import smolvla_features  # noqa: E402
from robotboot.embodiment.load import load_robot_config  # noqa: E402
from robotboot.eval.offline import open_eval_dataset  # noqa: E402
from robotboot.model import load_policy_for_robot  # noqa: E402
from robotboot.planner.conditions import Signals, check, subtask_status  # noqa: E402
from robotboot.planner.planners import DeterministicPlanner, LLMPlanner  # noqa: E402
from robotboot.planner.registry import SkillRegistry  # noqa: E402
from robotboot.planner.system1 import System1Adapter  # noqa: E402
from robotboot.repro import environment_info, set_seed  # noqa: E402

REQUESTS = [
    "pick up the ketchup and place it in the basket",  # exact registry instruction
    "put the milk in the basket",  # template
    "put the alphabet soup and the butter in the basket",  # two subtasks
    "pick up the banana",  # out of vocabulary -> rejected
    "put the ketchup in the fridge",  # unsupported goal -> rejected
]
CALL_EVERY = 50  # rollout protocol v1: chunks of 50 executed open-loop


def scripted_stand_in(prompt: str) -> str:
    """NOT a language model: a fixed string that names an instruction outside the registry, used only to
    show in the trace what happens when a planner output is invalid (retry, then fallback)."""
    return json.dumps({"task": "put the milk in the basket", "subtasks": [{
        "skill": "pick_and_place_in_basket", "instruction": "carefully grab the milk carton and drop it in the basket",
        "precondition": ["gripper_open", "object_visible"],
        "postcondition": ["arm_moved", "release_commanded", "execution_consistent", "object_in_basket"], "max_steps": 280}]})


def render_md(trace: list[dict], summary: dict) -> str:
    """Readable version of reports/planner_trace.jsonl."""
    L = ["# Planner replay trace (Spec 09)", "",
         "**[measured]** by `scripts/run_planner_replay.py` with the fine-tuned checkpoint "
         f"`{summary['checkpoint']}` on {summary['device']} ({summary['wall_seconds']} s). Full machine-readable trace: "
         "`reports/planner_trace.jsonl`; summary: `results/planner/replay_summary.json`.", "",
         "> **What this shows:** the instruction -> plan -> subtask -> policy-call data flow and its contracts. "
         "Each subtask runs on a *recorded* TEST episode of its task; System 1 is called every 50 frames on the "
         "recorded observation and its chunk is **not executed**. Conditions are evaluated on the recorded "
         "demonstration. **No task completion, no closed loop.** Multi-object requests replay a separate "
         "recording per subtask, not one continuous scene.", ""]
    for r in trace:
        k = r["kind"]
        if k == "request":
            L += ["---", "", f"## Request: \"{r['request']}\"", ""]
        elif k == "plan":
            L.append(f"**Planner:** {r['planner']} — {'valid plan' if r['ok'] else 'NO PLAN'}")
            for a in r.get("attempts") or []:
                raw = (a["raw"] or "")[:160].replace("|", "\\|")
                L.append(f"- planner output attempt {a['attempt']}: `{raw}...` → "
                         f"{'valid' if not a['error'] else 'invalid: ' + a['error'][:200]}")
            if r["ok"]:
                L += ["", "```json", json.dumps(r["plan"], indent=1), "```"]
            L.append("")
        elif k == "rejected":
            L += [f"**Rejected, nothing executed.** {r['reason']}", ""]
        elif k == "subtask_start":
            L += [f"### Subtask {r['index']}: `{r['subtask']['instruction']}`", "",
                  f"Replayed on TEST episode {r['replay_episode']} (recorded task: \"{r['recorded_task']}\"), "
                  f"{r['frames']} frames.", ""]
        elif k in ("precondition", "postcondition"):
            L += [f"| {k} | status | evidence |", "|---|---|---|"]
            L += [f"| `{c['name']}` | **{c['status']}** | {c['evidence']} |" for c in r["results"]]
            L.append("")
        elif k == "policy_call":
            if r["frame"] == 0:
                L += ["| frame | inputs → System 1 | output chunk | gripper mean | MAE vs recorded | s |",
                      "|---|---|---|---|---|---|"]
            ins = ", ".join(f"{kk.split('.')[-1]} {v}" for kk, v in r["input"].items())
            L.append(f"| {r['frame']} | {ins} | {r['output']['shape']} first {r['output']['first_action'][:3]}… | "
                     f"{r['output']['gripper_mean']:+.2f} | {r['mae_vs_recorded_actions']:.3f} | {r['seconds']:.2f} |")
        elif k == "predictor":
            L += ["", f"Outcome predictor (Spec 08 MLP, threshold {r['threshold']:.2f}): {len(r['flagged_steps'])} of "
                  f"{r['n_steps']} recorded steps flagged {r['flagged_steps']}; max score {r['max_score']}.", ""]
        elif k == "subtask_end":
            L += [f"**Subtask status: {r['status']}**", ""]
        elif k == "instruction_probe":
            rows = r["rows"]
            n_better = sum(x["mae_right_vs_recorded"] < x["mae_other_vs_recorded"] for x in rows)
            L += ["---", "", "## Does System 1 follow System 2's instruction? (probe)", "",
                  "Frame 0 of the first TEST episode of each task, same noise; the policy gets the recording's own "
                  "instruction, then the next task's instruction. MAE vs the recorded actions (raw units):", "",
                  "| episode | recorded task | other instruction | MAE right | MAE other | MAE between chunks |",
                  "|---|---|---|---|---|---|"]
            L += [f"| {x['episode']} | {x['recorded_task']} | {x['other_instruction']} | {x['mae_right_vs_recorded']:.3f} | "
                  f"{x['mae_other_vs_recorded']:.3f} | {x['mae_between_chunks']:.3f} |" for x in rows]
            L += ["", f"The right instruction gives the lower error in {n_better} of {len(rows)} episodes. The "
                  "instruction changes the chunk, so System 2's choice matters to System 1. n = 10 single frames: "
                  "an observation, not a measured effect size.", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="outputs/finetune_full/best/pretrained_model")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--render-only", action="store_true", help="re-render planner_trace.md from saved files")
    args = ap.parse_args()
    if args.render_only:
        trace = [json.loads(x) for x in (ROOT / "reports" / "planner_trace.jsonl").read_text().splitlines()]
        summary = json.loads((ROOT / "results" / "planner" / "replay_summary.json").read_text())
        (ROOT / "reports" / "planner_trace.md").write_text(render_md(trace, summary))
        return
    set_seed(0)
    t0 = time.time()
    reg = SkillRegistry.load()
    det = DeterministicPlanner(reg)
    spec, sp = DatasetSpec.from_yaml(), load_splits()
    test_eps = load_episodes(spec, episodes=sorted(sp.test))
    by_task = {}
    for e in test_eps:
        by_task.setdefault(e.task_index, e)  # first test episode of each task
    predictor = load_outcome_predictor()

    rename = yaml.safe_load((ROOT / "configs" / "dataset.yaml").read_text())["rename_map"]
    robot = load_robot_config(ROOT / "configs" / "robots" / "libero_panda.yaml")
    inp, outp = smolvla_features(robot, rename)
    loaded = load_policy_for_robot(input_features=inp, output_features=outp, rename_map=rename,
                                   stats=load_train_stats(), device=args.device, checkpoint_dir=ROOT / args.checkpoint)
    loaded.policy.eval()
    s1 = System1Adapter(loaded, reg, args.device, loaded.config.max_action_dim, loaded.config.chunk_size, spec.action_dim)
    needed = sorted({by_task[sk.task_index].episode_index for sk in reg.skills})
    ds = open_eval_dataset(spec, needed, loaded.config.chunk_size)
    cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).with_format("numpy")[:]
    row_of = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(cols["episode_index"], cols["frame_index"]))}

    trace: list[dict] = []

    def log(kind: str, **kw):
        rec = {"seq": len(trace), "kind": kind, **kw}
        trace.append(rec)
        return rec

    results = []
    planned = [(r, det.plan(r)) for r in REQUESTS]
    planned.append(("put the milk in the basket", LLMPlanner(reg, scripted_stand_in, det).plan("put the milk in the basket")))
    for req, pr in planned:
        log("request", request=req)
        log("plan", planner=pr.planner, ok=pr.ok, error=pr.error, attempts=pr.attempts,
            plan=pr.plan.model_dump() if pr.ok else None)
        if not pr.ok:
            log("rejected", request=req, reason=pr.error, executed=False)
            results.append({"request": req, "planner": pr.planner, "status": "REJECTED", "reason": pr.error})
            continue
        for k, st in enumerate(pr.plan.subtasks):
            sk = reg.by_instruction(st.instruction)
            ep = by_task[sk.task_index]
            T = min(ep.n_frames, st.max_steps)
            log("subtask_start", request=req, index=k, subtask=st.model_dump(), replay_episode=ep.episode_index,
                recorded_task=ep.task, frames=T, note="observations come from this recorded TEST episode")
            pre_sig = Signals(ep.state[:T])
            pre = [check(c, pre_sig, "start") for c in st.precondition]
            log("precondition", index=k, results=[r.to_dict() for r in pre])
            calls = []
            for f in range(0, T, CALL_EVERY):
                item = ds[row_of[(ep.episode_index, f)]]
                chunk, summ = s1.act(st, item, noise_seed=ep.episode_index * 1000 + f)
                gt = item["action"].numpy()
                valid = ~item["action_is_pad"].numpy()
                mae = float(np.abs(chunk[valid] - gt[valid]).mean())
                calls.append(mae)
                log("policy_call", index=k, frame=f, input=summ.input_keys, instruction=summ.instruction,
                    output={"shape": summ.shape, "first_action": summ.first_action, "mean_abs": summ.mean_abs,
                            "gripper_mean": summ.gripper_mean}, seconds=summ.seconds,
                    mae_vs_recorded_actions=round(mae, 4))
            tr = episode_transitions(ep.state[:T], ep.action[:T], ep.episode_index)
            sc = predictor.step_scores(tr)
            post_sig = Signals(ep.state[:T], ep.action[:T], sc, predictor.threshold)
            flagged = np.where(sc > predictor.threshold)[0]
            log("predictor", index=k, threshold=predictor.threshold, n_steps=int(len(sc)),
                flagged_steps=[int(tr.t[i]) for i in flagged], max_score=round(float(sc.max()), 3))
            post = [check(c, post_sig, "end") for c in st.postcondition]
            log("postcondition", index=k, results=[r.to_dict() for r in post],
                note="evaluated on the RECORDED demonstration (policy chunks were not executed)")
            status = subtask_status(pre, post)
            log("subtask_end", index=k, status=status)
            results.append({"request": req, "planner": pr.planner, "subtask": k, "instruction": st.instruction,
                            "episode": ep.episode_index, "calls": len(calls), "mean_mae": float(np.mean(calls)),
                            "status": status, "pre": [r.to_dict() for r in pre], "post": [r.to_dict() for r in post],
                            "flagged": int(len(flagged)), "n_steps": int(len(sc))})

    # Does System 1 listen to System 2? Same observation + noise, the right vs a different registry instruction.
    probe = []
    tasks = sorted(by_task)
    for i, ti in enumerate(tasks):
        ep = by_task[ti]
        item = ds[row_of[(ep.episode_index, 0)]]
        right = reg.by_instruction(ep.task)
        wrong = reg.by_instruction(by_task[tasks[(i + 1) % len(tasks)]].task)
        from robotboot.planner.schema import Plan
        mk = det.plan(right.instruction).plan.subtasks[0]
        mk_w = Plan.model_validate({"task": "probe", "subtasks": [{**mk.model_dump(), "instruction": wrong.instruction}]},
                                   context={"registry": reg}).subtasks[0]
        c_r, _ = s1.act(mk, item, noise_seed=ep.episode_index * 1000)
        c_w, _ = s1.act(mk_w, item, noise_seed=ep.episode_index * 1000)
        valid = ~item["action_is_pad"].numpy()
        gt = item["action"].numpy()
        probe.append({"episode": ep.episode_index, "recorded_task": right.object, "other_instruction": wrong.object,
                      "mae_right_vs_recorded": float(np.abs(c_r[valid] - gt[valid]).mean()),
                      "mae_other_vs_recorded": float(np.abs(c_w[valid] - gt[valid]).mean()),
                      "mae_between_chunks": float(np.abs(c_r - c_w).mean())})
    log("instruction_probe", rows=probe)

    out = ROOT / "reports"
    (out / "planner_trace.jsonl").write_text("".join(json.dumps(r, default=float) + "\n" for r in trace))
    summary = {"label": "measured", "checkpoint": args.checkpoint, "device": args.device, "results": results,
               "instruction_probe": probe, "environment": environment_info(), "wall_seconds": round(time.time() - t0, 1)}
    (ROOT / "results" / "planner").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "planner" / "replay_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "planner_trace.md").write_text(render_md(json.loads(json.dumps(trace, default=float)), summary))
    print(json.dumps({"results": [{k: r[k] for k in r if k not in ("pre", "post")} for r in results],
                      "probe": probe}, indent=1, default=float))


if __name__ == "__main__":
    main()
