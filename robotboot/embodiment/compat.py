"""Spec 04 compatibility checker: robot config vs dataset vs model, at three levels.

  software     installed packages vs uv.lock / pyproject
  model_input  robot + dataset vs SmolVLA's input/output contract and pretraining prior
  robot        robot config vs what the dataset actually contains

Statuses: PASS, FAIL, UNKNOWN (information missing; never reported as PASS), NEEDS_MAPPING
(compatible only through a stated, understood transformation).
A PASS on every check means "the pieces fit"; it does NOT mean a policy will transfer or succeed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from robotboot.embodiment.facts import DatasetFacts, ModelIO, SoftwareFacts
from robotboot.embodiment.schema import RobotConfig

PASS, FAIL, UNKNOWN, NEEDS_MAPPING = "PASS", "FAIL", "UNKNOWN", "NEEDS_MAPPING"
FINE_TUNE, ZERO_SHOT, DEPLOY = "fine_tune_on_this_dataset", "zero_shot_pretrained", "deploy_on_robot"

# Value ranges a unit can take (used only to catch impossible unit claims, never to prove a unit).
UNIT_RANGE = {"norm": (-1, 1), "binary": (-1, 1), "pct_0_100": (0, 100), "deg": (-360, 360),
              "rad": (-2 * np.pi, 2 * np.pi), "m": (-5, 5)}


@dataclass
class Check:
    check_id: str
    level: str
    name: str
    status: str
    evidence: list[str]
    action: str
    blocks: list[str] = field(default_factory=list)  # use cases a non-PASS status blocks


@dataclass
class CompatibilityReport:
    robot_id: str
    dataset: str
    model: str
    checks: list[Check]

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in (PASS, NEEDS_MAPPING, UNKNOWN, FAIL)}
        for c in self.checks:
            out[c.status] += 1
        return out

    def by_id(self, cid: str) -> Check:
        return next(c for c in self.checks if c.check_id == cid)

    def verdict(self) -> dict[str, str]:
        """Per use case: blocked by any FAIL; needs review if any UNKNOWN; else ok after mappings."""
        out = {}
        for use in (FINE_TUNE, ZERO_SHOT, DEPLOY):
            rel = [c for c in self.checks if use in c.blocks]
            if any(c.status == FAIL for c in rel):
                out[use] = "BLOCKED: " + ", ".join(c.check_id for c in rel if c.status == FAIL)
            elif any(c.status == UNKNOWN for c in rel):
                out[use] = "NEEDS HUMAN REVIEW: " + ", ".join(c.check_id for c in rel if c.status == UNKNOWN)
            elif any(c.status == NEEDS_MAPPING for c in rel):
                out[use] = "COMPATIBLE AFTER MAPPING: " + ", ".join(c.check_id for c in rel if c.status == NEEDS_MAPPING)
            else:
                out[use] = "COMPATIBLE"
        return out

    def to_dict(self) -> dict:
        return {"robot_id": self.robot_id, "dataset": self.dataset, "model": self.model,
                "counts": self.counts(), "verdict": self.verdict(), "checks": [asdict(c) for c in self.checks]}


def _cite(s) -> str:
    return f"{s.value!r} ({s.provenance.value}: {s.source})" if s.known else f"unknown ({s.note or 'not documented'})"


# ------------------------------------------------------------------ level 1: software


def software_checks(sw: SoftwareFacts) -> list[Check]:
    out = []
    diffs = [f"{p}: installed {sw.installed[p]} vs locked {sw.locked[p]}" for p in sw.installed if sw.installed[p] != sw.locked[p]]
    out.append(Check("S1", "software", "package versions match uv.lock",
                     FAIL if diffs else PASS,
                     diffs or [f"{p}=={v}" for p, v in sw.installed.items()],
                     "run `uv sync --frozen`" if diffs else "none", [FINE_TUNE, ZERO_SHOT]))
    lo, _, hi = sw.requires_python.partition(",")
    ver = tuple(int(x) for x in sw.python.split(".")[:2])
    lo_v = tuple(int(x) for x in lo.strip(">=").split(".")[:2])
    hi_v = tuple(int(x) for x in hi.strip("<").split(".")[:2]) if hi else (99, 0)
    ok = lo_v <= ver < hi_v
    out.append(Check("S2", "software", "python version satisfies pyproject requires-python",
                     PASS if ok else FAIL, [f"python {sw.python}; requires {sw.requires_python}"],
                     "none" if ok else "use the uv-managed Python 3.12", [FINE_TUNE, ZERO_SHOT]))
    return out


# ------------------------------------------------------------------ level 2: model input


def suggest_rename_map(robot: RobotConfig, model: ModelIO) -> dict[str, str]:
    """Camera key -> model slot by role: third-person/top/front views first, wrist second.

    Follows the LeRobot v0.7.0 SmolVLA docs example (top -> camera1, wrist -> camera2); which view
    each slot meant in pretraining is not documented in the checkpoint (docs/model_io.md).
    """
    order = {"top": 0, "front": 0, "third_person": 0, "side": 1, "wrist": 2}
    cams = sorted(robot.cameras, key=lambda c: (order.get(c.role.value, 3) if c.role.known else 3, c.key))
    return {c.key: slot for c, slot in zip(cams, model.camera_slots)}


def resized_shape(h: int, w: int, target: tuple[int, int]) -> tuple[int, int, int, int]:
    """SmolVLA resize_with_pad: keep aspect ratio to fit target, pad left/top (vla_utils.py:218-242)."""
    th, tw = target
    ratio = max(w / tw, h / th)
    nh, nw = int(h / ratio), int(w / ratio)
    return nh, nw, th - nh, tw - nw


def model_input_checks(robot: RobotConfig, ds: DatasetFacts, model: ModelIO) -> list[Check]:
    out = []
    n = len(robot.cameras)
    out.append(Check("M1", "model_input", f"camera count within the model's {len(model.camera_slots)} slots",
                     PASS if 1 <= n <= len(model.camera_slots) else FAIL,
                     [f"robot has {n} cameras; model slots {model.camera_slots}; empty_cameras={model.empty_cameras}, "
                      "missing slots are skipped (modeling_smolvla.py:424-432)"],
                     "none" if 1 <= n <= len(model.camera_slots) else "drop or merge cameras to at most 3",
                     [FINE_TUNE, ZERO_SHOT]))

    ds_keys = set(ds.cameras)
    if ds_keys <= set(model.camera_slots):
        st, ev, act = PASS, [f"dataset keys already {sorted(ds_keys)}"], "none"
    else:
        rm = ds.rename_map
        covered = all(k in rm and rm[k] in model.camera_slots for k in ds_keys) and len(set(rm[k] for k in ds_keys)) == len(ds_keys)
        sugg = suggest_rename_map(robot, model)
        st = NEEDS_MAPPING
        ev = [f"dataset keys {sorted(ds_keys)} are not model slots {model.camera_slots}",
              f"configured rename_map: {rm or 'none'} ({'covers all keys' if covered else 'does NOT cover all keys'})",
              f"role-based suggestion: {sugg}"]
        act = ("apply configs/dataset.yaml rename_map via LeRobot's rename_observations_processor "
               "(verified on real frames: docs/padding_probe.json)") if covered else f"add rename_map {sugg}"
    out.append(Check("M2", "model_input", "camera keys map onto camera1..3", st, ev, act, [FINE_TUNE]))

    ev, st = [], PASS
    for k, (h, w) in ds.cameras.items():
        nh, nw, ph, pw = resized_shape(h, w, model.resize_with_padding)
        ev.append(f"{k}: {h}x{w} -> {nh}x{nw}, pad top {ph} px / left {pw} px to {model.resize_with_padding}")
    out.append(Check("M3", "model_input", "image resolution handled by resize-with-padding", st,
                     ev + ["automatic in SmolVLA (vla_utils.py:218-242); non-square images get black padding"], "none",
                     [FINE_TUNE]))

    for cid, what, dim, declared, mx in (("M4", "state", ds.state_dim, model.declared_state_dim, model.max_state_dim),
                                         ("M5", "action", ds.action_dim, model.declared_action_dim, model.max_action_dim)):
        if dim > mx:
            st, act = FAIL, f"{what} dim {dim} > {mx}: pad_vector does not truncate (vla_utils.py:116-128), shapes break"
        elif dim == declared:
            st, act = PASS, "none"
        else:
            st = NEEDS_MAPPING
            act = (f"zero-pad {dim} -> {mx} (automatic) and declare the real {what} shape ({dim},) in the policy features "
                   f"(robotboot/embodiment/adapter.py); the pretrained {'state_proj' if what == 'state' else 'action head'} "
                   f"only ever saw {declared} real columns, so columns {declared}..{dim - 1} must be learned by fine-tuning")
        ev = [f"dataset {what} dim {dim}; checkpoint declares {declared}; max {mx}"]
        p = model.padding_probe
        if p and what == "action":
            ev.append(f"measured: pretrained model's mean |output| per dim 0-9 {p.get('sample_actions_abs_mean_per_dim_0_to_9')} "
                      "(dims >= 6 ~0.01: treated as padding in pretraining)")
            ev.append(f"measured: loss is cut to the first {dim} dims; pad columns all zero = {p.get('action_pad_columns_all_zero')}")
        if p and what == "state":
            ev.append(f"measured: padded state {p.get('state_after_prepare_state')}, pad columns zero = {p.get('state_pad_columns_all_zero')}")
        out.append(Check(cid, "model_input", f"dataset {what} dim fits max_{what}_dim (vs checkpoint)", st, ev, act, [FINE_TUNE]))

    ok = ds.n_tasks > 0 and ds.empty_tasks == 0 and ds.max_task_tokens is not None and ds.max_task_tokens <= model.tokenizer_max_length
    out.append(Check("M6", "model_input", "instruction available and within the token limit", PASS if ok else FAIL,
                     [f"{ds.n_tasks} tasks, {ds.empty_tasks} empty, max {ds.max_task_tokens} tokens (incl. newline) vs limit "
                      f"{model.tokenizer_max_length} (longer is truncated silently)"],
                     "none" if ok else "shorten or supply instructions", [FINE_TUNE]))

    a = robot.action
    if not (a.representation.known and a.mode.known):
        st, act = UNKNOWN, "document the robot's action representation and mode"
    elif a.representation.value == model.prior_action_representation and a.mode.value == model.prior_action_mode:
        st, act = PASS, "none (same family as pretraining; units/ordering still unverified, see M8)"
    else:
        st = FAIL
        act = ("no adapter can turn the pretrained joint-position head into this action space; zero-shot use is invalid. "
               "Fine-tuning on target demos is required: this gap is what Specs 06-07 measure")
    out.append(Check("M7", "model_input", "robot action representation vs the model's pretraining prior", st,
                     [f"robot: {a.representation.value if a.representation.known else 'unknown'} / "
                      f"{a.mode.value if a.mode.known else 'unknown'}",
                      f"pretraining: {model.prior_embodiment}, {model.prior_action_representation} / {model.prior_action_mode}"]
                     + [f"source: {s}" for s in model.prior_sources], act, [ZERO_SHOT]))
    out.append(Check("M8", "model_input", "robot action units vs the model's pretraining units",
                     UNKNOWN if model.prior_units is None or not a.units.known else
                     (PASS if a.units.value == model.prior_units else FAIL),
                     [f"robot units: {_cite(a.units)}",
                      "pretraining units: unknown (SO-100 community datasets were recorded with different LeRobot "
                      "motor normalizations; the checkpoint ships no state/action stats, docs/model_io.md §4)"],
                     "normalize with train-split stats (Spec 05/06); do not rely on pretrained action scale", [ZERO_SHOT]))
    sd, ad = robot.state.dim, robot.action.dim
    if not (sd.known and ad.known):
        st = UNKNOWN
    else:
        st = PASS if (sd.value, ad.value) == (model.declared_state_dim, model.declared_action_dim) else FAIL
    out.append(Check("M10", "model_input", "robot state/action dims equal the pretrained head's dims", st,
                     [f"robot state {_cite(sd)}, action {_cite(ad)}; checkpoint declares state "
                      f"({model.declared_state_dim},), action ({model.declared_action_dim},)"],
                     "none" if st == PASS else "the pretrained head was never trained for these dims: zero-shot output columns are meaningless",
                     [ZERO_SHOT]))
    p = model.padding_probe
    if p is None:
        st, ev = UNKNOWN, ["docs/padding_probe.json missing: run scripts/probe_padding.py"]
    else:
        same = p["preprocessed_shapes"].get("observation.state", [0, 0])[-1] == ds.state_dim
        st = PASS if same else UNKNOWN
        ev = [f"measured on real frames: loss {p['loss']:.3f} computed; action_is_pad masked steps per sample "
              f"{p['action_is_pad_true_count_per_sample']}; predict_action_chunk {p['predict_action_chunk_shape']}",
              "padding: zeros on the right (vla_utils.py:116-128); loss sliced to real action dims and masked "
              "by action_is_pad (modeling_smolvla.py:325-334); see docs/padding.md"]
    out.append(Check("M9", "model_input", "padding and masking behave as documented on this dataset", st, ev,
                     "none" if st == PASS else "rerun scripts/probe_padding.py for this dataset", [FINE_TUNE]))
    return out


# ------------------------------------------------------------------ level 3: robot vs dataset


def robot_checks(robot: RobotConfig, ds: DatasetFacts, model: ModelIO | None = None) -> list[Check]:
    out = []
    rt = ds.robot_type or ""
    et = robot.embodiment_type.value or ""
    st = UNKNOWN if not (rt and robot.embodiment_type.known) else (PASS if rt.lower().replace("_", "") in et.lower().replace("-", "").replace("_", "") else FAIL)
    out.append(Check("R0", "robot", "dataset robot_type matches the robot's embodiment", st,
                     [f"dataset robot_type {rt!r}; robot embodiment {_cite(robot.embodiment_type)}"],
                     "none" if st == PASS else "this dataset was recorded on a different robot", [FINE_TUNE]))

    for cid, what, spec, dim in (("R1", "action", robot.action, ds.action_dim), ("R2", "state", robot.state, ds.state_dim)):
        if not spec.dim.known:
            st, ev = UNKNOWN, [f"robot {what} dim unknown; dataset {dim}"]
        else:
            st = PASS if spec.dim.value == dim else FAIL
            ev = [f"robot {what} dim {_cite(spec.dim)}; dataset {dim}"]
        out.append(Check(cid, "robot", f"{what} dimension", st, ev,
                         "none" if st == PASS else f"the robot emits/accepts {spec.dim.value} {what} values, the data has {dim}: not the same robot interface",
                         [FINE_TUNE]))

    for cid, what, spec, names in (("R3a", "action", robot.action, ds.action_names), ("R3b", "state", robot.state, ds.state_names)):
        if not spec.ordering.known:
            st, ev = UNKNOWN, [f"robot {what} ordering unknown"]
        elif names is None:
            st = UNKNOWN
            ev = [f"dataset metadata does not name the {what} dims (placeholder names)",
                  f"robot ordering {_cite(spec.ordering)}"]
        else:
            st = PASS if list(spec.ordering.value) == list(names) else FAIL
            ev = [f"robot {spec.ordering.value}", f"dataset {names}"]
        act = {PASS: "none", FAIL: "reorder columns or fix the config",
               UNKNOWN: "accept the cited ordering after human review; dataset cannot confirm it"}[st]
        out.append(Check(cid, "robot", f"{what} dimension ordering", st, ev, act, [FINE_TUNE]))

    a = robot.action
    sem = ds.semantics
    data_mode = sem.get("action_mode")
    measured_mode = None
    if ds.corr_action_vs_dstate is not None:
        if ds.corr_action_vs_dstate > 0.8 and abs(ds.corr_action_vs_state) < 0.5:
            measured_mode = "delta"
        elif ds.corr_action_vs_state > 0.8:
            measured_mode = "absolute"
    ev = [f"robot: {_cite(a.representation)}, mode {_cite(a.mode)}",
          f"dataset annotation: mode {data_mode!r}, representation {sem.get('action_representation')!r} ({sem.get('source', 'no source')})",
          f"measured on dataset: mean corr(action, Δstate) {ds.corr_action_vs_dstate:.2f}, corr(action, state) "
          f"{ds.corr_action_vs_state:.2f} over dims 0-2 -> {measured_mode or 'inconclusive'}"]
    if data_mode and measured_mode and data_mode != measured_mode:
        st, act = FAIL, "dataset annotation contradicts the data: fix configs/dataset.yaml semantics"
    elif not (a.mode.known and a.representation.known) or (data_mode is None and measured_mode is None):
        st, act = UNKNOWN, "document both sides"
    else:
        dm = data_mode or measured_mode
        rep_ok = sem.get("action_representation") in (None, a.representation.value)
        st = PASS if (a.mode.value == dm and rep_ok) else FAIL
        act = "none" if st == PASS else f"robot commands {a.representation.value}/{a.mode.value}, data holds {sem.get('action_representation')}/{dm}"
    out.append(Check("R4", "robot", "action representation and absolute/delta", st, ev, act, [FINE_TUNE]))

    out.append(_units_check("R5a", "action", a.units, sem.get("action_units"), ds.action_min, ds.action_max))
    out.append(_units_check("R5b", "state", robot.state.units, sem.get("state_units"), ds.state_min, ds.state_max))

    g = a.gripper_index
    if g is None or not a.gripper_encoding.known:
        st, ev = UNKNOWN, ["robot gripper index/encoding unknown"]
    elif g >= ds.action_dim:
        st, ev = FAIL, [f"robot gripper index {g} outside dataset action dim {ds.action_dim}"]
    elif ds.gripper_action_index is not None and g != ds.gripper_action_index:
        st, ev = FAIL, [f"robot gripper is action[{g}], dataset gripper is action[{ds.gripper_action_index}] "
                        f"(configs/dataset.yaml expected.gripper_action_index)"]
    else:
        vals = ds.action_values_small_set.get(g)
        data_enc = "binary" if vals is not None and len(vals) <= 2 else "continuous"
        st = PASS if data_enc == a.gripper_encoding.value else FAIL
        ev = [f"robot gripper action[{g}] {_cite(a.gripper_encoding)}",
              f"measured: dataset action[{g}] has {ds.unique_values_per_action_dim[g]} distinct values"
              + (f" {vals}" if vals else f", range {ds.action_min[g]:.3g}..{ds.action_max[g]:.3g}") + f" -> {data_enc}"]
    if st == PASS:
        act = "none"
    elif any("dataset gripper is action" in e for e in ev):
        act = "the gripper command sits in a different action column: not the same action layout"
    else:
        act = "binary vs continuous gripper needs a threshold/mapping the data does not define"
    out.append(Check("R6", "robot", "gripper encoding", st, ev, act, [FINE_TUNE]))

    rk = {c.key for c in robot.cameras}
    dk = set(ds.cameras)
    if rk == dk:
        st, act = PASS, "none"
    elif len(rk) == len(dk):
        st, act = NEEDS_MAPPING, "keys differ but counts match: map by role after human review"
    else:
        st, act = FAIL, "the robot does not produce the dataset's camera set"
    out.append(Check("R7", "robot", "camera set (keys)", st, [f"robot {sorted(rk)}", f"dataset {sorted(dk)}"], act, [FINE_TUNE]))

    ev, worst = [], PASS
    robot_by_key = {c.key: c for c in robot.cameras}
    if dk & rk:
        pairs = [(robot_by_key[k], k) for k in sorted(dk & rk)]
    elif model is not None and ds.rename_map:
        # pair through the model slot: robot camera -> slot (by role) <- dataset camera (rename_map)
        slot_of_robot = suggest_rename_map(robot, model)
        data_by_slot = {v: k for k, v in ds.rename_map.items() if k in dk}
        pairs = [(robot_by_key[rk_], data_by_slot[sl]) for rk_, sl in slot_of_robot.items() if sl in data_by_slot]
        ev.append("cameras paired through model slots (robot role -> slot <- dataset rename_map)")
    else:
        pairs = list(zip(robot.cameras, sorted(dk)))
        ev.append("cameras paired by sorted key order (no common keys, no rename map)")
    for cam, dkey in pairs:
        if not cam.resolution_hw.known:
            ev.append(f"{cam.key}: resolution unknown")
            worst = UNKNOWN if worst == PASS else worst
            continue
        rh, rw = cam.resolution_hw.value
        h, w = ds.cameras[dkey]
        if (rh, rw) == (h, w):
            s = PASS
        elif abs(rh / rw - h / w) < 1e-3:
            s = NEEDS_MAPPING
        else:
            s = FAIL
        ev.append(f"robot {cam.key} {rh}x{rw} vs dataset {dkey} {h}x{w}: {s}")
        worst = max(worst, s, key=[PASS, NEEDS_MAPPING, UNKNOWN, FAIL].index)
    out.append(Check("R8", "robot", "camera resolution and aspect ratio", worst, ev or ["no cameras to compare"],
                     {PASS: "none", NEEDS_MAPPING: "resize (same aspect ratio)", UNKNOWN: "document resolutions",
                      FAIL: "different aspect ratio: images seen at deployment would differ from training images"}[worst],
                     [FINE_TUNE]))

    hz, lab, steps = robot.control_hz, robot.dataset_fps_label, robot.dataset_frame_control_steps
    ev = [f"robot control {_cite(hz)}", f"robot's dataset fps label {_cite(lab)}",
          f"control steps per dataset frame {_cite(steps)}", f"dataset fps (metadata) {ds.fps}"]
    if not hz.known:
        st, act = UNKNOWN, "document the control rate"
    elif hz.value == ds.fps and (not steps.known or steps.value == 1):
        st, act = PASS, "none"
    elif lab.known and steps.known and lab.value == ds.fps:
        st = NEEDS_MAPPING
        sec = steps.value / hz.value
        act = (f"execute one action per {steps.value} control step(s) at {hz.value:g} Hz and ignore the {ds.fps:g} fps label: "
               f"one frame = {sec:.3f} s of robot time, so a 50-action chunk = {50 * sec:.1f} s "
               f"(timestamps in the data run {hz.value / (ds.fps * steps.value):g}x slower than the robot)")
        if ds.noop_frames == 0:
            ev.append(f"measured: 0 no-op frames in {ds.n_frames} (consistent with no-op-removed step-by-step replay)")
    else:
        st = FAIL
        act = "dataset rate does not match this robot's control rate or its documented recording convention"
    out.append(Check("R9", "robot", "control rate vs dataset fps", st, ev, act, [FINE_TUNE]))

    lo, hi = a.bound_low, a.bound_high
    if not (lo.known and hi.known):
        st, ev = UNKNOWN, ["robot action bounds not documented", f"recorded action range {np.round(ds.action_min, 3).tolist()} .. {np.round(ds.action_max, 3).tolist()}"]
        act = "document hard limits before any deployment; until then recorded actions cannot be checked"
    elif len(lo.value) != ds.action_dim:
        st, ev, act = FAIL, [f"bounds have {len(lo.value)} entries, dataset action dim {ds.action_dim}"], "dimension mismatch (R1)"
    else:
        bad = [i for i in range(ds.action_dim) if ds.action_min[i] < lo.value[i] or ds.action_max[i] > hi.value[i]]
        st = FAIL if bad else PASS
        ev = [f"bounds {_cite(lo)} .. {hi.value}", f"recorded min {np.round(ds.action_min, 4).tolist()}",
              f"recorded max {np.round(ds.action_max, 4).tolist()}"] + ([f"outside on dims {bad}"] if bad else [])
        act = "none" if not bad else "recorded actions exceed the robot's limits"
    out.append(Check("R10", "robot", "recorded actions inside documented action limits", st, ev, act, [DEPLOY]))

    ev, sts = [], []
    for j in robot.joints:
        if j.index is None:
            continue
        if not (j.limit_min.known and j.limit_max.known):
            sts.append(UNKNOWN)
            ev.append(f"{j.name} (state[{j.index}]): limits unknown; recorded {ds.state_min[j.index]:.4g}..{ds.state_max[j.index]:.4g}"
                      if j.index < ds.state_dim else f"{j.name}: limits unknown; state[{j.index}] not in dataset")
        elif j.index >= ds.state_dim:
            sts.append(FAIL)
            ev.append(f"{j.name}: state[{j.index}] not in dataset (dim {ds.state_dim})")
        else:
            ok = j.limit_min.value <= ds.state_min[j.index] and ds.state_max[j.index] <= j.limit_max.value
            sts.append(PASS if ok else FAIL)
            ev.append(f"{j.name}: limits [{j.limit_min.value}, {j.limit_max.value}] vs recorded "
                      f"{ds.state_min[j.index]:.4g}..{ds.state_max[j.index]:.4g}: {'inside' if ok else 'OUTSIDE'}")
    st = FAIL if FAIL in sts else UNKNOWN if (UNKNOWN in sts or not sts) else PASS
    out.append(Check("R11", "robot", "recorded joint states inside documented joint limits", st,
                     ev or ["no joints mapped to state columns"],
                     {PASS: "none", FAIL: "recorded states exceed documented limits or are missing",
                      UNKNOWN: "limits undocumented: do not deploy on hardware until documented"}[st], [DEPLOY]))
    return out


def _units_check(cid: str, what: str, robot_units, data_units, mins, maxs) -> Check:
    ev = [f"robot {what} units {_cite(robot_units)}", f"dataset {what} units (annotation): {data_units}"]
    if not robot_units.known:
        return Check(cid, "robot", f"{what} units", UNKNOWN, ev, "document units", [FINE_TUNE])
    ru = list(robot_units.value)
    if len(ru) != len(mins):
        return Check(cid, "robot", f"{what} units", FAIL, ev + [f"{len(ru)} units vs {len(mins)} dataset dims"],
                     "dimension mismatch", [FINE_TUNE])
    impossible = [i for i, u in enumerate(ru) if u in UNIT_RANGE and not (UNIT_RANGE[u][0] <= mins[i] and maxs[i] <= UNIT_RANGE[u][1])]
    if impossible:
        ev.append("recorded values impossible for the robot's units on dims " +
                  ", ".join(f"{i} ({ru[i]}: {mins[i]:.3g}..{maxs[i]:.3g})" for i in impossible))
    if data_units is not None:
        diff = [i for i, (r, d) in enumerate(zip(ru, data_units)) if r != d]
        if diff:
            ev.append("differs on dims " + ", ".join(f"{i} ({ru[i]} vs {data_units[i]})" for i in diff))
        st = FAIL if (diff or impossible) else PASS
    else:
        st = FAIL if impossible else UNKNOWN
    act = {PASS: "none", FAIL: "convert units or fix the config", UNKNOWN: "dataset units undocumented: annotate them"}[st]
    return Check(cid, "robot", f"{what} units", st, ev, act, [FINE_TUNE])


def check(config: RobotConfig, dataset_meta: DatasetFacts, model_io: ModelIO, software: SoftwareFacts | None = None) -> CompatibilityReport:
    """Compare a robot config with a dataset and the model. Pure: reads its inputs only."""
    checks = (software_checks(software) if software else []) + model_input_checks(config, dataset_meta, model_io) \
        + robot_checks(config, dataset_meta, model_io)
    return CompatibilityReport(config.robot_id, f"{dataset_meta.repo_id}@{dataset_meta.revision[:8]}", model_io.checkpoint, checks)
