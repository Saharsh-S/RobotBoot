"""Kaggle script kernel: install the bundle and run one RobotBoot job. Pushed by kaggle/push_kernel.sh.

MODE is substituted at push time:
  check     - GPU/torch check, 1-episode rollout smoke test, 40-step training timing (cheap, ~30 min)
  spec06    - kaggle/finetune.sh (timing -> full fine-tune -> best-val checkpoint -> rollouts -> zip)
  spec07    - kaggle/demo_efficiency.sh for RUN_IDS; "a b|c d" trains the two groups at once, one per GPU,
              then rolls out every trained run (rollouts(): both GPUs, failed ones retried on GPU 0)
  ptiming   - two 40-step trainings at once (one per GPU) to measure whether 2 parallel runs slow each other
  rollouts  - Spec 07 rollouts only, of runs trained in earlier kernels attached as kernel_sources
              or uploaded as datasets (EXTRA_DS in push_kernel.sh); see rollouts() for the GPU rules
The repo, venv and HF cache live in /tmp so that only results land in /kaggle/working (the output).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

MODE = "__MODE__"
RUN_IDS = "__RUN_IDS__"
W, REPO = "/kaggle/working", "/tmp/robotboot"
ENV = dict(os.environ, HF_HOME="/tmp/hf_home", UV_LINK_MODE="copy", PYTHONUNBUFFERED="1")
STATUS: dict = {"mode": MODE, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "steps": []}


def sh(cmd: str, check: bool = True, log: str | None = None) -> int:
    print(f"\n$ {cmd}", flush=True)
    t = time.time()
    if log:
        cmd = f"set -o pipefail; ({cmd}) 2>&1 | tee -a {W}/{log}"
    rc = subprocess.run(cmd, shell=True, executable="/bin/bash", cwd=REPO if os.path.isdir(REPO) else W,
                        env=ENV).returncode
    STATUS["steps"].append({"cmd": cmd[:300], "rc": rc, "seconds": round(time.time() - t, 1)})
    save_status()
    if check and rc != 0:
        STATUS["failed"] = cmd[:300]
        save_status()
        sys.exit(f"command failed ({rc}): {cmd}")
    return rc


def save_status() -> None:
    with open(f"{W}/status.json", "w") as f:
        json.dump(STATUS, f, indent=1)


def parallel(jobs: list[tuple[str, dict]], tag: str) -> list[int]:
    """Run each job on its own GPU (CUDA_VISIBLE_DEVICES=i) at the same time; return the failed GPU indices.

    `extra` may override CUDA_VISIBLE_DEVICES (rollouts() does for GPU 1).
    """
    procs = []
    for i, (cmd, extra) in enumerate(jobs):
        env = {**ENV, "CUDA_VISIBLE_DEVICES": str(i), **extra}
        log = open(f"{W}/{tag}_gpu{i}.log", "a")
        print(f"\n$ [gpu{i}] {cmd} {extra}", flush=True)
        procs.append((cmd, time.time(), subprocess.Popen(cmd, shell=True, executable="/bin/bash", cwd=REPO,
                                                          env=env, stdout=log, stderr=subprocess.STDOUT)))
    failed = []
    for i, (cmd, t, p) in enumerate(procs):
        rc = p.wait()
        STATUS["steps"].append({"cmd": f"[gpu{i}] {cmd}"[:300], "rc": rc, "seconds": round(time.time() - t, 1)})
        if rc:
            failed.append(i)
    save_status()
    if failed:
        STATUS["failed"] = f"{tag} gpu {failed}"
        save_status()
    return failed


ROLLOUT_ENV = [  # per GPU; see rollouts()
    {"CUDA_VISIBLE_DEVICES": "0"},
    {"CUDA_VISIBLE_DEVICES": "1,0", "MUJOCO_EGL_DEVICE_ID": "0"},
]


def rollouts(ids: list[str], ckpt_root: str, tag: str) -> int:
    """Roll out the given runs (protocol v1, 100 episodes each, ~97 min per run on a T4); returns 0 if all have
    results/demo_efficiency/<id>/rollouts.json at the end, else 1.

    Kaggle's NVIDIA EGL enumerates ONE device whatever CUDA_VISIBLE_DEVICES says. robosuite 1.4.0 renders on EGL
    device = MUJOCO_EGL_DEVICE_ID, else the first CUDA_VISIBLE_DEVICES index, so CUDA_VISIBLE_DEVICES=1 or "1,0"
    alone asked for EGL device 1 and crashed in every kernel (Dec 3-5). GPU 1 therefore runs the policy on CUDA
    GPU 1 ("1,0" -> cuda:0) and renders on EGL device 0 (MUJOCO_EGL_DEVICE_ID=0, which robosuite's check
    `"0" in "1,0"` and mujoco 3.8.1's range check accept). Each process gets its own HF datasets cache: two
    rollouts sharing one raced ("Instruction 'train' corresponds to no data"). Any run still without results is
    then retried on GPU 0 alone, one after another (the configuration that always worked).
    """
    res = f"{W}/results/demo_efficiency"
    base = {"SKIP_ZIP": "1", "ROLLOUT_ONLY": "1", "CKPT_ROOT": ckpt_root}
    groups = [g for g in (ids[0::2], ids[1::2]) if g]
    if len(groups) == 2:
        parallel([("bash kaggle/demo_efficiency.sh", {**base, **ROLLOUT_ENV[i], "RUN_IDS": " ".join(g),
                                                       "HF_DATASETS_CACHE": f"/tmp/hf_datasets_gpu{i}"})
                  for i, g in enumerate(groups)], tag)
        if "failed" in STATUS:  # recorded, but the retry below decides
            STATUS["rollouts_parallel_failed"] = STATUS.pop("failed")
    missing = [i for i in ids if not os.path.exists(f"{res}/{i}/rollouts.json")]
    STATUS.setdefault("rollouts_retry_gpu0", []).extend(missing)
    if missing:
        saved = dict(ENV)
        ENV.update(base, **ROLLOUT_ENV[0], RUN_IDS=" ".join(missing))
        try:
            sh("bash kaggle/demo_efficiency.sh", check=False, log=f"{tag}_gpu0_retry.log")
        finally:
            ENV.clear()
            ENV.update(saved)
    missing = [i for i in ids if not os.path.exists(f"{res}/{i}/rollouts.json")]
    STATUS["rollouts_missing"] = missing
    save_status()
    return 1 if missing else 0


def unpack_bundle() -> None:
    zips = glob.glob("/kaggle/input/**/robotboot_bundle.zip", recursive=True)
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(REPO)
    else:
        roots = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/pyproject.toml", recursive=True)]
        if not roots:
            sys.exit("bundle not found under /kaggle/input")
        shutil.copytree(roots[0], REPO)
    STATUS["bundle"] = zips[0] if zips else roots[0]


def pick_renderer() -> None:
    """EGL first (GPU, headless); OSMesa (software) as fallback. Recorded in status.json."""
    for gl in ("egl", "osmesa"):
        ENV.update(MUJOCO_GL=gl, PYOPENGL_PLATFORM=gl)
        if gl == "osmesa":
            sh("apt-get -qq update && apt-get -qq install -y libosmesa6-dev > /dev/null", check=False)
        rc = sh("uv run --frozen python -c \"import mujoco, numpy as np; m = mujoco.MjModel.from_xml_string("
                "'<mujoco><worldbody><light pos=\\\"0 0 1\\\"/><geom size=\\\"0.1\\\"/></worldbody></mujoco>'); "
                "r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); mujoco.mj_forward(m, d); "
                "r.update_scene(d); print('render ok', r.render().shape)\"", check=False)
        if rc == 0:
            STATUS["renderer"] = gl
            return
    STATUS["renderer"] = "none"


def main() -> None:
    os.makedirs(W, exist_ok=True)
    save_status()
    unpack_bundle()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False, log="setup.log")
    sh("pip install -q uv", log="setup.log")
    sh("uv sync --frozen --extra sim", log="setup.log")
    sh("uv run --frozen python -c \"import sys, torch, lerobot; print(sys.version); print('torch', torch.__version__, "
       "'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); "
       "print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); "
       "x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16); print('bf16 matmul ok', (x @ x).float().abs().mean().item())\"",
       log="setup.log")
    pick_renderer()
    # hf-libero asks an interactive question on first import when ~/.libero/config.yaml is missing
    # (libero/libero/__init__.py); answering "N" writes its default paths. No TTY on Kaggle -> EOFError.
    sh("echo N | uv run --frozen python -c 'import libero.libero as l; print(\"libero config:\", l.config_file)'",
       check=False, log="setup.log")

    if MODE == "check":
        sh("uv run --frozen python scripts/rollout_libero.py --checkpoint pretrained --out results/baseline --smoke",
           check=False, log="check.log")
        for src, dst in ((f"{REPO}/results/baseline/rollouts_smoke.json", "rollouts_smoke.json"),
                         (f"{REPO}/reports/figures/baseline/orientation_check.png", "orientation_check.png")):
            if os.path.exists(src):
                shutil.copy(src, f"{W}/{dst}")
        # precision variants (T4 = sm_75: no bf16 tensor cores; fp16 tensor cores)
        for name, flags in (("native_no", "--policy-dtype native --mixed-precision no"),
                            ("fp32_fp16amp", "--policy-dtype float32 --mixed-precision fp16"),
                            ("fp32_no", "--policy-dtype float32 --mixed-precision no"),
                            ("native_fp16amp", "--policy-dtype native --mixed-precision fp16")):
            sh(f"uv run --frozen python scripts/train.py --out /tmp/runs/t_{name} --steps 30 --batch-size 32 "
               f"--log-freq 10 --eval-steps 30 --save-freq 30 --max-eval-samples 64 --label t_{name} {flags}",
               check=False, log=f"timing_{name}.log")
            src = f"/tmp/runs/t_{name}_robotboot/losses.jsonl"
            if os.path.exists(src):
                shutil.copy(src, f"{W}/timing_{name}.jsonl")
            shutil.rmtree(f"/tmp/runs/t_{name}", ignore_errors=True)
    elif MODE == "spec06":
        sh("bash kaggle/finetune.sh", log="spec06.log")
        shutil.rmtree(f"{W}/outputs", ignore_errors=True)  # already inside robotboot_spec06.zip
    elif MODE == "spec07":
        groups = [g.split() for g in RUN_IDS.split("|") if g.strip()]
        if len(groups) == 1:
            ENV["RUN_IDS"] = " ".join(groups[0])
            sh("bash kaggle/demo_efficiency.sh", log="spec07.log")
        else:
            failed = parallel([("bash kaggle/demo_efficiency.sh", {"RUN_IDS": " ".join(g), "SKIP_ZIP": "1",
                                                                    "SKIP_ROLLOUTS": "1",
                                                                    "RUNS": f"/tmp/robotboot_runs_gpu{i}"})
                               for i, g in enumerate(groups)], "spec07")
            trained = [r for g in groups for r in g
                       if os.path.exists(f"{W}/outputs/demo_efficiency/{r}/best/pretrained_model/config.json")]
            rc = rollouts(trained, f"{W}/outputs/demo_efficiency", "spec07_rollouts")
            sh("ZIP_ONLY=1 bash kaggle/demo_efficiency.sh", log="spec07.log")  # zip even if a job failed
            if failed or rc:
                STATUS["failed"] = f"spec07: training failed on gpu {failed}; rollouts rc {rc}"
                save_status()
                sys.exit(STATUS["failed"] + " (outputs kept unzipped too)")
        shutil.rmtree(f"{W}/outputs", ignore_errors=True)  # already inside robotboot_spec07_*.zip
    elif MODE == "rollouts":
        ids = RUN_IDS.replace("|", " ").split()
        for i in ids:  # link each checkpoint from the attached inputs into one root
            # attached kernel outputs or checkpoint datasets (kaggle/upload_checkpoint.sh: <id>/best/pretrained_model,
            # uploaded with --dir-mode tar; Kaggle may or may not extract the tar, so accept both forms)
            found = glob.glob(f"/kaggle/input/**/{i}/best/pretrained_model", recursive=True)
            if not found:
                tars = glob.glob(f"/kaggle/input/**/{i}.tar", recursive=True)
                for t in tars[:1]:
                    os.makedirs("/tmp/ckpt_x", exist_ok=True)
                    subprocess.run(["tar", "-xf", t, "-C", "/tmp/ckpt_x"], check=True)
                found = glob.glob(f"/tmp/ckpt_x/**/{i}/best/pretrained_model", recursive=True) or \
                    [os.path.dirname(c) for c in glob.glob(f"/tmp/ckpt_x/**/config.json", recursive=True)
                     if f"/{i}" in c]
            STATUS.setdefault("checkpoints", {})[i] = found
            if len(found) != 1:
                save_status()
                sys.exit(f"{i}: expected 1 checkpoint under /kaggle/input, found {found}")
            os.makedirs(f"/tmp/ckpts/{i}/best", exist_ok=True)
            os.symlink(found[0], f"/tmp/ckpts/{i}/best/pretrained_model")
        save_status()
        if rollouts(ids, "/tmp/ckpts", "rollouts"):
            STATUS["failed"] = f"rollouts: no result for {STATUS['rollouts_missing']}"
            save_status()
            sys.exit(STATUS["failed"])
    elif MODE == "ptiming":
        parallel([(f"uv run --frozen python scripts/train.py --out /tmp/runs/p{i} --subset 0:5 --steps 40 "
                   f"--batch-size 32 --log-freq 10 --eval-steps 40 --save-freq 40 --max-eval-samples 64 "
                   f"--label p{i}", {}) for i in range(2)], "ptiming")
        for i in range(2):
            src = f"/tmp/runs/p{i}_robotboot/losses.jsonl"
            if os.path.exists(src):
                shutil.copy(src, f"{W}/ptiming_gpu{i}.jsonl")
    else:
        sys.exit(f"unknown MODE {MODE}")
    STATUS["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save_status()


if __name__ == "__main__":
    main()
