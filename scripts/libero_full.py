#!/usr/bin/env python3
"""Manage the two-checkpoint LIBERO-2000 evaluation on this Linux H800 host."""
import argparse
import collections
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "outputs/libero_full_dualview"
RUNTIME = RUN / "runtime"
OWNER = RUNTIME / "owner.json"
PROGRESS = RUN / "progress.json"
COSFT = "SPAR-9B-CoSFT"
RL = "SPAR-9B-RL-LIBERO-Fast"
PORTS = {COSFT: 18240, RL: 18241}
GROUPS = {"cosft_fast": (COSFT, "fast"), "cosft_think": (COSFT, "think"), "rl_fast": (RL, "fast")}
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
JOBS = [(suite, task) for task in range(10) for suite in SUITES]
TRIALS = 50
TARGET = len(JOBS) * TRIALS
LOCAL_DEPS = REPO.parent / "Fast-RUA"
LIBERO = Path(os.environ.get("LIBERO_REPO", LOCAL_DEPS / "src/LIBERO")).resolve()
SIM_PYTHON = Path(os.environ.get("SIM_PYTHON", LOCAL_DEPS / "envs/libero/bin/python"))
MESA = Path(os.environ.get("MESA_DIR", LOCAL_DEPS / "envs/mesa"))
VLLM = Path(os.environ.get("VLLM_BIN", "/home/tione/notebook/Miniconda/envs/spar/bin/vllm"))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def progress(state, detail=None):
    groups = {}
    for group in GROUPS:
        by_suite = {}
        for suite in SUITES:
            paths = (RUN / group / suite).glob("task_[0-9][0-9]/trial_[0-9][0-9][0-9]/episode.json")
            by_suite[suite] = sum(1 for _ in paths)
        groups[group] = {"completed": sum(by_suite.values()), "target": TARGET, "by_suite": by_suite}
    return {
        "state": state, "as_of_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "completed": sum(g["completed"] for g in groups.values()), "target": TARGET * len(GROUPS),
        "groups": groups, "detail": detail,
    }


def session_members(owner):
    """Only signal members of the detached session carrying this launch's unique token."""
    if not owner:
        return []
    tag = f"SPAR_LIBERO_LAUNCH={owner['token']}".encode()
    members = []
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            # Fields after the parenthesized comm start with state, ppid, pgrp, session.
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) != owner["pid"] or fields[0] == "Z":
                continue
            if tag in (entry / "environ").read_bytes().split(b"\0"):
                members.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return members


def terminate(owner, exclude=None):
    for sig, grace in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
        deadline = time.monotonic() + grace
        pids = set(session_members(owner)) - {exclude}
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        while time.monotonic() < deadline:
            if not set(session_members(owner)) - {exclude}:
                return
            time.sleep(.2)
    raise RuntimeError("Could not stop all owned processes. Check status before resuming.")


def clear_partial(group, suite, task):
    directory = RUN / group / suite / f"task_{task:02d}"
    for path in directory.glob(".trial_[0-9][0-9][0-9]-*"):
        shutil.rmtree(path)


def task_summary(group, suite, task):
    return RUN / group / "tasks" / f"{suite}_task_{task:02d}.json"


def sim_environment():
    base = LIBERO / "libero/libero"
    config = {"benchmark_root": base, "bddl_files": base / "bddl_files", "init_states": base / "init_files",
              "datasets": base / "datasets", "assets": base / "assets"}
    (RUNTIME / "config.yaml").write_text("".join(f"{key}: {json.dumps(str(val))}\n" for key, val in config.items()))
    return {
        **os.environ, "LIBERO_CONFIG_PATH": str(RUNTIME), "XDG_RUNTIME_DIR": str(RUNTIME),
        "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "EGL_PLATFORM": "device", "MUJOCO_EGL_DEVICE_ID": "0",
        "LIBGL_ALWAYS_SOFTWARE": "1", "GALLIUM_DRIVER": "llvmpipe", "LP_NUM_THREADS": "1",
        "LIBGL_DRIVERS_PATH": str(MESA / "lib/dri"),
        "__EGL_VENDOR_LIBRARY_FILENAMES": str(MESA / "share/glvnd/egl_vendor.d/50_mesa.json"),
        "LD_LIBRARY_PATH": str(MESA / "lib") + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
        "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
    }


def start_server(model):
    port = PORTS[model]
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use")
    checkpoint = REPO / "checkpoints" / model
    env = {
        **os.environ, "PATH": str(VLLM.parent) + os.pathsep + os.environ["PATH"], "CUDA_VISIBLE_DEVICES": "0",
        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "2", "MAX_JOBS": "4",
    }
    cmd = [str(VLLM), "serve", str(checkpoint), "--served-model-name", model, "--host", "127.0.0.1",
           "--port", str(port), "--dtype", "bfloat16", "--max-model-len", "32768", "--max-num-seqs", "8",
           "--max-num-batched-tokens", "4096", "--gpu-memory-utilization", "0.42", "--enable-prefix-caching",
           "--mamba-cache-mode", "align", "--mm-processor-cache-gb", "6",
           "--limit-mm-per-prompt", '{"image":{"count":70,"width":512,"height":512},"video":0}',
           "--compilation-config", '{"cudagraph_capture_sizes":[1,2,4,8]}',
           "--kernel-config", '{"enable_flashinfer_autotune":false}', "--disable-uvicorn-access-log"]
    with (RUN / f"server-{model}.log").open("a") as log:
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + 600
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with local.open(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                if any(m["id"] == model and Path(m["root"]).resolve() == checkpoint for m in json.load(response)["data"]):
                    return proc
        except (OSError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError(f"{model} startup failed. See server-{model}.log")


def start_task(group, suite, task, env):
    model, mode = GROUPS[group]
    summary = task_summary(group, suite, task)
    clear_partial(group, suite, task)
    cmd = [str(SIM_PYTHON), "-u", str(REPO / "examples/eval/eval_libero.py"), "--backend", "http",
           "--base-url", f"http://127.0.0.1:{PORTS[model]}/v1", "--served-name", model, "--mode", mode,
           "--libero-repo", str(LIBERO), "--suites", suite, "--task-ids", str(task), "--trials-per-task", str(TRIALS),
           "--max-turns", "35", "--temperature", "0", "--camera-size", "512", "--resume",
           "--artifact-dir", str(RUN / group), "--out", str(summary.with_suffix(".partial"))]
    with summary.with_suffix(".log").open("a") as log:
        print(f"\n[{datetime.now(timezone.utc).isoformat()}] {group} {suite} task {task}", file=log, flush=True)
        return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)


def evaluate():
    queues = {}
    for group in GROUPS:
        (RUN / group / "tasks").mkdir(parents=True, exist_ok=True)
        queues[group] = collections.deque(job for job in JOBS if not task_summary(group, *job).exists())
    env = sim_environment()
    servers = {}
    for model in PORTS:
        if any(queues[g] for g in GROUPS if GROUPS[g][0] == model):
            write_json(PROGRESS, progress("starting", model))
            servers[model] = start_server(model)

    active = {}
    failures = collections.Counter()
    last_update = 0
    while any(queues.values()) or active:
        for model, proc in servers.items():
            if proc.poll() is not None:
                raise RuntimeError(f"{model} stopped unexpectedly. See server-{model}.log")
        for key, proc in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            del active[key]
            group, suite, task = key
            summary = task_summary(*key)
            if code == 0:
                partial = summary.with_suffix(".partial")
                rows = json.loads(partial.read_text())["episodes"]
                if {(r["suite"], r["task_id"], r["trial_id"]) for r in rows} != {(suite, task, t) for t in range(TRIALS)}:
                    raise RuntimeError(f"Incomplete task summary: {partial}")
                partial.replace(summary)
            else:
                failures[key] += 1
                if failures[key] >= 3:
                    raise RuntimeError(f"Task exited with {code} repeatedly. See {summary.with_suffix('.log')}")
                queues[group].append((suite, task))
        for group, queue in queues.items():
            slots = 4 - sum(g == group for g, _, _ in active)
            for _ in range(min(slots, len(queue))):
                key = (group, *queue.popleft())
                active[key] = start_task(*key, env)
        if time.monotonic() - last_update > 10:
            write_json(PROGRESS, progress("running"))
            last_update = time.monotonic()
        if active:
            time.sleep(2)

    for group, (model, mode) in GROUPS.items():
        rows = [r for job in JOBS for r in json.loads(task_summary(group, *job).read_text())["episodes"]]
        by_suite = {suite: sum(r["success"] for r in rows if r["suite"] == suite) for suite in SUITES}
        write_json(RUN / group / "summary.json", {"model": model, "mode": mode, "total_episodes": len(rows),
                   "total_success": sum(by_suite.values()), "overall_sr_pct": 100 * sum(by_suite.values()) / len(rows),
                   "success_by_suite": by_suite, "episodes": rows})


def supervise():
    owner = {"pid": os.getpid(), "token": os.environ["SPAR_LIBERO_LAUNCH"]}
    for attempt in range(2):
        try:
            evaluate()
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
            traceback.print_exc()
            if attempt:
                write_json(PROGRESS, progress("failed", str(exc)))
                return 1
        else:
            write_json(PROGRESS, progress("complete"))
            return 0
        finally:
            terminate(owner, exclude=os.getpid())


def control(action):
    RUNTIME.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (RUNTIME / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        owner = json.loads(OWNER.read_text()) if OWNER.exists() else {}
        members = session_members(owner)
        running = owner.get("pid") in members
        prev = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {"state": "paused"}
        if action == "status":
            state = prev["state"]
            if not running and state in ("running", "starting"):
                state = "interrupted"
            print(json.dumps(progress(state, prev.get("detail")), indent=2))
            return
        if action == "stop":
            terminate(owner)
            for group in GROUPS:
                for job in JOBS:
                    clear_partial(group, *job)
            report = progress("complete" if prev["state"] == "complete" else "paused")
            write_json(PROGRESS, report)
            print(f"{report['state']}: {report['completed']}/{report['target']} committed episodes")
            return
        if running:
            print("Already running")
            return
        terminate(owner)
        if prev["state"] == "complete":
            print("Evaluation complete")
            return
        token = uuid.uuid4().hex
        write_json(PROGRESS, progress("starting"))
        with (RUN / "supervisor.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "_run"],
                                    env={**os.environ, "SPAR_LIBERO_LAUNCH": token}, start_new_session=True,
                                    cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        write_json(OWNER, {"pid": proc.pid, "token": token})
        print(f"Started supervisor {proc.pid}; resuming from {RUN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("resume", "stop", "status", "_run"))
    action = parser.parse_args().action
    if action == "_run":
        sys.exit(supervise())
    control(action)
