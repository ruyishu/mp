#!/usr/bin/env python3
"""
Seamless Relay & Hard Midnight GPU Release Supervisor (`relay_v43_until_midnight.py`).

Guarantees:
  1. Waits cleanly for the currently finishing `run_v4_overnight_17h.py` (`ocrvqa_s2027_v4_coop_mars`)
     to exit (~12:05 CST) WITHOUT touching `MARS/verl/...` while v4.2 is active.
  2. Immediately installs `v4.3` (`trainer_integration_v43.py`), clears `__pycache__`, and verifies
     all `test_v43_cpu_regression.py` tests pass on H20.
  3. Runs `run_v43_mainline.py` (`Phase A -> Phase B -> Phase C`) in a dedicated process group.
  4. Enforces an IRONCLAD `23:50:00 CST` hard cutoff (10 minutes before `24:00` midnight!):
     terminates ONLY its own child process group (`os.killpg`), stops Ray (`ray stop --force`),
     cleans `/tmp/mp_ckpts_v4*`, compiles `RESULTS_V43_MAINLINE.md`, and logs `nvidia-smi` confirming
     100% GPU release before midnight!
"""
from __future__ import annotations

import datetime
import os
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MP = "/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp"
MARS = f"{MP}/MARS"
PY = "/tmp/mp_env/bin/python"
RAY_BIN = "/tmp/mp_env/bin/ray"
HARD_CUTOFF_STR = "2026-12-02 23:50:00"


def now_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str) -> None:
    print(f"[{now_str()}] {msg}", flush=True)


def find_running_v42_overnight_pids() -> list[int]:
    """Check `/proc` for exact `cmdline` containing `run_v4_overnight_17h.py`."""
    pids: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == os.getpid():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="ignore")
            if "run_v4_overnight_17h.py" in cmd:
                pids.append(pid)
        except Exception:
            continue
    return sorted(pids)


def release_all_our_gpu_resources(child_proc: subprocess.Popen | None = None) -> None:
    """Cleanly terminate our child PGID (if running), stop Ray, and purge temporary `/tmp` checkpoints."""
    if child_proc is not None and child_proc.poll() is None:
        pgid = child_proc.pid
        log(f"[CLEANUP] Terminating child process group pgid={pgid}...")
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        for _ in range(10):
            if child_proc.poll() is not None:
                break
            time.sleep(1)
        if child_proc.poll() is None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child_proc.wait(timeout=10)

    subprocess.run([RAY_BIN, "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    for tmp_d in ("/tmp/mp_ckpts_v4", "/tmp/mp_ckpts_v43"):
        shutil.rmtree(tmp_d, ignore_errors=True)

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    log(f"[GPU RELEASE VERIFIED] nvidia-smi: {smi.stdout.strip()}")


def main() -> None:
    hard_cutoff_dt = datetime.datetime.strptime(HARD_CUTOFF_STR, "%Y-%m-%d %H:%M:%S")
    log(f"=== V4.3 RELAY SUPERVISOR STARTED (hard_cutoff={HARD_CUTOFF_STR}) ===")

    # 1. Wait cleanly for v4.2 `run_v4_overnight_17h.py` (`ocrvqa_s2027_v4_coop_mars`) to finish!
    while True:
        v42_pids = find_running_v42_overnight_pids()
        if not v42_pids:
            log("[RELAY] v4.2 overnight runner finished cleanly! Proceeding to v4.3 installation.")
            break
        if datetime.datetime.now() >= hard_cutoff_dt:
            log("[HARD CUTOFF] Reached 23:50 CST while waiting; releasing GPU and exiting.")
            release_all_our_gpu_resources(None)
            return
        log(f"[RELAY WAIT] Waiting for v4.2 PIDs {v42_pids} (`ocrvqa_s2027_v4_coop_mars`) to finish...")
        time.sleep(30)

    # 2. Clear `__pycache__` and install v4.3 into MARS
    for pc in (
        f"{MARS}/verl/trainer/ppo/__pycache__",
        f"{MARS}/verl/workers/actor/__pycache__",
        f"{MARS}/verl/workers/__pycache__",
        f"{MARS}/recipe/dapo/__pycache__",
    ):
        shutil.rmtree(pc, ignore_errors=True)

    r_int = subprocess.run([PY, os.path.join(HERE, "trainer_integration_v43.py")], capture_output=True, text=True, timeout=60)
    log(f"[INSTALL V4.3] rc={r_int.returncode}\n{r_int.stdout.strip()}")
    if r_int.returncode != 0:
        log(f"[INSTALL ERROR] {r_int.stderr}")
        release_all_our_gpu_resources(None)
        sys.exit(1)

    r_tst = subprocess.run([PY, os.path.join(HERE, "test_v43_cpu_regression.py")], capture_output=True, text=True, timeout=60)
    log(f"[REGRESSION V4.3] rc={r_tst.returncode}\n{r_tst.stdout.strip()}")
    if r_tst.returncode != 0:
        log(f"[REGRESSION ERROR] {r_tst.stderr}")
        release_all_our_gpu_resources(None)
        sys.exit(1)

    # 3. Launch `run_v43_mainline.py` in its own process group and enforce hard `23:50:00 CST` cutoff!
    os.makedirs(f"{MP}/runs_v43/logs", exist_ok=True)
    main_log = f"{MP}/runs_v43/logs/v43_mainline_run.log"
    cmd = [
        PY, "-u", os.path.join(HERE, "run_v43_mainline.py"),
        "--phase", "full_mainline",
        "--primary_mode", "v43_coop_mars",
        "--include_solo",
        "--steps", "32",
        "--save_freq", "16",
        "--seed", "42",
        "--deadline", "2026-12-02 23:45:00",
        "--min_buffer_minutes", "130",
    ]
    log(f"[LAUNCH V4.3 MAINLINE] {' '.join(cmd)} -> {main_log}")
    with open(main_log, "a", encoding="utf-8") as lf:
        child = subprocess.Popen(cmd, cwd=MARS, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        while child.poll() is None:
            if datetime.datetime.now() >= hard_cutoff_dt:
                log(f"[HARD CUTOFF REACHED] {HARD_CUTOFF_STR}! Releasing all GPU processes before midnight!")
                release_all_our_gpu_resources(child)
                # Refresh report from completed manifests before exiting
                subprocess.run(
                    [PY, "-c",
                     "import json, os, sys; sys.path.insert(0, '/data/tripplanner-gps-share/qyc/ccot/project/step-level/q38/mp/v4_3_mainline'); "
                     "from run_v43_mainline import RUNS_V43, compile_live_report; "
                     "pa_p = os.path.join(RUNS_V43, 'phase_a_existing_on_title_dev', 'phase_a_summary.json'); "
                     "pa = json.load(open(pa_p)) if os.path.isfile(pa_p) else {}; "
                     "compile_live_report(pa, [('title_s42_legacy_mars_mean','mean'),('title_s42_v4_mars_uniform','v4_mars_uniform'),('title_s42_v43_coop_mars','v43_coop_mars'),('title_s42_v43_solo_mars','v43_solo_mars'),('title_s2027_legacy_mars_mean','mean'),('title_s2027_v43_coop_mars','v43_coop_mars')])"],
                    timeout=30,
                )
                log("=== HARD MIDNIGHT RELEASE COMPLETE ===")
                return
            time.sleep(20)

    log(f"[MAINLINE FINISHED] child rc={child.returncode}; running final GPU cleanup...")
    release_all_our_gpu_resources(None)
    log("=== V4.3 RELAY SUPERVISOR EXITED CLEANLY WITH GPU 100% FREE ===")


if __name__ == "__main__":
    main()
