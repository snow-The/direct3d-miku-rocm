#!/usr/bin/env python3
"""miku_monitor.py — run one MIKU inference command with a memory guard + peak VRAM/RAM logging.

Usage: miku_monitor.py <outdir> -- <args passed to scripts/run_miku.sh>...
Writes <outdir>/run.log, <outdir>/monitor.json.
Guard: if MemAvailable stays below GUARD_AVAIL_MB or SwapFree below GUARD_SWAP_MB for 2 consecutive samples, the
whole process group is terminated (SIGTERM then SIGKILL after 5 s) and monitor.json records guard_triggered=true,
so the host desktop cannot be swapped to death again.
"""
import subprocess, time, threading, os, json, sys, signal

args = sys.argv[1:]
outdir = args[0]
assert args[1] == "--"
extra = args[2:]
os.makedirs(outdir, exist_ok=True)
GUARD_AVAIL_MB = int(os.environ.get("MIKU_GUARD_AVAIL_MB", "1800"))
GUARD_SWAP_MB = int(os.environ.get("MIKU_GUARD_SWAP_MB", "900"))
peak = {"vram_used_mb": 0, "ram_used_mb": 0, "min_free_mb": 10**9, "min_avail_mb": 10**9, "min_swap_free_mb": 10**9, "samples": 0, "guard_triggered": False, "guard_reason": None, "timeline": []}
stop = threading.Event()
state = {"child": None}


def meminfo():
    d = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        d[k] = int(v.split()[0]) // 1024  # MB
    return d


def poll():
    strikes = 0
    last_log = 0
    while not stop.is_set():
        try:
            vram_python = os.environ.get("MIKU_VRAM_PYTHON", sys.executable)
            out = subprocess.run(
                [vram_python, "-c", "import torch;f,t=torch.cuda.mem_get_info();print(int((t-f)/1048576), int(f/1048576))"],
                capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                parts = out.split()
                if len(parts) >= 2:
                    used, free = int(parts[0]), int(parts[1])
                    peak["vram_used_mb"] = max(peak["vram_used_mb"], used)
                    peak["min_free_mb"] = min(peak["min_free_mb"], free)
                    peak["samples"] += 1
        except Exception:
            pass
        try:
            mi = meminfo()
            ram_used = (mi["MemTotal"] - mi["MemAvailable"]) // 1024
            peak["ram_used_mb"] = max(peak["ram_used_mb"], ram_used)
            peak["min_avail_mb"] = min(peak["min_avail_mb"], mi["MemAvailable"])
            peak["min_swap_free_mb"] = min(peak["min_swap_free_mb"], mi["SwapFree"])
            bad = mi["MemAvailable"] < GUARD_AVAIL_MB or mi["SwapFree"] < GUARD_SWAP_MB
            strikes = strikes + 1 if bad else 0
            now = time.time()
            if now - last_log > 15:
                last_log = now
                peak["timeline"].append({"t": round(now - state.get("t0", now), 1), "avail_mb": mi["MemAvailable"], "swap_free_mb": mi["SwapFree"], "vram_used_mb": peak["vram_used_mb"]})
            if strikes >= 2 and not peak["guard_triggered"]:
                peak["guard_triggered"] = True
                peak["guard_reason"] = f"MemAvailable={mi['MemAvailable']}MB (<{GUARD_AVAIL_MB}) or SwapFree={mi['SwapFree']}MB (<{GUARD_SWAP_MB}) at t={round(now - state.get('t0', now),1)}s"
                ch = state.get("child")
                if ch is not None:
                    try:
                        os.killpg(os.getpgid(ch.pid), signal.SIGTERM)
                    except Exception:
                        pass
                    time.sleep(5)
                    try:
                        os.killpg(os.getpgid(ch.pid), signal.SIGKILL)
                    except Exception:
                        pass
        except Exception:
            pass
        time.sleep(1.0)


th = threading.Thread(target=poll, daemon=True)
th.start()
t = time.time()
state["t0"] = t
env = dict(os.environ)
env.setdefault("MIKU_CHECKPOINT_DIR", os.path.join(os.path.expanduser("~"), "models", "MIKU-checkpoints"))
env.setdefault("MIKU_PYTHON", sys.executable)
env.setdefault("PYTHONPATH", os.environ.get("MIKU_PYTHONPATH", os.getcwd()))
env.setdefault("HF_HUB_OFFLINE", "1")
env.setdefault("TRANSFORMERS_OFFLINE", "1")
env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
env.setdefault("OMP_NUM_THREADS", "8")
env.setdefault("MKL_NUM_THREADS", "8")
env.setdefault("OPENBLAS_NUM_THREADS", "8")
cmd = ["bash", "scripts/run_miku.sh"] + extra
with open(os.path.join(outdir, "run.log"), "w") as f:
    child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=os.environ.get("MIKU_ROOT", os.getcwd()), start_new_session=True)
    state["child"] = child
    rc = child.wait()
stop.set()
th.join(timeout=3)
peak.update({"rc": rc, "wall_s": round(time.time() - t, 1), "args": extra})
open(os.path.join(outdir, "monitor.json"), "w").write(json.dumps(peak, indent=1))
print("MONITOR", json.dumps({k: v for k, v in peak.items() if k != "timeline"}), flush=True)
