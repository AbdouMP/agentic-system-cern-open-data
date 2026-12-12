"""Automated search runner: for every unit (one remote file + one channel)
      download -> reduce -> save the reduced table -> delete the download.
The ledger (out/auto/ledger.jsonl) records what was done, so the run can be stopped and resumed.
Only reduced tables are kept: out/auto/<channel>/<file>.npz

usage: run.py <units.json> [channel ...]
units.json: list of {"channel": ..., "url": ..., "size": bytes}
"""
import os, sys, json, time, shutil, subprocess
import numpy as np
from reducers import REDUCERS

SIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(SIM, "out", "auto")
# temporary space for downloads: the SSD work volume first (keep 3 GB free there), then the internal disk (keep 6 GB free)
SCRATCHES = [("/Volumes/alpwork/scratch", 3.0), ("/path/to/local_scratch", 6.0)]


def free_gb(path):
    s = shutil.disk_usage(path)
    return s.free / 1e9


def log(entry):
    entry["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(OUT, "ledger.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry), flush=True)


def main():
    units = json.load(open(sys.argv[1]))
    want = set(sys.argv[2:])
    os.makedirs(OUT, exist_ok=True)
    for d_, _ in SCRATCHES:
        os.makedirs(d_, exist_ok=True)
    for u in units:
        ch = u["channel"]
        if want and ch not in want:
            continue
        name = os.path.basename(u["url"])
        dest = os.path.join(OUT, ch, name + ".npz")
        if os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        lock = dest + ".lock"
        try:                                   # several workers share one list: the first to create the lock takes the unit
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError:
            continue
        scratch = next((d_ for d_, keep in SCRATCHES if free_gb(d_) >= u.get("size", 0) / 1e9 + keep), None)
        if scratch is None:
            log(dict(channel=ch, file=name, status="skipped_no_space", gb=round(u.get("size", 0) / 1e9, 1),
                     free_gb=[round(free_gb(d_), 1) for d_, _ in SCRATCHES]))
            os.remove(lock)
            continue
        local = os.path.join(scratch, f"{ch}__{name}")
        t0 = time.time()
        try:
            ok = False
            # curl resumes from the current size of the partial file ("-C -"). The retry loop is here and not
            # inside curl, because curl's own --retry goes back to the offset it started from and loses progress.
            for attempt in range(400):
                r = subprocess.run(["curl", "-sL", "--fail", "-C", "-", "--speed-limit", "20000", "--speed-time", "25",
                                    "--connect-timeout", "30", "-m", "21600", "-o", local, u["url"]])
                have = os.path.getsize(local) if os.path.exists(local) else 0
                if u.get("size") and have == u["size"]:
                    ok = True; break
                if r.returncode == 0 and have > 0 and not u.get("size"):
                    ok = True; break
                if u.get("size") and have > u["size"]:
                    os.remove(local)
                time.sleep(4)
            if not ok:
                log(dict(channel=ch, file=name, status="download_failed")); continue
            t1 = time.time()
            rows, cols, n = REDUCERS[ch](local)
            np.savez_compressed(dest, rows=rows.astype(np.float32), cols=cols, n_events=n, source=u["url"])
            log(dict(channel=ch, file=name, status="done", events=int(n), kept=int(len(rows)), gb=round(os.path.getsize(local) / 1e9, 2),
                     download_s=round(t1 - t0), reduce_s=round(time.time() - t1)))
        except Exception as exc:
            log(dict(channel=ch, file=name, status="reduce_failed", error=f"{type(exc).__name__}: {str(exc)[:200]}"))
        finally:
            if os.path.exists(local):
                os.remove(local)          # the download is deleted once the reduced table is saved (or the unit failed)
            if os.path.exists(lock):
                os.remove(lock)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
