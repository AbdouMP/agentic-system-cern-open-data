"""Download one file in parallel pieces. Each piece is a separate range request with a short timeout, so a
frozen connection only costs that piece, which is asked for again. Pieces already on disk are kept, so the
download can be interrupted and resumed. Returns True when the whole file is in place."""
import os, sys, time, threading, urllib.request

CHUNK = 4 * 1024 * 1024


def _size(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "literature-review-client"})
    with urllib.request.urlopen(req, timeout=40) as r:
        cr = r.headers.get("Content-Range", "")
        return int(cr.split("/")[-1]) if "/" in cr else int(r.headers.get("Content-Length", 0))


def fetch(url, dest, size=None, workers=8, max_minutes=600):
    if not size:
        for _ in range(10):
            try:
                size = _size(url); break
            except Exception:
                time.sleep(5)
        if not size:
            return False
    nchunk = (size + CHUNK - 1) // CHUNK
    mark = dest + ".parts"
    done = set()
    if os.path.exists(mark) and os.path.exists(dest) and os.path.getsize(dest) == size:
        done = {int(x) for x in open(mark).read().split()}
    else:
        with open(dest, "wb") as f:
            f.truncate(size)
        open(mark, "w").close()
    todo = [i for i in range(nchunk) if i not in done]
    lock = threading.Lock()
    t_end = time.time() + max_minutes * 60

    def work():
        while time.time() < t_end:
            with lock:
                if not todo:
                    return
                i = todo.pop()
            a = i * CHUNK; b = min(a + CHUNK, size) - 1
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "literature-review-client"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError("short read")
                with lock:
                    with open(dest, "r+b") as f:
                        f.seek(a); f.write(data)
                    with open(mark, "a") as f:
                        f.write(f"{i}\n")
            except Exception:
                with lock:
                    todo.insert(0, i)
                time.sleep(2)

    th = [threading.Thread(target=work, daemon=True) for _ in range(workers)]
    [t.start() for t in th]; [t.join() for t in th]
    ok = len(open(mark).read().split()) >= nchunk
    if ok:
        os.remove(mark)
    return ok


if __name__ == "__main__":
    t0 = time.time(); ok = fetch(sys.argv[1], sys.argv[2])
    print("ok" if ok else "FAILED", os.path.getsize(sys.argv[2]) / 1e6, "MB in", round(time.time() - t0), "s")
