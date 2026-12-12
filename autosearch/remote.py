"""Read only the needed columns of a remote ROOT file, piece by piece, without downloading the file.
A ROOT file stores each column separately, so a selection that needs 12 of 140 columns transfers about a tenth
of the bytes. Each piece is a range of events; a failed or frozen piece is asked for again."""
import time, uproot


def iterate(url, tree, branches, step=200_000, timeout=45, max_tries=60, start=0, progress=None):
    n_total, pos, tries = None, start, 0
    while n_total is None or pos < n_total:
        try:
            f = uproot.open(url, timeout=timeout, handler=uproot.source.http.HTTPSource, num_workers=4)
            t = f[tree]
            n_total = t.num_entries
            keys = set(t.keys()); br = [b for b in branches if b in keys]
            while pos < n_total:
                stop = min(pos + step, n_total)
                arr = t.arrays(br, entry_start=pos, entry_stop=stop)
                yield arr, keys, pos, n_total
                pos = stop; tries = 0
                if progress: progress(pos, n_total)
        except Exception as exc:
            tries += 1
            if tries > max_tries:
                raise
            time.sleep(min(5 * tries, 60))
