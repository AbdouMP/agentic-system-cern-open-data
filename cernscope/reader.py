"""Signal reader.

A "signal" here is a map of observed photon pairs: pair mass (GeV) along one axis, pair momentum (GeV) along the other,
one count per cell. Nothing is smoothed and nothing is subtracted: every number is a count of real collision events.

Two sources:
  load_bundled(name)   the two 13 TeV maps shipped with the package (ATLAS 2015+2016, CMS 2016), cells of 0.25 GeV
  read_tables(folder)  any folder of reduced tables (*.npz with "rows" and "cols", made by the readers in autosearch/)
"""
import glob, os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BUNDLED = {"atlas": "atlas_2015_2016.npz", "cms": "cms_2016.npz"}


class Signal:
    """Observed pairs on a grid: counts[i, j] = pairs with pair momentum in bin i and mass in bin j."""

    def __init__(self, counts, mass_lo, ptpair_lo, mass_step, ptpair_step, label):
        self.counts = np.asarray(counts, dtype=np.int64)
        self.mass_lo = np.asarray(mass_lo, dtype=float); self.ptpair_lo = np.asarray(ptpair_lo, dtype=float)
        self.mass_step = float(mass_step); self.ptpair_step = float(ptpair_step); self.label = str(label)

    @property
    def total_pairs(self):
        return int(self.counts.sum())

    def spectrum(self, mass_min, mass_max, bin_gev=1.0, ptpair_min=0.0, ptpair_max=None):
        """Observed pairs per mass bin, for pairs with ptpair_min <= pair momentum < ptpair_max.
        Returns (lower edges in GeV, pairs per bin). Bins are separate: no sliding window, no smoothing."""
        ptpair_max = self.ptpair_lo[-1] + self.ptpair_step if ptpair_max is None else ptpair_max
        rows = (self.ptpair_lo >= ptpair_min - 1e-9) & (self.ptpair_lo + self.ptpair_step <= ptpair_max + 1e-9)
        fine = self.counts[rows].sum(axis=0)
        k = max(1, int(round(bin_gev / self.mass_step)))                      # whole number of fine cells per bin
        first = int(np.searchsorted(self.mass_lo, mass_min - 1e-9))
        n = int((min(mass_max, self.mass_lo[-1] + self.mass_step) - self.mass_lo[first]) / (k * self.mass_step) + 1e-9)
        if n < 1: return np.zeros(0), np.zeros(0, dtype=np.int64)
        y = fine[first:first + n * k].reshape(n, k).sum(axis=1)
        return self.mass_lo[first] + np.arange(n) * k * self.mass_step, y


def load_bundled(name):
    """name: "atlas" or "cms". Real data, 13 TeV photon pairs, mass 60-1000 GeV, pair momentum 0-250 GeV."""
    d = np.load(os.path.join(DATA, BUNDLED[name]), allow_pickle=False)
    return Signal(d["counts"], d["mass_lo"], d["ptpair_lo"], d["mass_step"], d["ptpair_step"], d["label"])


def read_tables(folder, label=None, mass_range=(60.0, 1000.0), ptpair_max=250.0, step=0.25, where=None):
    """Read every reduced table (*.npz) of a folder and fill a Signal.
    Each table holds "rows" (one row per photon pair) and "cols" (column names, including "mass" and "ptpair").
    where: optional function(table_as_dict_of_columns) -> boolean mask, to apply a selection of your own."""
    edges_m = np.arange(mass_range[0], mass_range[1] + step / 2, step); edges_p = np.arange(0.0, ptpair_max + step / 2, step)
    grid = np.zeros((len(edges_p) - 1, len(edges_m) - 1), dtype=np.int64); files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    if not files: raise FileNotFoundError("no *.npz tables in " + folder)
    for f in files:
        d = np.load(f, allow_pickle=True); rows = d["rows"]
        if rows.ndim != 2 or not len(rows): continue
        cols = {str(c): rows[:, i] for i, c in enumerate(d["cols"])}
        keep = np.ones(len(rows), dtype=bool) if where is None else np.asarray(where(cols), dtype=bool)
        h, _, _ = np.histogram2d(cols["ptpair"][keep], cols["mass"][keep], bins=[edges_p, edges_m]); grid += h.astype(np.int64)
    return Signal(grid, edges_m[:-1], edges_p[:-1], step, step, label or os.path.basename(os.path.normpath(folder)))
