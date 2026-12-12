"""Signal viewer in the style of an oscilloscope: black screen, graticule, one coloured trace per experiment.

    python -m cernscope                         interactive window
    python -m cernscope --preset higgs          start on the Higgs boson (125 GeV)
    python -m cernscope --mode excess --save shot.png     write a picture and exit

Horizontal axis: photon-pair mass (GeV). Traces: CH1 ATLAS (yellow), CH2 CMS (cyan), CH3 your own tables (green).
COUNTS mode:  observed pairs per bin; each channel has its own vertical scale (pairs per division), zero at the bottom line.
EXCESS mode:  (observed - smooth curve) / sqrt(smooth curve), in sigma, 1 sigma per division, zero on the centre line.
              MATH (pink) = (CH1 + CH2) / sqrt(2). The curve is fitted to the window on screen, so the values are LOCAL and
              change with the window; they are a way of looking, not a measurement of significance.
Bins are always separate: nothing is smoothed.
"""
import argparse
import numpy as np
from .reader import load_bundled, read_tables

BG, SCREEN, GRAT, TEXT = "#05070a", "#010302", "#1d3b2a", "#9fb3a8"
COL = {"CH1": "#ffd60a", "CH2": "#22e3ff", "CH3": "#39ff14", "MATH": "#ff4fd8"}
BINS = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
PRESETS = {"higgs": (125.0, 60.0, 250.0), "z": (91.0, 50.0, 250.0), "196": (196.0, 120.0, 5.0), "278": (278.0, 160.0, 5.0), "full": (530.0, 940.0, 250.0)}
DIVX, DIVY = 10, 8


def nice(v):
    """Next 1-2-5 step at or above v (oscilloscope scale steps)."""
    if v <= 0: return 1.0
    e = 10.0 ** np.floor(np.log10(v))
    return float(next(s * e for s in (1, 2, 5, 10) if s * e >= v - 1e-12))


def smooth_curve(x, y, degree=4):
    """Poisson fit of exp(polynomial in log mass) to separate bins. Returns the curve, or None if there are too few bins."""
    if len(x) < 3 * (degree + 1) or y.sum() < 50: return None
    t = np.log(x); t = 2 * (t - t.min()) / max(t.max() - t.min(), 1e-9) - 1
    A = np.polynomial.legendre.legvander(t, degree)
    beta = np.linalg.lstsq(A * np.sqrt(y + 1)[:, None], np.log(y + 0.5) * np.sqrt(y + 1), rcond=None)[0]
    for _ in range(25):                                                      # Newton steps of the Poisson likelihood
        mu = np.exp(np.clip(A @ beta, -30, 30))
        step = np.linalg.lstsq(A.T @ (A * mu[:, None]) + 1e-9 * np.eye(degree + 1), A.T @ (y - mu), rcond=None)[0]
        beta = beta + step
        if np.abs(step).max() < 1e-8: break
    return np.exp(np.clip(A @ beta, -30, 30))


class Scope:
    def __init__(self, signals, centre=196.0, span=120.0, pt_min=0.0, pt_max=5.0, bin_gev=1.0, mode="counts", interactive=True):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider, Button
        self.plt = plt; self.signals = signals; self.mode = mode
        self.on = {k: True for k in list(signals) + ["MATH"]}
        self.fig = plt.figure(figsize=(13, 7.6), facecolor=BG)
        try: self.fig.canvas.manager.set_window_title("cernscope")
        except Exception: pass
        self.ax = self.fig.add_axes([0.035, 0.27, 0.615, 0.64], facecolor=SCREEN)
        self.panel = self.fig.add_axes([0.665, 0.27, 0.33, 0.64], facecolor=BG); self.panel.axis("off")
        self.fig.text(0.035, 0.945, "CERNSCOPE", color="#e8f1ec", fontsize=15, fontweight="bold", family="monospace")
        self.fig.text(0.165, 0.947, "photon pairs · CERN open data · real collision events, nothing smoothed", color=TEXT, fontsize=9, family="monospace")
        self.cursor_x = None
        def slider(y, label, lo, hi, val, step):
            a = self.fig.add_axes([0.20, y, 0.40, 0.022], facecolor="#0d1512")
            s = Slider(a, label, lo, hi, valinit=val, valstep=step, color="#2f6f4f", track_color="#0d1512")
            s.label.set_color(TEXT); s.label.set_family("monospace"); s.label.set_fontsize(8.5)
            s.valtext.set_color("#e8f1ec"); s.valtext.set_family("monospace"); s.valtext.set_fontsize(8.5)
            s.on_changed(lambda _v: self.draw()); return s
        self.s_centre = slider(0.185, "MASS POSITION (GeV)", 65, 995, centre, 0.5)
        self.s_span = slider(0.150, "MASS SPAN (GeV)", 10, 940, span, 5)
        self.s_ptmax = slider(0.115, "PAIR MOMENTUM MAX (GeV)", 1, 250, pt_max, 1)
        self.s_ptmin = slider(0.080, "PAIR MOMENTUM MIN (GeV)", 0, 249, pt_min, 1)
        self.s_bin = slider(0.045, "BIN WIDTH (GeV)", 0, len(BINS) - 1, BINS.index(bin_gev) if bin_gev in BINS else 2, 1)
        self.s_bin._format = lambda v: "%g" % BINS[int(v)]; self.s_bin.valtext.set_text("%g" % BINS[int(self.s_bin.val)])
        self.buttons = []
        def button(x, y, text, fn, colour="#e8f1ec"):
            a = self.fig.add_axes([x, y, 0.058, 0.036]); b = Button(a, text, color="#0d1512", hovercolor="#1d3b2a")
            b.label.set_color(colour); b.label.set_family("monospace"); b.label.set_fontsize(8.5)
            for sp in a.spines.values(): sp.set_edgecolor("#2a4a39")
            b.on_clicked(lambda _e: fn()); self.buttons.append(b)
        x0 = 0.675
        button(x0, 0.185, "MODE", self.toggle_mode)
        for i, k in enumerate(list(signals) + ["MATH"]): button(x0 + 0.064 * (i + 1), 0.185, k, lambda k=k: self.toggle(k), COL[k])
        for i, name in enumerate(["higgs", "z", "196", "278", "full"]): button(x0 + 0.064 * (i % 4), 0.135 - 0.05 * (i // 4), name.upper(), lambda n=name: self.preset(n))
        if interactive:
            self.fig.canvas.mpl_connect("motion_notify_event", self.on_move)
            self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    # ---- controls
    def toggle_mode(self): self.mode = "excess" if self.mode == "counts" else "counts"; self.draw()
    def toggle(self, k): self.on[k] = not self.on[k]; self.draw()
    def preset(self, name):
        c, s, p = PRESETS[name]
        for sl, v in ((self.s_centre, c), (self.s_span, s), (self.s_ptmin, 0), (self.s_ptmax, p)):
            sl.eventson = False; sl.set_val(v); sl.eventson = True
        self.draw()
    def on_key(self, e):
        if e.key == "m": self.toggle_mode()
        elif e.key in ("1", "2", "3"): k = "CH" + e.key; (k in self.on) and self.toggle(k)
        elif e.key in ("left", "right"): self.s_centre.set_val(float(np.clip(self.s_centre.val + (1 if e.key == "right" else -1) * self.s_span.val / DIVX, 65, 995)))
        elif e.key in ("up", "down"): self.s_span.set_val(float(np.clip(self.s_span.val * (0.8 if e.key == "up" else 1.25), 10, 940)))
    def on_move(self, e):
        self.cursor_x = e.xdata if e.inaxes is self.ax else None; self.draw()

    # ---- drawing
    def window(self):
        lo = max(60.0, self.s_centre.val - self.s_span.val / 2); hi = min(1000.0, self.s_centre.val + self.s_span.val / 2)
        pmin = float(self.s_ptmin.val); pmax = max(float(self.s_ptmax.val), pmin + 1)
        return lo, hi, pmin, pmax, BINS[int(self.s_bin.val)]

    def trace(self, x, y, colour, w):
        xs = np.append(x, x[-1] + w)
        for lw, al in ((7, 0.07), (3.5, 0.18), (1.25, 1.0)):                 # phosphor glow: wide faint lines under a sharp one
            self.ax.stairs(y, xs, color=colour, lw=lw, alpha=al, baseline=None)

    def draw(self):
        ax = self.ax; ax.clear(); self.panel.clear(); self.panel.axis("off"); self.panel.set_xlim(0, 1); self.panel.set_ylim(0, 1)
        lo, hi, pmin, pmax, w = self.window()
        ax.set_facecolor(SCREEN); ax.set_xlim(lo, hi); ax.set_ylim(-DIVY / 2, DIVY / 2)
        for i in range(DIVX + 1): ax.axvline(lo + (hi - lo) * i / DIVX, color=GRAT, lw=0.7, ls=(0, (1, 3)))
        for j in range(-DIVY // 2, DIVY // 2 + 1): ax.axhline(j, color=GRAT, lw=0.7, ls=(0, (1, 3)))
        ax.axhline(0, color="#2c5a41", lw=0.9); ax.axvline((lo + hi) / 2, color="#2c5a41", lw=0.9)
        for sp in ax.spines.values(): sp.set_edgecolor("#2a4a39"); sp.set_linewidth(1.2)
        ax.set_yticks([]); ax.set_xticks([lo, (lo + hi) / 2, hi]); ax.set_xticklabels(["%.4g GeV" % v for v in (lo, (lo + hi) / 2, hi)])
        ax.tick_params(colors=TEXT, labelsize=9, length=0); [t.set_family("monospace") for t in ax.get_xticklabels()]
        lines = [("MODE  " + ("COUNTS  observed pairs per bin" if self.mode == "counts" else "EXCESS  sigma against smooth curve"), "#e8f1ec"),
                 ("H     %.4g GeV/div   bin %.4g GeV" % ((hi - lo) / DIVX, w), TEXT),
                 ("PAIR MOMENTUM  %.4g to %.4g GeV" % (pmin, pmax), TEXT), ("", TEXT)]
        z = {}; cursor = []
        for k, s in self.signals.items():
            x, y = s.spectrum(lo, hi, w, pmin, pmax)
            if not len(x): continue
            total = int(y.sum())
            if self.mode == "counts":
                scale = nice(max(y.max(), 1) / (DIVY - 0.6))
                if self.on[k]: self.trace(x, y / scale - DIVY / 2, COL[k], w)
                lines += [("%s  %s" % (k, s.label), COL[k]), ("     %s pairs/div   %s pairs on screen" % (format(int(scale), ",") if scale >= 1 else "%g" % scale, format(total, ",")), COL[k] if self.on[k] else "#44524b")]
            else:
                c = smooth_curve(x + w / 2, y.astype(float))
                if c is None: lines += [("%s  too few pairs for a curve" % k, COL[k])]; continue
                z[k] = (x, (y - c) / np.sqrt(np.maximum(c, 1e-9)))
                if self.on[k]: self.trace(x, np.clip(z[k][1], -DIVY / 2, DIVY / 2), COL[k], w)
                i = int(np.argmax(z[k][1]))
                lines += [("%s  %s" % (k, s.label), COL[k]), ("     1 sigma/div  top bin %+.1f sigma at %.4g GeV" % (z[k][1][i], x[i] + w / 2), COL[k] if self.on[k] else "#44524b")]
            if self.cursor_x is not None:
                i = int(np.clip((self.cursor_x - x[0]) // w, 0, len(x) - 1))
                cursor.append((k, "%d pairs" % y[i] if self.mode == "counts" else "%+.2f sigma" % z[k][1][i], x[i]))
        if self.mode == "excess" and "CH1" in z and "CH2" in z and len(z["CH1"][0]) == len(z["CH2"][0]):
            m = (z["CH1"][1] + z["CH2"][1]) / np.sqrt(2); x = z["CH1"][0]; i = int(np.argmax(m))
            if self.on["MATH"]: self.trace(x, np.clip(m, -DIVY / 2, DIVY / 2), COL["MATH"], w)
            lines += [("MATH  (CH1 + CH2) / sqrt(2)", COL["MATH"]), ("     top bin %+.1f sigma at %.4g GeV" % (m[i], x[i] + w / 2), COL["MATH"] if self.on["MATH"] else "#44524b")]
            if self.cursor_x is not None: cursor.append(("MATH", "%+.2f sigma" % m[int(np.clip((self.cursor_x - x[0]) // w, 0, len(x) - 1))], None))
        if self.mode == "excess":
            for j in range(-DIVY // 2 + 1, DIVY // 2): ax.text(lo + (hi - lo) * 0.004, j + 0.06, "%+d σ" % j, color="#3f6b55", fontsize=7.5, family="monospace")
            lines += [("", TEXT), ("Curve fitted to this window: values are", "#6f8279"), ("local and move with the window.", "#6f8279")]
        if self.cursor_x is not None and cursor:
            ax.axvline(self.cursor_x, color="#e8f1ec", lw=0.8, alpha=0.7)
            lines += [("", TEXT), ("CURSOR  bin %.4g to %.4g GeV" % (cursor[0][2], cursor[0][2] + w), "#e8f1ec")] + [("     %s  %s" % (k, v), COL[k]) for k, v, _ in cursor]
        for i, (t, c) in enumerate(lines): self.panel.text(0.0, 0.98 - 0.052 * i, t, color=c, fontsize=8.2, family="monospace", va="top")
        self.fig.canvas.draw_idle()


def view(argv=None):
    p = argparse.ArgumentParser(prog="cernscope view", description="Oscilloscope-style viewer for photon pairs in the CERN open data")
    p.add_argument("--preset", choices=sorted(PRESETS), help="start position: higgs (125 GeV), z (91 GeV), 196, 278, full")
    p.add_argument("--mass", nargs=2, type=float, metavar=("LOW", "HIGH"), help="mass window in GeV")
    p.add_argument("--ptmin", type=float, default=None, help="lowest pair momentum in GeV")
    p.add_argument("--ptmax", type=float, default=None, help="highest pair momentum in GeV")
    p.add_argument("--bin", type=float, default=1.0, choices=BINS, help="bin width in GeV")
    p.add_argument("--mode", choices=["counts", "excess"], default="counts")
    p.add_argument("--tables", help="folder of reduced tables (*.npz) to show as CH3")
    p.add_argument("--save", help="write the screen to this picture file and exit")
    a = p.parse_args(argv)
    import matplotlib
    if a.save: matplotlib.use("Agg")
    signals = {"CH1": load_bundled("atlas"), "CH2": load_bundled("cms")}
    if a.tables: signals["CH3"] = read_tables(a.tables)
    centre, span, ptmax = PRESETS[a.preset or "196"]
    if a.mass: centre, span = (a.mass[0] + a.mass[1]) / 2, a.mass[1] - a.mass[0]
    s = Scope(signals, centre, span, a.ptmin or 0.0, a.ptmax if a.ptmax is not None else ptmax, a.bin, a.mode, interactive=not a.save)
    if a.save: s.fig.savefig(a.save, dpi=150, facecolor=BG); print("saved", a.save)
    else: s.plt.show()


def fetch_cmd(argv=None):
    p = argparse.ArgumentParser(prog="cernscope fetch", description="Read photon pairs of a CMS 2011/2012 AOD record from the CERN Open Data portal")
    p.add_argument("record", type=int, help="record number on opendata.cern.ch, for example 6005 (CMS Run2012B DoublePhoton)")
    p.add_argument("dest", help="folder for the reduced tables")
    p.add_argument("--max-files", type=int, default=5, help="stop after this many new files (default 5)")
    p.add_argument("--xrootd", action="store_true", help="use root://eospublic.cern.ch (needs the xrootd package)")
    a = p.parse_args(argv)
    from .fetch import list_files, fetch
    files = list_files(a.record); print(len(files), "files in record", a.record)
    print(fetch(files, a.dest, a.max_files, a.xrootd), "files written to", a.dest)


def scan_cmd(argv=None):
    p = argparse.ArgumentParser(prog="cernscope scan", description="The modelling method of the study on the two bundled 13 TeV maps: curve, counting test, peak scan")
    p.add_argument("--mass", nargs=2, type=float, default=[186.0, 206.0], metavar=("LOW", "HIGH"), help="test masses in GeV (default 186 206)")
    p.add_argument("--fit", nargs=2, type=float, default=[140.0, 260.0], metavar=("LOW", "HIGH"), help="range of the curve fit in GeV (default 140 260)")
    p.add_argument("--ptmax", type=float, default=5.0, help="highest pair momentum in GeV (default 5)")
    p.add_argument("--toys", type=int, default=0, help="noise-only pseudo-experiments for the look-elsewhere effect (default 0 = skip)")
    a = p.parse_args(argv)
    from . import model as M
    ms = np.arange(a.mass[0], a.mass[1] + 0.01, 0.5); samples = []; scans = []
    for name in ("atlas", "cms"):
        s = load_bundled(name); x, y = s.spectrum(a.fit[0], a.fit[1], 1.0, 0.0, a.ptmax); c = x + 0.5
        sc = M.peak_scan(c, y, ms, M.RESOLUTION[name]); z = M.signed_sigma(sc); i = int(np.argmax(z))
        print("%s: %s pairs in the fit range; best mass %.1f GeV, peak size %+.0f pairs, %+.1f sigma local" % (s.label, format(int(y.sum()), ","), ms[i], sc[i, 1], z[i]))
        samples.append((c, y, M.RESOLUTION[name])); scans.append(sc)
    j = M.combine(*scans); i = int(np.argmax(j)); print("both together, one common mass: best mass %.1f GeV, %+.1f sigma local" % (ms[i], j[i]))
    print("\nmass GeV | ATLAS sigma | CMS sigma | both together sigma")
    for k, m0 in enumerate(ms):
        if m0 == int(m0): print("%d | %+.1f | %+.1f | %.1f" % (m0, M.signed_sigma(scans[0])[k], M.signed_sigma(scans[1])[k], j[k]))
    if a.toys:
        g = M.look_elsewhere(samples, ms, j[i], a.toys); print("\nlook-elsewhere, %d noise-only pseudo-experiments: %.0f%% reach %.1f sigma somewhere in this range" % (a.toys, 100 * g, j[i]))


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = {"view": view, "fetch": fetch_cmd, "scan": scan_cmd}
    if argv and argv[0] in cmds: return cmds[argv[0]](argv[1:])
    return view(argv)


if __name__ == "__main__":
    main()
