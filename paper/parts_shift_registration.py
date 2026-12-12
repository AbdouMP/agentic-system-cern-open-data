"""Do the rows of the maps show the same pattern but SHIFTED in mass?  Registration of the rows, as for images.
Input: parts_registered.csv (every part against its own local background; rows = independent parts of ATLAS 2016 and CMS 2016).
A shift that has a physical meaning is a change of the mass SCALE (energy calibration differing between periods, detector regions
or experiments): m -> m (1 + d). So the rows are put on a logarithmic mass axis and each row is moved by the scale change d, within
+-3%, that makes it agree best with the average of the other rows (three rounds).
Reported: the shift found for every row (in % and in GeV at 195 GeV), the combined significance S(m) before and after, and the
same procedure on 400 scrambled maps in which every row is displaced by a large random amount (so any true common pattern is
destroyed but each row keeps its own structure): this shows what the alignment gains by fitting noise.
Writes figs/fig_parts_shifted_<way>.png, parts_shift_registration.json"""
import os, csv, json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); R = list(csv.reader(open(os.path.join(H, "parts_registered.csv"))))[1:]; rng = np.random.default_rng(77); INK = "#222222"
LAB = {"pair momentum": ["0–3", "3–5", "5–10", "10–20", "20–30", "30–50", "50–100", "above 100"], "time": ["1st quarter", "2nd quarter", "3rd quarter", "4th quarter"], "angle": ["most sideways", "second", "third", "most forward"]}
TAG = {"pair momentum": "1_pair_momentum", "time": "2_time_all", "angle": "3_angle_all"}; STEP = 0.0025; LMAX = 12            # 0.25% per step, up to +-3%
def align(Zu):
    n, L = Zu.shape; lag = np.zeros(n, int); core = slice(LMAX, L - LMAX)
    def shifted(l): return np.array([np.roll(Zu[i], l[i]) for i in range(n)])
    for _ in range(3):
        for i in range(n):
            cur = shifted(lag); ref = (cur.sum(0) - cur[i]) / (n - 1); best, bl = -1e9, 0
            for l in range(-LMAX, LMAX + 1):
                c = float((np.roll(Zu[i], l)[core] * ref[core]).sum())
                if c > best: best, bl = c, l
            lag[i] = bl
    lag = lag - int(np.round(np.median(lag))); A = shifted(lag); return lag, A
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.linewidth": 1.1, "axes.edgecolor": INK, "figure.facecolor": "white"}); J = {}
for way in LAB:
    rr = [r for r in R if r[0] == way]; G = np.array([float(r[1]) for r in rr]); Z = np.array([[float(v) for v in r[5:]] for r in rr]).T; Z = np.clip(np.nan_to_num(Z), -6, 6); n = Z.shape[0]
    u = np.arange(np.log(G[0]), np.log(G[-1]), STEP); Zu = np.array([np.interp(u, np.log(G), z) for z in Z]); mu = np.exp(u); core = slice(LMAX, len(u) - LMAX)
    S0 = Zu.sum(0) / np.sqrt(n); lag, Al = align(Zu); S1 = Al.sum(0) / np.sqrt(n); gain = S1[core].var() / S0[core].var()
    T = []
    for _ in range(400):
        Zs = np.array([np.roll(z, rng.integers(40, len(u) - 40)) for z in Zu]); s0 = Zs.sum(0) / np.sqrt(n); l, a = align(Zs); s1 = a.sum(0) / np.sqrt(n); T.append((s1[core].max(), s1[core].var() / s0[core].var(), np.abs(l).mean()))
    T = np.array(T); i0, i1 = int(np.argmax(S0[core])) + LMAX, int(np.argmax(S1[core])) + LMAX; names = ["ATLAS " + l for l in LAB[way]] + ["CMS " + l for l in LAB[way]]
    J[way] = dict(shift_percent={nm: round(float(100 * STEP * l), 2) for nm, l in zip(names, lag)}, highest_before=dict(mass_GeV=round(float(mu[i0]), 1), S=round(float(S0[i0]), 2)), highest_after=dict(mass_GeV=round(float(mu[i1]), 1), S=round(float(S1[i1]), 2)),
                  scrambled_median_highest_after=round(float(np.median(T[:, 0])), 2), fraction_scrambled_as_high=round(float((T[:, 0] >= S1[i1]).mean()), 3), variance_gain=round(float(gain), 2), scrambled_median_variance_gain=round(float(np.median(T[:, 1])), 2), fraction_scrambled_gain_as_large=round(float((T[:, 1] >= gain).mean()), 3), mean_abs_shift_percent=round(float(100 * STEP * np.abs(lag).mean()), 2), scrambled_mean_abs_shift_percent=round(float(100 * STEP * np.median(T[:, 2])), 2))
    print("\n== %s: shift found for each row (scale change; GeV at 195 GeV in brackets)" % way); print("   " + " | ".join("%s %+.2f%% (%+.1f)" % (nm, 100 * STEP * l, 195 * STEP * l) for nm, l in zip(names, lag)))
    print("   highest S before: %+.1f at %.0f GeV | after shifting: %+.1f at %.0f GeV | scrambled maps after the same shifting: typically %+.1f, as high as ours in %.0f%%" % (S0[i0], mu[i0], S1[i1], mu[i1], np.median(T[:, 0]), 100 * (T[:, 0] >= S1[i1]).mean()))
    print("   how much sharper the common pattern becomes (ratio of variances): %.2f | scrambled maps: typically %.2f, as large as ours in %.0f%% | average size of the shifts: %.2f%% (scrambled: %.2f%%)" % (gain, np.median(T[:, 1]), 100 * (T[:, 1] >= gain).mean(), 100 * STEP * np.abs(lag).mean(), 100 * STEP * np.median(T[:, 2])))
    k195 = int(np.argmin(abs(mu - 195))); print("   at 195 GeV: S before %+.1f, after %+.1f | at 125 GeV: before %+.1f, after %+.1f" % (S0[k195], S1[k195], S0[int(np.argmin(abs(mu - 125)))], S1[int(np.argmin(abs(mu - 125)))]))
    fig, ax = plt.subplots(figsize=(26, 2.6 + 0.55 * n)); fig.subplots_adjust(left=0.14, right=1.02, bottom=0.14, top=0.86)
    im = ax.imshow(Al, aspect="auto", cmap="jet", vmin=-3, vmax=3, extent=[u[0], u[-1], n, 0], interpolation="nearest"); ax.axhline(n // 2, color="white", lw=3)
    ax.set_yticks(np.arange(n) + .5); ax.set_yticklabels(["%s  (moved %+.2f%%)" % (nm, 100 * STEP * l) for nm, l in zip(names, lag)]); tk = np.arange(130, 386, 10); ax.set_xticks(np.log(tk)); ax.set_xticklabels([str(t) for t in tk]); ax.set_xlabel("two-photon mass (GeV, logarithmic axis)")
    cb = fig.colorbar(im, ax=ax, pad=0.01, ticks=[-3, 0, 3]); cb.set_label("significance of the part (σ)")
    ax.set_title("Rows shifted in mass scale to agree best with each other — by %s   |   highest combined S after shifting: %+.1fσ at %.0f GeV (scrambled maps reach this in %.0f%% of cases)" % (way, S1[i1], mu[i1], 100 * (T[:, 0] >= S1[i1]).mean()), fontsize=13, loc="left"); fig.savefig(os.path.join(H, "figs", "fig_parts_shifted_%s.png" % TAG[way]), dpi=110); plt.close(fig)
json.dump(J, open(os.path.join(H, "parts_shift_registration.json"), "w"), indent=1)
