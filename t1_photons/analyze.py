"""Topic 1 analysis: can a 1 cm crystal ECAL tell a light ALP (two close photons) from one photon,
and how well can it measure the ALP mass?  Input: Geant4 showers from g4_ecal.py.

Three reconstructions are compared on the same showers:
  1. two-maxima method  (classical): find two local maxima, m = sqrt(E1 E2) * opening angle
  2. shower-shape BDT   (moments of the energy pattern)
  3. convolutional network on the 2 x 25 x 25 crystal image (classification + mass regression)

Electronics noise and photostatistics are added to every crystal:
  sigma = 3% * sqrt(E_cell[GeV]) (stochastic)  (+)  NOISE_MEV per cell.

Writes out/t1/results.json and out/t1/results.png
"""
import os, sys, glob, json, math
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "out", "t1")
NOISE_MEV = 5.0
STOCH = 0.03
R = 2000.0
CELL = 10.0
rng = np.random.default_rng(7)


def add_noise(img):
    e = np.maximum(img, 0) / 1000.0
    out = img + rng.normal(0, 1, img.shape) * (STOCH * np.sqrt(e) * 1000.0) + rng.normal(0, NOISE_MEV, img.shape)
    return out.astype(np.float32)


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(OUT, "*.npz"))):
        name = os.path.basename(f)[:-4]
        if name.startswith(("single", "alpflat", "alp_")):
            d = np.load(f, allow_pickle=True)
            key = "single" if name.startswith("single") else ("flat" if name.startswith("alpflat") else name)
            img, tr = add_noise(d["img"]), d["truth"]
            if key in data:
                data[key] = (np.concatenate([data[key][0], img]), np.concatenate([data[key][1], tr]))
            else:
                data[key] = (img, tr)
    return data


def features(img):
    """Shower-shape variables from the summed image and from the front segment."""
    n = img.shape[-1]
    tot = img.sum(axis=1)
    ax = (np.arange(n) - (n - 1) / 2) * CELL
    X, Y = np.meshgrid(ax, ax)
    feats = []
    for layer in (tot, img[:, 0]):
        w = np.clip(layer, 0, None)
        w = np.where(w > 30.0, w, 0.0)                     # 30 MeV cell threshold
        s = w.sum(axis=(1, 2)) + 1e-9
        mx = (w * X).sum(axis=(1, 2)) / s; my = (w * Y).sum(axis=(1, 2)) / s
        dx = X[None] - mx[:, None, None]; dy = Y[None] - my[:, None, None]
        sxx = (w * dx * dx).sum(axis=(1, 2)) / s; syy = (w * dy * dy).sum(axis=(1, 2)) / s; sxy = (w * dx * dy).sum(axis=(1, 2)) / s
        tr = sxx + syy; det = sxx * syy - sxy ** 2
        l1 = tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l2 = tr / 2 - np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
        flat = w.reshape(len(w), -1)
        e1 = flat.max(axis=1)
        idx = flat.argmax(axis=1); iy, ix = idx // n, idx % n
        e9 = np.array([w[k, max(iy[k] - 1, 0):iy[k] + 2, max(ix[k] - 1, 0):ix[k] + 2].sum() for k in range(len(w))])
        e25 = np.array([w[k, max(iy[k] - 2, 0):iy[k] + 3, max(ix[k] - 2, 0):ix[k] + 3].sum() for k in range(len(w))])
        feats += [np.sqrt(l1), np.sqrt(np.maximum(l2, 0)), e1 / s, e9 / s, e25 / s, s / 1000.0]
    return np.stack(feats, axis=1)


def two_maxima_mass(img, etot=None):
    """Classical method. Returns mass (GeV) or 0 when only one local maximum is found."""
    tot = img.sum(axis=1)
    n = tot.shape[-1]
    out = np.zeros(len(tot))
    for k in range(len(tot)):
        t = tot[k]
        peaks = []
        for iy in range(1, n - 1):
            for ix in range(1, n - 1):
                v = t[iy, ix]
                if v > 500.0 and v >= t[iy - 1:iy + 2, ix - 1:ix + 2].max():
                    peaks.append((v, iy, ix))
        if len(peaks) < 2:
            continue
        peaks.sort(reverse=True)
        cl = []
        for v, iy, ix in peaks[:2]:
            sub = np.clip(t[iy - 1:iy + 2, ix - 1:ix + 2], 0, None)
            e = sub.sum()
            lw = np.maximum(0, 4.2 + np.log(np.maximum(sub, 1e-6) / e))      # log weighting for position
            yy, xx = np.mgrid[iy - 1:iy + 2, ix - 1:ix + 2]
            x = (lw * (xx - (n - 1) / 2)).sum() / max(lw.sum(), 1e-9) * CELL
            y = (lw * (yy - (n - 1) / 2)).sum() / max(lw.sum(), 1e-9) * CELL
            cl.append((e, x, y))
        (e1, x1, y1), (e2, x2, y2) = cl
        # share the total energy in proportion to the two 3x3 sums
        esum = t[t > 30].sum() / 1000.0
        f1 = e1 / (e1 + e2)
        theta = math.hypot(x1 - x2, y1 - y2) / R
        out[k] = math.sqrt(f1 * (1 - f1)) * esum * theta
    return out


def main():
    data = load()
    if "single" not in data or "flat" not in data:
        print("samples missing:", list(data)); return
    import torch, torch.nn as nn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_curve

    single, _ = data["single"]
    flat, flat_tr = data["flat"]
    masses = sorted(float(k.split("_")[1]) for k in data if k.startswith("alp_"))
    ns = len(single) // 2
    s_train, s_test = single[:ns], single[ns:]
    nf = int(len(flat) * 0.85)

    # ---------- BDT on shower shapes: single photon vs ALP (trained on the flat-mass sample)
    Xtr = np.concatenate([features(s_train), features(flat[:nf])]); ytr = np.r_[np.zeros(ns), np.ones(nf)]
    bdt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08).fit(Xtr, ytr)
    bdt_single = bdt.predict_proba(features(s_test))[:, 1]

    # ---------- CNN: classification and mass regression
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    def prep(x):
        return torch.tensor(np.log1p(np.clip(x, 0, None) / 10.0), dtype=torch.float32)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Sequential(nn.Conv2d(2, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                   nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                   nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.cls = nn.Linear(96, 1); self.reg = nn.Linear(96, 1)

        def forward(self, x):
            h = self.c(x)
            return self.cls(h).squeeze(1), self.reg(h).squeeze(1)

    torch.manual_seed(1)
    net = Net().to(dev)
    xs = torch.cat([prep(s_train), prep(flat[:nf])]); ys = torch.tensor(ytr, dtype=torch.float32)
    ms = torch.cat([torch.zeros(ns), torch.tensor(flat_tr[:nf, 0])])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    epochs = 30
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * math.ceil(len(xs) / 128))
    for ep in range(epochs):
        perm = torch.randperm(len(xs)); net.train(); tot = 0
        for i in range(0, len(xs), 128):
            b = perm[i:i + 128]
            xb, yb, mb = xs[b].to(dev), ys[b].to(dev), ms[b].to(dev)
            if torch.rand(1) < 0.5: xb = xb.flip(2)
            if torch.rand(1) < 0.5: xb = xb.flip(3)
            lc, lm = net(xb)
            loss = nn.functional.binary_cross_entropy_with_logits(lc, yb) + 5 * (((lm - mb) ** 2) * yb).sum() / yb.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        if ep % 5 == 4:
            print(f"  epoch {ep + 1}: loss {tot / len(xs):.4f}")

    def run(x):
        net.eval(); cs, mm = [], []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                c, m = net(prep(x[i:i + 512]).to(dev)); cs.append(torch.sigmoid(c).cpu().numpy()); mm.append(m.cpu().numpy())
        return np.concatenate(cs), np.concatenate(mm)

    cnn_single, _ = run(s_test)
    two_single = two_maxima_mass(s_test)

    def eff_at(scores_sig, scores_bkg, fake):
        thr = np.quantile(scores_bkg, 1 - fake)
        return float((scores_sig > thr).mean())

    res = dict(noise_mev=NOISE_MEV, n_single_test=int(len(s_test)), masses=[],
               single_photon_two_maxima_rate=float((two_single > 0).mean()))
    print(f"\nsingle photons tested: {len(s_test)}; two-maxima method calls {res['single_photon_two_maxima_rate']:.4f} of them a pair")
    print(f"{'ma':>5s} {'sep(mm)':>8s} | {'2-max eff':>9s} {'2-max res':>9s} | {'BDT eff@1%':>10s} {'@0.1%':>7s} | {'CNN eff@1%':>10s} {'@0.1%':>7s} {'CNN mass res':>12s} {'bias':>7s}")
    for m in masses:
        img, tr = data[f"alp_{m:g}" if f"alp_{m:g}" in data else [k for k in data if k.startswith('alp_') and float(k.split('_')[1]) == m][0]]
        tm = two_maxima_mass(img); ok = tm > 0
        b = bdt.predict_proba(features(img))[:, 1]
        c, mreg = run(img)
        sep = 2 * m / 45.6 * R
        core = np.abs(mreg - np.median(mreg)) < 3 * np.std(mreg)
        r = dict(ma=m, min_separation_mm=sep, two_max_eff=float(ok.mean()),
                 two_max_res=float(np.std(tm[ok]) / m) if ok.sum() > 20 else None,
                 two_max_bias=float(np.median(tm[ok]) / m - 1) if ok.sum() > 20 else None,
                 bdt_eff_1pct=eff_at(b, bdt_single, 0.01), bdt_eff_01pct=eff_at(b, bdt_single, 0.001),
                 cnn_eff_1pct=eff_at(c, cnn_single, 0.01), cnn_eff_01pct=eff_at(c, cnn_single, 0.001),
                 cnn_mass_res=float(np.std(mreg[core]) / m), cnn_mass_bias=float(np.median(mreg) / m - 1))
        res["masses"].append(r)
        print(f"{m:5.2f} {sep:8.1f} | {r['two_max_eff']:9.3f} {(r['two_max_res'] if r['two_max_res'] is not None else float('nan')):9.3f} | "
              f"{r['bdt_eff_1pct']:10.3f} {r['bdt_eff_01pct']:7.3f} | {r['cnn_eff_1pct']:10.3f} {r['cnn_eff_01pct']:7.3f} {r['cnn_mass_res']:12.3f} {r['cnn_mass_bias']:7.3f}")
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    mm = [r["ma"] for r in res["masses"]]
    ax[0].plot(mm, [r["two_max_eff"] for r in res["masses"]], ":", color="k", label="two maxima")
    ax[0].plot(mm, [r["bdt_eff_01pct"] for r in res["masses"]], "--", color="k", label="shower-shape BDT")
    ax[0].plot(mm, [r["cnn_eff_01pct"] for r in res["masses"]], "-", color="k", label="CNN on crystal image")
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"$m_a$ (GeV)"); ax[0].set_ylabel("efficiency to identify the photon pair")
    ax[0].set_title("BDT and CNN at 0.1% single-photon mis-identification", fontsize=9); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(mm, [r["two_max_res"] if r["two_max_res"] is not None else np.nan for r in res["masses"]], ":", color="k", label="two maxima")
    ax[1].plot(mm, [r["cnn_mass_res"] for r in res["masses"]], "-", color="k", label="CNN regression")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel(r"$m_a$ (GeV)"); ax[1].set_ylabel(r"mass resolution $\sigma_m / m_a$")
    ax[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Geant4, PbWO$_4$ 1 cm crystals at 2 m, $E_a$ = 45.6 GeV", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "results.png"), dpi=150)


if __name__ == "__main__":
    main()
