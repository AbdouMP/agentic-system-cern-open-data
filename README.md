# Agentic system in CERN open data

A case study: an AI agent (Claude, run through Claude Code) reads and analyses the public collision data of the ATLAS and CMS
experiments at CERN, with a person steering it in plain language. The agent wrote every reader, analysis script and figure in this
repository, ran them, checked its own results, and corrected them when a check failed.

The question behind it: we have plenty of data, recorded over a long time. Could an agent reveal what we miss?

**This repository does not claim a discovery.** The only established signal in it is the Higgs boson. Everything else is at the level
expected from noise once the number of places searched is taken into account.

## cernscope: get the data, model it, view the signal

The repository is also a small Python package with the three steps of the study:

| Step | Module | What it does |
|---|---|---|
| Get the data | `cernscope.fetch` | reads photon pairs straight from the CERN Open Data portal; only the needed columns of each 1-4 GB file are transferred, one small table is saved per file |
| Model | `cernscope.model` | the method of the study: separate 1 GeV bins, one smooth curve per sample, counting test, narrow-peak scan, two experiments together, look-elsewhere with noise-only pseudo-experiments |
| View | `cernscope.viewer` | shows the signal like an oscilloscope: black screen, graticule, one coloured trace per experiment |

Two real 13 TeV maps are shipped with it (ATLAS 2015+2016 and CMS 2016, cells of 0.25 GeV in mass and in pair momentum), so the
model and the viewer work straight after installation, without downloading anything.

```
pip install git+https://github.com/AbdouMP/agentic-system-cern-open-data
pip install "cernscope[fetch] @ git+https://github.com/AbdouMP/agentic-system-cern-open-data"   # with the data reader
```

### 1. Get the data

```
cernscope fetch 6005 out/auto/cms12_test --max-files 5     # CMS Run2012B DoublePhoton; 6031 = period C, 24446 = period D
```

```python
from cernscope.fetch import list_files, fetch
files = list_files(6005)                    # 1,612 files in this record
fetch(files[:5], "out/auto/cms12_test")     # about one minute per file; files already read are skipped
```

One file of 17,580 events gives 2,173 selected photon pairs. The selection is written at the top of `cernscope/fetch.py`.
The server refuses more than roughly 18-24 connections at a time, so use few parallel readers.

### 2. Model

```
cernscope scan                 # curve, peak scan 186-206 GeV, pair momentum below 5 GeV, on the two bundled maps
cernscope scan --toys 200      # with the look-elsewhere test
```

Output on the bundled real data: ATLAS best mass 196.5 GeV at +2.1 sigma local, CMS 193.5 GeV at +1.6 sigma local, both
together 195.5 GeV at +2.6 sigma local. The counting test gives 427 observed against 389.1 expected pairs at 190-201 GeV in
ATLAS (+1.9 sigma), the same numbers as the study. The bundled CMS map uses a slightly wider selection than the certified
table of the study, so its numbers differ a little from the results table below.

```python
from cernscope import load_bundled, model
atlas = load_bundled("atlas")
low_edges, pairs = atlas.spectrum(140, 260, bin_gev=1, ptpair_max=5)
model.window_count(low_edges + 0.5, pairs, 190, 201)    # {'observed_pairs': 427.0, 'expected_pairs': 389.1, 'sigma': 1.92}
scan = model.peak_scan(low_edges + 0.5, pairs, [194, 195, 196, 197, 198], model.RESOLUTION["atlas"])
```

### 3. View

```
cernscope                                   # interactive window
cernscope --preset higgs                    # start on the Higgs boson, 125 GeV
cernscope --preset 196 --mode excess        # the 196 GeV candidate, in sigma against a smooth curve
cernscope --tables out/auto/cms12_test      # add your own folder of reduced tables as a third channel
cernscope --mode excess --save shot.png     # write a picture and exit
```

![Counts around the Higgs boson at 125 GeV, all pair momenta](docs/screen_higgs_counts.png)
![Excess in sigma around 196 GeV, pair momentum below 5 GeV](docs/screen_196_excess.png)

| Control | What it does |
|---|---|
| MASS POSITION, MASS SPAN | horizontal position and width of the window, in GeV |
| PAIR MOMENTUM MIN, MAX | which pairs are shown, by the momentum of the pair, in GeV |
| BIN WIDTH | 0.25, 0.5, 1, 2, 5 or 10 GeV; bins are always separate, nothing is smoothed |
| MODE (key `m`) | COUNTS: observed pairs per bin, each channel with its own pairs-per-division scale. EXCESS: sigma against a smooth curve, 1 sigma per division |
| CH1, CH2, CH3, MATH (keys `1` `2` `3`) | switch a trace on or off. CH1 ATLAS yellow, CH2 CMS cyan, CH3 your tables green, MATH pink = (CH1 + CH2) / sqrt(2) |
| HIGGS, Z, 196, 278, FULL | jump to a preset window |
| arrow keys | left and right move the window, up and down zoom |
| mouse | a cursor line reads the bin and the value of each channel |

In EXCESS mode the smooth curve is fitted to the window on screen, so the values are local and move with the window. It is a way
of looking at the data; for numbers use `cernscope scan`.

## What the agent did

1. **Read the open data remotely.** Only the few columns needed are transferred from each 1-4 GB file at CERN; one small reduced
   table is saved per file. Readers restart themselves after a broken connection and keep a ledger of every file.
2. **Found the Higgs boson** in photon pairs at 125 GeV as a test of the whole chain.
3. **Searched for places where ATLAS and CMS show the same pattern**, in photon-pair mass and as a function of the pair momentum.
4. **Tested each candidate** against time, detector material, photon angle, photon quality, electrons and muons, other data-taking
   years, and noise-only simulated experiments (look-elsewhere effect).
5. **Validated its own readers against the official CMS software** (CMSSW 5.3.32), pair by pair.

## Results

| Mass | What is seen | Local significance | Status |
|---|---|---|---|
| 125 GeV | Higgs boson, photon pairs, all pair momenta, 13 TeV | 5.1σ ATLAS, 5.5σ CMS, 7.5σ combined | known particle, rediscovered |
| 196 GeV | more photon pairs than expected at pair momentum below 5 GeV, in ATLAS 2015+2016 and CMS 2016 | 2.7σ ATLAS and CMS together (about 1.9σ each) | most interesting candidate after the Higgs; a few-percent coincidence, most likely noise |
| 278 GeV | same kind of pattern | 3.0σ ATLAS, 2.6σ CMS | from an older sliding-window method that overstates; not yet redone with the fair method |

Notes on the 196 GeV candidate:

- "Fair method" means separate 1 GeV bins, one smooth curve per sample, and noise-only simulated experiments refitted the same way.
- The excess is spread evenly over the data-taking time and shows no trend with detector material or photon quality.
- Muon pairs and electron pairs are flat at the same mass.
- The 7 and 8 TeV CMS samples are flat, but too diluted by background to exclude it.
- No significance survives the look-elsewhere effect. The best explanation remains a fluctuation or a mismatch of the background curve.

## Validation with the official CMS software

The agent's reader was compared with CMSSW on the same files, photon pair by photon pair.

| Sample | Files | Pairs from the reader | Matched by CMSSW | Unmatched at or above 85 GeV | Largest mass difference |
|---|---|---|---|---|---|
| CMS 2012, period B | 101 files | 154,600 pairs | 119,610 pairs | 13 pairs | 0.00003 GeV |
| CMS 2012, periods C and D (so far) | 34 files | 40,321 pairs | 31,586 pairs | 0 pairs | 0.00002 GeV |

The unmatched pairs are almost all below 85 GeV. Validation of 2012 period A and of 2011 was still running when this was uploaded.

## Data used

All input data are public, from the [CERN Open Data portal](https://opendata.cern.ch) and the
[ATLAS Open Data](https://opendata.atlas.cern) release.

| Sample | Energy | Files read |
|---|---|---|
| ATLAS 2015 + 2016 photon pairs (PHYSLITE) | 13 TeV | all |
| CMS 2016 G-H photon pairs | 13 TeV | 133 files |
| CMS 2015 photon pairs | 13 TeV | 3,566 files |
| CMS 2012 periods B, C, D (DoublePhoton) | 8 TeV | 8,011 files |
| CMS 2012 period A (Photon) | 8 TeV | 774 files |
| CMS 2011 periods A, B (Photon) | 7 TeV | 4,540 files |
| CMS 2012 muon pairs | 8 TeV | 247 files |
| ATLAS and CMS electron, muon and four-lepton samples | 8 and 13 TeV | see `autosearch/` |

The reduced tables (one small table per input file, about 4 GB in total) are not part of this repository. They can be made
again from the public data with `cernscope fetch` or with the readers in `autosearch/`.

## Layout

| Folder | Content |
|---|---|
| `cernscope/` | the Python package: data reader, modelling method, oscilloscope-style viewer, two bundled 13 TeV maps |
| `autosearch/` | readers for each sample, the gentle remote-file opener, restart and move scripts |
| `cmssw/` | CMSSW analyzer, run scripts, file lists, comparison scripts and validation summaries |
| `common/`, `t1_photons/`, `t2_hadronic/`, `t3_higgs/`, `atlas/`, `alp195/` | early exploration code |

Useful starting points:

- `autosearch/cms12_v4.py` — a complete remote reader (CMS 2012, second selection).
- `cernscope/model.py` — the modelling method: curve, counting test, peak scan, look-elsewhere.
- `cernscope/fetch.py` — getting the data from the CERN Open Data portal.
- `cernscope/data/` — the two raw 13 TeV maps, mass against pair momentum (0.25 GeV cells).
- `cmssw/compare.py`, `cmssw/compare_periods.py` — the comparison with the official software.

## Running it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd autosearch && ALP_XROOTD=1 ../.venv/bin/python cms12_v4.py 5      # read 5 files as a test
```

Scripts expect to be run from their own folder and write to `out/auto/` next to `autosearch/`. A few paths
(`/path/to/local_scratch`, `/Volumes/alpwork`) are specific to the machine used and need to be changed. CERN refuses connections
above roughly 18-24 at a time, so keep the number of parallel readers small.

## Limits

- This is exploratory work by one person and an agent over a few days, not a collaboration analysis. There are no detector
  simulations, no systematic uncertainties, and no official calibrations beyond what the open data carry.
- The agent made mistakes along the way (for example an inflated significance from a fit range that started below the edge of a
  table) and corrected them; the scripts for superseded results are kept for the record.
- Significances are local unless stated otherwise.
