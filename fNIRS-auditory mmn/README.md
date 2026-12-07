# fNIRS processing – auditory paradigm (g.tec, EEG-fNIRS project)

Python / MNE-NIRS pipeline for the fNIRS part of the combined EEG-fNIRS auditory study.
There are two scripts:

| Script | What it does |
|---|---|
| `scripts/run_subject_level.py` | Loads, preprocesses and models each subject, then saves results and figures |
| `scripts/run_group_level.py` | Reads those results and runs the group statistics and figures |

## Choosing how to process

You pick a run with two settings:

```
DATASET  : "SND" | "ISI" | "ROI"         which pilot
ANALYSIS : "rest" | "block" | "event"    how it is processed
```

| `ANALYSIS` | Processing | Replaces |
|---|---|---|
| `rest` | Resting-state recordings only. Removes the recorder's upsampling, TDDR, wavelet, Beer-Lambert, band-pass 0.07–0.13 Hz, CBSI, crops the first 15 s, resamples to 10 Hz. No GLM. | `archive/01_preprocessing_rest` |
| `block` | Rest + auditory blocks. Resamples OD to 100 Hz, TDDR, wavelet, Beer-Lambert, band-pass 0.01 Hz – stimulation rate, CBSI, crops each block, resamples to 10 Hz. **One regressor per block type** (`Rest`, `Auditory_<label>`), first-level GLM. | `archive/02_analysis_auditory_with_rest_{SND,ISI,ROI}` |
| `event` | Same preprocessing as `block`. Keeps the individual sounds (`P_1`, `M_2`, …), z-scores every channel to the rest block, and fits an **event-related GLM** (standards kept only when a deviant follows, one boxcar regressor per auditory block, ridge betas). SND only. | `archive/02_analysis_auditory_v3` |

`DATASET` sets everything that changes between pilots:

| | SND | ISI | ROI |
|---|---|---|---|
| Block label | P / M from `SND_MAP` | `2s` / `3s` from the events | F / T from `ROI_MAP` |
| Rest crop | 0–559 s | 0–399 s | 0–399 s |
| Montage in preprocessing | digitized `.elc` | none | none |
| GLM high-pass | 0.0004 Hz | 0.0003 Hz | 0.00125 Hz |
| Contrasts | M−Rest, P−Rest, M−P | 2s−Rest, 3s−Rest | F−Rest, T−Rest |

All defaults are in **`src/fnirs_config.py`**: paths, presets per analysis, presets per
dataset, the counterbalancing tables and the contrasts. Set your paths in `PATHS` first.

## Running

**From a terminal:**

```bash
# subject level
python scripts/run_subject_level.py --dataset SND --analysis block
python scripts/run_subject_level.py --dataset ROI --analysis block --subjects 1 3
python scripts/run_subject_level.py --dataset SND --analysis block --set montage=None h_freq=0.3
python scripts/run_subject_level.py --dataset SND --analysis rest --check-elc "/path/cap.elc"

# group level
python scripts/run_group_level.py --dataset SND --analysis block
python scripts/run_group_level.py --dataset SND --analysis block --exclude 3 4 --flip-sign
```

`--set KEY=VALUE` changes any setting of `src/fnirs_config.py` for that run only.
`python scripts/run_subject_level.py --help` lists every option.

**From an editor** (Spyder, VS Code, …): edit the `SETTINGS` block at the top of the script
and run the file with no arguments.

Figures are saved as PNG files, and no windows open. Use `--show` (or `"show_figures": True`) to open
them; the step-by-step `interactive_viewers` also need `--show`. A subject that fails is reported
and skipped, and the other subjects still run.

## Repository structure

```
fNIRS-processing/
├── scripts/
│   ├── run_subject_level.py
│   └── run_group_level.py
├── src/
│   ├── fnirs_config.py      # every setting and the presets (edit PATHS here)
│   ├── fnirs_pipeline.py    # subject-level steps: load, preprocess, crop/label, concatenate, GLM, save
│   ├── fnirs_group.py       # group-level: load results, mixed models, boxplots, topographies, 3D, power
│   ├── fnirs_montage_qc.py  # checks a digitized .elc file against the 10-05 template
│   └── fnirs_utils.py       # low-level functions (template parsing, wavelet, SCI, viewers, ...)
├── notebooks/archive/       # the original notebooks, kept for reference only
├── requirements.txt
└── .gitignore
```

## Outputs

`run_subject_level.py` writes to `<output_root>/Pilot <DATASET>/<ANALYSIS>/`:

```
config.json                          settings used for the run (and the h_freq that was applied)
figures/sub-XX_NN.png               SCI, time course and design matrix per subject
sub-XX/
  sub-XX_block-YY_<type>_raw.fif     each processed block (10 Hz)
  sub-XX_concat_raw.fif              concatenated data used by the GLM (block / event)
  sub-XX_blocks.csv                  one row per block: condition, label, fchigh, durations, montage
  sub-XX_qc.csv                      SCI per channel before/after motion correction
  sub-XX_glm_theta.csv               GLM betas
  sub-XX_glm_contrasts.csv           contrasts, with ROI_TYPE / ROI_name columns
  sub-XX_design_matrix.csv
```

`run_group_level.py` writes its tables to `.../<ANALYSIS>/group/` and its figures to `.../group/figures/`.

## Data layout expected

```
<base_root>/Pilot <DATASET>/
  Rest/Raw/SubjectXX/SubjectXX_BlockYY_..._fNIRS_..._DD_MM_YYYY_hh_mm_ss.mat
  Auditory/Raw/SubjectXX/SubjectXX_BlockYY_..._fNIRS_..._.mat
  Auditory/Annotations/SubjectXX_BlockYY_annotations.mat   (onset_sec, duration, description)
  Optode positions/Mapped/SubjectXX_....elc
```

If the files don't have the `SubjectXX_BlockYY_` prefix yet, block numbers are taken from
recording order. `fp.rename_recordings(cfg, dry_run=False)` adds the prefix (this is the
renaming step from the old notebooks).

## Installation

```bash
conda create -n fnirs python=3.11
conda activate fnirs
pip install -r requirements.txt
```

## Changes from the original notebooks

Most of the code was ported unchanged. These are the places where the behaviour changed
on purpose. Each one is marked `NOTE (change)` in the code:

- **Filter cut-off (`h_freq="auto"`)**: always the highest stimulation rate over *all*
  annotation files of the dataset. Before, it depended on which subjects were loaded in that session.
- **SND block labels**: they now count auditory blocks only, as in the ROI notebook. The SND notebook used
  `block_num - 1`, which also counted the rest block.
- **SND auditory crop**: the end-of-block line was missing in the SND notebook (it reused a value
  left over from another cell). It now uses the ISI/ROI rule: last sound + 10 s.
- **Event GLM ridge betas**: the archive version overwrote `Condition` before storing the ridge betas, so they
  were never saved. They are now stored in `theta_ridge`.
- **10-10 montage**: the fiducials were scaled by the head radius twice. This is now fixed.
- **Power spectra**: blocks are grouped by their own block type (Rest, Auditory_F, …) rather than by
  a hard-coded AG/MFG table.
- **Unchanged**: SCI is computed and reported, but channels are not excluded, as before.

## Things to check

- `SND_MAP` subject 7: the with_rest notebook had `P, M, M, P`, the archive v3 notebook had
  `P, P, M, M`. The config uses the with_rest value. Subjects 11–15 come from v3, and subject 16 is in neither table.
- The rest-only notebook read SND data from `Pilot sounds/`. The other notebooks used `Pilot SND/`, and
  so does the config (`dataset_folder`).
- In `"event"` mode, the per-block regressors add up to the constant, so the ordinary GLM `theta` is
  not identifiable. Use `theta_ridge` and the contrast `effect`, which are ridge-based as in the original.
