"""
fnirs_group.py
==============
Group-level analysis of the files written by the subject-level notebook
(`fnirs_pipeline.save_subject_results`):

- load every subject's GLM tables, block tables, SCI and processed blocks
- channel-wise mixed model over subjects (+ FDR)
- boxplots per contrast (channel or ROI level)
- 2D group topographies
- channel mixed model -> 3D surface projection
- block power spectra (Welch) compared between block types

Ported from the group-level cells of the 02_analysis_auditory_with_rest notebooks.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy.signal import welch
from statsmodels.stats.multitest import multipletests


# ======================================================================
# 1. Loading
# ======================================================================

def load_run_config(out_dir):
    f = Path(out_dir) / "config.json"
    return json.loads(f.read_text()) if f.exists() else {}


def list_subjects(out_dir):
    return sorted(int(p.name[4:]) for p in Path(out_dir).glob("sub-*") if p.is_dir())


def _filter_subjects(subjects, include, exclude):
    if include not in (None, "all"):
        subjects = [s for s in subjects if s in {int(x) for x in include}]
    return [s for s in subjects if s not in {int(x) for x in (exclude or [])}]


def load_group_tables(out_dir, subjects="all", exclude=()):
    """
    Concatenate the subject CSVs. Returns a dict of DataFrames:
    theta, contrasts, blocks, qc (empty DataFrame when a table does not exist).
    """
    out_dir = Path(out_dir)
    subs = _filter_subjects(list_subjects(out_dir), subjects, exclude)
    tables = {}
    for key in ["glm_theta", "glm_contrasts", "blocks", "qc"]:
        parts = []
        for s in subs:
            f = out_dir / f"sub-{s:02d}" / f"sub-{s:02d}_{key}.csv"
            if f.exists():
                parts.append(pd.read_csv(f))
        tables[key.replace("glm_", "")] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    print(f"{len(subs)} subject(s) in {out_dir}: {subs}")
    for k, v in tables.items():
        print(f"  {k:10s}: {len(v)} rows")
    return tables


def load_blocks(out_dir, subjects="all", exclude=()):
    """Processed blocks as {subject: {block: Raw}} plus their block type from the file name."""
    out_dir = Path(out_dir)
    subs = _filter_subjects(list_subjects(out_dir), subjects, exclude)
    raws, types = {}, {}
    for s in subs:
        for f in sorted((out_dir / f"sub-{s:02d}").glob(f"sub-{s:02d}_block-*_raw.fif")):
            parts = f.name.split("_")
            b = int(parts[1].split("-")[1])
            btype = "_".join(parts[2:-1])
            raws.setdefault(s, {})[b] = mne.io.read_raw_fif(f, preload=True, verbose=False)
            types[(s, b)] = btype
    return raws, types


def load_reference_raw(out_dir, subjects="all", elc_file=None, head_size=None):
    """
    A processed Raw with sensor positions, for topographies / 3D maps.
    Takes the first processed file that has a montage; if none has one,
    applies `elc_file` (a digitized .elc) to the first file.
    """
    from fnirs_utils import load_digitized_montage
    out_dir = Path(out_dir)
    files = []
    for s in _filter_subjects(list_subjects(out_dir), subjects, ()):
        files += sorted((out_dir / f"sub-{s:02d}").glob("*_concat_raw.fif"))
        files += sorted((out_dir / f"sub-{s:02d}").glob("*_block-*_raw.fif"))
    if not files:
        raise FileNotFoundError(f"No processed .fif files in {out_dir}")
    for f in files:
        raw = mne.io.read_raw_fif(f, preload=True, verbose=False)
        if raw.info["dig"]:
            print(f"Sensor positions from {f.name}")
            return raw
    raw = mne.io.read_raw_fif(files[0], preload=True, verbose=False)
    if elc_file is None:
        raise ValueError("No processed file has a montage: set REFERENCE_ELC to a digitized .elc file.")
    raw.set_montage(load_digitized_montage(elc_file, head_size=head_size))
    print(f"Sensor positions from {Path(elc_file).name} applied to {files[0].name}")
    return raw


# ======================================================================
# 2. Statistics
# ======================================================================

def _fdr(res, alpha):
    """BH-FDR over the tests that produced a p-value (failed fits stay NaN)."""
    res["p_adjusted"] = np.nan
    ok = res["p_value"].notna()
    if ok.any():
        res.loc[ok, "p_adjusted"] = multipletests(res.loc[ok, "p_value"], method="fdr_bh")[1]
    res["Significant"] = res["p_adjusted"] < alpha
    return res


def channel_mixed_models(contrast_df, value="effect", scale=1e9, alpha=0.05, by=("ch_name", "Contrast")):
    """
    For every channel x contrast: effect ~ 1 with a random intercept per
    subject (REML), then FDR (Benjamini-Hochberg) over all tests.
    `scale` only improves numerical stability; estimates are reported unscaled.
    """
    df = contrast_df.copy()
    df["_y"] = df[value] * scale
    rows = []
    for keys, data in df.groupby(list(by)):
        data = data.dropna(subset=["_y", "Subject"])
        if data["Subject"].nunique() < 2:
            continue
        try:
            fit = smf.mixedlm("_y ~ 1", data=data, groups=data["Subject"]).fit(reml=True)
            rows.append({**dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
                         "n_subjects": data["Subject"].nunique(),
                         "estimate": fit.fe_params["Intercept"] / scale,
                         "SE": fit.bse_fe["Intercept"] / scale,
                         "z_value": fit.fe_params["Intercept"] / fit.bse_fe["Intercept"],
                         "p_value": fit.pvalues["Intercept"],
                         "converged": fit.converged})
        except Exception as e:  # noqa: BLE001
            print(f"Model failed for {keys}: {e}")
    res = pd.DataFrame(rows)
    return _fdr(res, alpha) if not res.empty else res


def one_sample_ttests(contrast_df, value="effect", by=("ch_name", "Contrast"), alpha=0.05):
    """t-test of the subject effects against 0, per channel x contrast, with FDR."""
    from scipy.stats import ttest_1samp
    rows = []
    for keys, data in contrast_df.dropna(subset=[value]).groupby(list(by)):
        per_subj = data.groupby("Subject")[value].mean()
        if len(per_subj) < 2:
            continue
        t, p = ttest_1samp(per_subj, 0.0)
        rows.append({**dict(zip(by, keys)), "n_subjects": len(per_subj),
                     "mean": per_subj.mean(), "sd": per_subj.std(), "t": t, "p_value": p})
    res = pd.DataFrame(rows)
    return _fdr(res, alpha) if not res.empty else res


def channel_model_for_surface(contrast_df, contrast, chroma="hbo", value="effect", flip_sign=False):
    """
    effect ~ ch_name - 1 (random intercept per subject) for one contrast,
    formatted for mne_nirs.visualisation.plot_glm_surface_projection
    (columns ch_name, effect, SE, z, CI_lower, CI_upper).
    """
    df = contrast_df.query("Chroma == @chroma and Contrast == @contrast").copy()
    df[value] = pd.to_numeric(df[value], errors="coerce")
    df = df.dropna(subset=[value, "Subject", "ch_name"])
    if df.empty:
        raise ValueError(f"No rows for contrast {contrast!r}, chroma {chroma!r}")
    df["ch_name"] = df["ch_name"].astype("category")
    model = smf.mixedlm(f"{value} ~ ch_name - 1", data=df, groups=df["Subject"]).fit()
    sign = -1 if flip_sign else 1
    rows = []
    for term in [t for t in model.params.index if t.startswith("ch_name[")]:
        beta, se = sign * model.params[term], model.bse[term]
        rows.append({"ch_name": term[len("ch_name["):-1], "effect": beta, "SE": se,
                     "z": beta / se if se else np.nan,
                     "CI_lower": beta - 1.96 * se, "CI_upper": beta + 1.96 * se})
    return pd.DataFrame(rows), model


# ======================================================================
# 3. Plots
# ======================================================================

def plot_contrast_boxplots(contrast_df, chroma="hbo", level="channel", value="effect",
                           contrasts=None, flip_sign=False, exclude_subjects=()):
    """
    One figure per contrast: box per channel (level="channel") or per ROI
    (level="ROI", channel effects averaged within ROI_name per subject), with
    one dot per subject.
    """
    df = contrast_df[contrast_df["ch_name"].str.endswith(chroma)].dropna(subset=[value]).copy()
    if exclude_subjects:
        df = df[~df["Subject"].isin(list(exclude_subjects))]
    if flip_sign:
        df[value] = -df[value]
    x = {"channel": "ch_name", "ROI": "ROI_name"}[level]
    if level == "ROI":
        df = df.dropna(subset=["ROI_name"]).groupby(["Subject", "Contrast", "ROI_name"],
                                                     as_index=False)[value].mean()
    df["Subject"] = df["Subject"].astype(str)
    figs = []
    for name in (contrasts or df["Contrast"].dropna().unique()):
        d = df[df["Contrast"] == name]
        if d.empty:
            continue
        fig, ax = plt.subplots(figsize=(14 if level == "channel" else 6, 5))
        sns.boxplot(data=d, x=x, y=value, color="white", showfliers=False, width=0.55,
                    linewidth=1, ax=ax)
        sns.stripplot(data=d, x=x, y=value, hue="Subject", jitter=0.12, alpha=0.65,
                      size=4 if level == "channel" else 7, ax=ax)
        ax.axhline(0, color="black", ls="--", lw=0.8)
        ax.set_xlabel(f"{chroma.upper()} {level}")
        ax.set_ylabel(f"{name} ({value})" + (" × -1" if flip_sign else ""))
        ax.set_title(f"{name} across subjects")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(title="Subject", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
        sns.despine()
        plt.tight_layout()
        plt.show()
        figs.append(fig)
    return figs


def plot_group_topographies(contrast_df, ref_raw, contrasts=None, exclude_subjects=(),
                            spheres=("eeg", (0, 0.02, 0, 0.095))):
    """
    Group mean effect per channel as topographies (mne_nirs ContrastResults.plot_topo).
    Channels are split in two halves the way the original notebook did
    (groups 1+3 and 2+4 of the channel list = detector 1 and detector 2
    with HbO and HbR), because the two probe sets are far apart.
    """
    from mne_nirs.statistics import ContrastResults
    from nilearn.glm.contrasts import Contrast

    n = len(ref_raw.ch_names)
    q = n // 4
    halves = {"Channels 1 + 3": list(range(0, q)) + list(range(2 * q, 3 * q)),
              "Channels 2 + 4": list(range(q, 2 * q)) + list(range(3 * q, n))}
    df = contrast_df[~contrast_df["Subject"].isin(list(exclude_subjects))]
    figs = []
    for name in (contrasts or df["Contrast"].dropna().unique()):
        sub = df[df["Contrast"] == name]
        if sub.empty:
            continue
        grp = sub.groupby("ch_name").agg(mean_effect=("effect", "mean"), variance=("effect", "var"))
        for (half, picks), sphere in zip(halves.items(), spheres):
            r = ref_raw.copy().pick(picks)
            g = grp.reindex(r.ch_names)
            eff = g["mean_effect"].to_numpy(dtype=float, copy=True)
            var = g["variance"].fillna(0).to_numpy(dtype=float, copy=True)
            var[var == 0] = 1e-8
            res = ContrastResults(info=r.info, design=None,
                                  data=Contrast(effect=eff, variance=var, dim=len(eff),
                                                dof=1e10, stat_type="t"))
            fig = res.plot_topo(sphere=sphere)
            fig.suptitle(f"Group average | {name} | {half}", fontsize=14, weight="bold")
            plt.show()
            figs.append(fig)
    return figs


def plot_surface(ref_raw, model_df, subjects_dir=None, value="z", view="dorsal", chroma="hbo"):
    """3D projection of channel values on fsaverage (pyvistaqt backend)."""
    from mne_nirs.visualisation import plot_glm_surface_projection
    if subjects_dir is None:
        subjects_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent
    if not hasattr(np, "bool"):  # compatibility for packages expecting np.bool
        np.bool = bool
    raw_c = ref_raw.copy().pick(chroma)
    order = raw_c.ch_names
    model_df = model_df[model_df["ch_name"].isin(order)].copy()
    model_df["ch_name"] = pd.Categorical(model_df["ch_name"], categories=order, ordered=True)
    model_df = model_df.sort_values("ch_name").reset_index(drop=True)
    return plot_glm_surface_projection(raw_c, model_df, view=view, background="w", picks=chroma,
                                       subjects_dir=subjects_dir, colorbar=True,
                                       surface="white", value=value)


# ======================================================================
# 4. Power spectra
# ======================================================================

def block_power(raws, block_types, fs=None, fmin=0.01, fmax=0.3, window_s=200, overlap_s=100,
                nfft=4096, chroma=None):
    """
    Welch PSD per channel for every processed block, band power in [fmin, fmax].
    NOTE (change): the original cell grouped blocks with a hard-coded AG/MFG
    table; here blocks are grouped by their own block type
    (Rest, Auditory_F, Auditory_T, Auditory_P, ...).
    Returns (power_df, spectrum_df).
    """
    p_rows, s_rows = [], []
    for subj, blocks in raws.items():
        for b, raw in blocks.items():
            r = raw.copy().pick(chroma) if chroma else raw
            sf = fs or r.info["sfreq"]
            x = r.get_data()
            nper = min(int(window_s * sf), x.shape[1])
            f, pxx = welch(x, fs=sf, window="hann", nperseg=nper,
                           noverlap=min(int(overlap_s * sf), nper - 1), nfft=max(nfft, nper), axis=1)
            df_ = f[1] - f[0]
            band = (f >= fmin) & (f <= fmax)
            pb = pxx[:, band].sum(axis=1) * df_
            tot = pxx.sum(axis=1) * df_
            btype = block_types[(subj, b)]
            for ch, a, rel in zip(r.ch_names, pb, pb / tot):
                p_rows.append({"Subject": subj, "Block": b, "block_type": btype, "ch_name": ch,
                               "power_abs": a, "power_rel": rel, "power_db": 10 * np.log10(a)})
            m = pxx.mean(axis=0)
            for fr, v in zip(f, m):
                s_rows.append({"Subject": subj, "Block": b, "block_type": btype,
                               "Frequency": fr, "PSD": v, "PSD_dB": 10 * np.log10(v)})
    return pd.DataFrame(p_rows), pd.DataFrame(s_rows)


def summarise_power(power_df):
    subj = (power_df.groupby(["Subject", "block_type"], as_index=False)
            .agg(mean_power_db=("power_db", "mean"), mean_power_abs=("power_abs", "mean"),
                 mean_power_rel=("power_rel", "mean")))
    grp = (subj.groupby("block_type", as_index=False)
           .agg(group_mean_power_db=("mean_power_db", "mean"), group_sd_power_db=("mean_power_db", "std"),
                group_mean_power_rel=("mean_power_rel", "mean"), group_sd_power_rel=("mean_power_rel", "std"),
                n_subjects=("Subject", "nunique")))
    return subj, grp


def plot_power(power_summary, fmin, fmax):
    fig, ax = plt.subplots(figsize=(7, 5))
    order = sorted(power_summary["block_type"].unique())
    sns.boxplot(data=power_summary, x="block_type", y="mean_power_db", order=order,
                color="lightgray", showfliers=False, ax=ax)
    sns.stripplot(data=power_summary, x="block_type", y="mean_power_db", order=order,
                  hue="Subject", palette="tab10", jitter=0.08, size=7, ax=ax)
    wide = power_summary.pivot(index="Subject", columns="block_type", values="mean_power_db")[order]
    for s in wide.index:  # connect each subject's blocks
        ax.plot(range(len(order)), wide.loc[s].to_numpy(), color="gray", alpha=0.5, zorder=0)
    ax.legend(title="Subject", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_xlabel("Block type")
    ax.set_ylabel("Mean power (dB)")
    ax.set_title(f"Power ({fmin:.2f}–{fmax:.2f} Hz) by block type")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()
    return fig


def plot_spectrum(spectrum_df, fmin, fmax):
    d = spectrum_df[(spectrum_df["Frequency"] >= fmin) & (spectrum_df["Frequency"] <= fmax)]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=d, x="Frequency", y="PSD_dB", hue="block_type", estimator="mean",
                 errorbar="se", ax=ax)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB)")
    ax.set_title("Mean power spectrum by block type (± SE over blocks)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    return fig
