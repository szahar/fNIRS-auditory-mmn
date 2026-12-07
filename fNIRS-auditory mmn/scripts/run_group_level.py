#!/usr/bin/env python
"""
Group-level fNIRS analysis.

Reads what run_subject_level.py saved for one DATASET x ANALYSIS and runs:
  1. channel-wise mixed model over subjects (+ FDR), one-sample t-tests, ROI t-tests
  2. boxplots per contrast (channel and ROI level)
  3. 2D group topographies
  4. channel-level mixed model for the 3D surface projection (3D plot optional)
  5. block power spectra by block type

Tables go to <output_root>/Pilot <DATASET>/<ANALYSIS>/group/, figures to group/figures/.

Run it:
    python scripts/run_group_level.py --dataset SND --analysis block
    python scripts/run_group_level.py --dataset SND --analysis block --exclude 3 4 --flip-sign
or edit the SETTINGS block below and run the file without arguments.
"""

import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# ======================================================================
# SETTINGS (used when the script is run without command-line arguments)
# ======================================================================
SETTINGS = {
    "dataset": "SND",              # "SND" | "ISI" | "ROI"
    "analysis": "block",           # "rest" | "block" | "event"
    "subjects": "all",
    "exclude_subjects": [],        # e.g. [3, 4]
    "chroma": "hbo",
    "flip_sign": False,            # the SND notebook plotted -effect; True reproduces that
    "alpha": 0.05,
    "reference_elc": None,         # .elc for sensor positions if no subject file has a montage
    "surface_contrast": None,      # contrast for the 3D map (None = first one)
    "run_3d": False,               # opens a 3D window (needs pyvistaqt + fsaverage)
    "power_band": (0.01, 0.30),    # Hz
    "power_window_s": 200,
    "power_overlap_s": 100,
    "show_figures": False,
    "overrides": {},               # e.g. {"output_root": "/path/to/Processed"}
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["SND", "ISI", "ROI"])
    p.add_argument("--analysis", required=True, choices=["rest", "block", "event"])
    p.add_argument("--subjects", nargs="+", type=int)
    p.add_argument("--exclude", nargs="+", type=int, default=[])
    p.add_argument("--chroma", default="hbo", choices=["hbo", "hbr"])
    p.add_argument("--flip-sign", action="store_true")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--reference-elc")
    p.add_argument("--surface-contrast")
    p.add_argument("--run-3d", action="store_true")
    p.add_argument("--power-band", nargs=2, type=float, default=[0.01, 0.30], metavar=("FMIN", "FMAX"))
    p.add_argument("--power-window", type=float, default=200)
    p.add_argument("--power-overlap", type=float, default=100)
    p.add_argument("--show", action="store_true", help="open figure windows")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                   help="override settings of src/fnirs_config.py (e.g. output_root=/path)")
    a = p.parse_args()
    overrides = {}
    for item in a.set:
        k, v = item.split("=", 1)
        try:
            overrides[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            overrides[k] = v
    return {
        "dataset": a.dataset, "analysis": a.analysis,
        "subjects": a.subjects or "all", "exclude_subjects": a.exclude,
        "chroma": a.chroma, "flip_sign": a.flip_sign, "alpha": a.alpha,
        "reference_elc": a.reference_elc, "surface_contrast": a.surface_contrast,
        "run_3d": a.run_3d, "power_band": tuple(a.power_band),
        "power_window_s": a.power_window, "power_overlap_s": a.power_overlap,
        "show_figures": a.show or a.run_3d, "overrides": overrides,
    }


def main(s):
    import warnings
    import matplotlib
    if not s["show_figures"]:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    import pandas as pd

    from fnirs_config import make_config
    import fnirs_group as fg

    mne.set_log_level("WARNING")
    warnings.filterwarnings("ignore", category=UserWarning)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    cfg = make_config(s["dataset"], s["analysis"], **s["overrides"])
    out_dir = cfg["out_dir"]
    group_dir = out_dir / "group"
    fig_dir = group_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(figs, name):
        for i, f in enumerate(figs if isinstance(figs, (list, tuple)) else [figs], start=1):
            f.savefig(fig_dir / f"{name}_{i:02d}.png", dpi=120, bbox_inches="tight")
        if not s["show_figures"]:
            plt.close("all")

    run_cfg = fg.load_run_config(out_dir)
    print(f"Results folder: {out_dir}")
    if run_cfg:
        print(f"Subject-level run saved {run_cfg.get('saved')} "
              f"(h_freq {run_cfg.get('h_freq_used')}, MNE {run_cfg.get('mne')})")

    tables = fg.load_group_tables(out_dir, subjects=s["subjects"], exclude=s["exclude_subjects"])
    contrasts = tables["contrasts"]
    has_glm = not contrasts.empty

    # --- 1. statistics ---
    if has_glm:
        mixed = fg.channel_mixed_models(contrasts, alpha=s["alpha"])
        ttests = fg.one_sample_ttests(contrasts, alpha=s["alpha"])
        mixed.to_csv(group_dir / "channel_mixed_models.csv", index=False)
        ttests.to_csv(group_dir / "channel_ttests.csv", index=False)
        print("\nChannel mixed models (lowest p first):")
        print(mixed.sort_values("p_value").head(20).to_string(index=False))

        if contrasts["ROI_name"].notna().any():
            roi = (contrasts.dropna(subset=["ROI_name"])
                   .groupby(["Subject", "Contrast", "Chroma", "ROI_name"], as_index=False)["effect"].mean())
            roi_tests = fg.one_sample_ttests(roi.rename(columns={"ROI_name": "roi"}),
                                             by=("roi", "Contrast", "Chroma"), alpha=s["alpha"])
            roi_tests.to_csv(group_dir / "roi_ttests.csv", index=False)
            print("\nROI t-tests:")
            print(roi_tests.to_string(index=False))

        # --- 2. boxplots ---
        save(fg.plot_contrast_boxplots(contrasts, chroma=s["chroma"], level="channel",
                                       flip_sign=s["flip_sign"]), f"boxplot_channel_{s['chroma']}")
        save(fg.plot_contrast_boxplots(contrasts, chroma=s["chroma"], level="ROI",
                                       flip_sign=s["flip_sign"]), f"boxplot_roi_{s['chroma']}")

        # --- 3. topographies ---
        ref_raw = fg.load_reference_raw(out_dir, subjects=s["subjects"], elc_file=s["reference_elc"])
        save(fg.plot_group_topographies(contrasts, ref_raw, exclude_subjects=s["exclude_subjects"]),
             "topography")

        # --- 4. surface model ---
        contrast = s["surface_contrast"] or contrasts["Contrast"].iloc[0]
        surface_df, _ = fg.channel_model_for_surface(contrasts, contrast, chroma=s["chroma"],
                                                     flip_sign=s["flip_sign"])
        surface_df.to_csv(group_dir / f"surface_model_{contrast}_{s['chroma']}.csv", index=False)
        print(f"\nChannel model for the 3D map ({contrast}, {s['chroma']}):")
        print(surface_df.to_string(index=False))
        if s["run_3d"]:
            mne.viz.set_3d_backend("pyvistaqt")
            fg.plot_surface(ref_raw, surface_df, subjects_dir=cfg["subjects_dir"],
                            value="z", chroma=s["chroma"])
    else:
        print("\nNo GLM results for this analysis: only the power spectra are computed.")

    # --- 5. power spectra ---
    fmin, fmax = s["power_band"]
    raws, block_types = fg.load_blocks(out_dir, subjects=s["subjects"], exclude=s["exclude_subjects"])
    power_df, spectrum_df = fg.block_power(raws, block_types, fmin=fmin, fmax=fmax,
                                           window_s=s["power_window_s"], overlap_s=s["power_overlap_s"])
    power_subject, power_group = fg.summarise_power(power_df)
    power_df.to_csv(group_dir / "power_channels.csv", index=False)
    power_subject.to_csv(group_dir / "power_subjects.csv", index=False)
    power_group.to_csv(group_dir / "power_group.csv", index=False)
    print("\nPower by block type:")
    print(power_group.to_string(index=False))
    save(fg.plot_power(power_subject, fmin, fmax), "power")
    save(fg.plot_spectrum(spectrum_df, fmin, fmax), "spectrum")

    print(f"\nTables in {group_dir}\nFigures in {fig_dir}")
    if s["show_figures"]:
        plt.show()


if __name__ == "__main__":
    main(parse_args() if len(sys.argv) > 1 else SETTINGS)
