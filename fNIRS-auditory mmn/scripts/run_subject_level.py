#!/usr/bin/env python
"""
Subject-level fNIRS processing.

Choose the run with two settings:

    DATASET  : "SND" | "ISI" | "ROI"       which pilot
    ANALYSIS : "rest" | "block" | "event"  how it is processed

    rest  : resting-state recordings only, preprocessing, no GLM
    block : rest + auditory blocks, one regressor per block type, block-level GLM
    event : event-related GLM inside the auditory blocks (standards vs deviants),
            rest used as z-score baseline. SND only.

Two ways to run it:

1. From a terminal (settings on the command line):
       python scripts/run_subject_level.py --dataset SND --analysis block
       python scripts/run_subject_level.py --dataset ROI --analysis block --subjects 1 3
       python scripts/run_subject_level.py --dataset SND --analysis block --set montage=None h_freq=0.3

2. From an editor (Spyder, VS Code, ...): edit the SETTINGS block below and run the
   file without arguments.

All defaults are in src/fnirs_config.py. Results go to
<output_root>/Pilot <DATASET>/<ANALYSIS>/sub-XX/, figures to .../figures/.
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
    "dataset": "SND",           # "SND" | "ISI" | "ROI"
    "analysis": "block",        # "rest" | "block" | "event"
    "subjects": "all",          # "all" or a list, e.g. [1, 2]
    "exclude_subjects": [],
    "save_results": True,
    "save_figures": True,       # SCI, time courses, design matrices -> figures/
    "show_figures": False,      # open figure windows (needed for interactive viewers)
    "check_elc": None,          # path to a digitized .elc file to check against 10-05
    "rename_files": False,      # add SubjectXX_BlockYY_ prefixes to the raw files on disk
    # Any setting from src/fnirs_config.py, for this run only, e.g.
    #   {"base_root": "/path/to/Data", "output_root": "/path/to/Processed"}
    #   {"montage": "digitized"}, {"h_freq": 0.3}, {"interactive_viewers": True}
    "overrides": {},
}


def parse_value(text):
    """'0.3' -> 0.3, 'None' -> None, '[1,2]' -> [1, 2], anything else stays a string."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["SND", "ISI", "ROI"])
    p.add_argument("--analysis", choices=["rest", "block", "event"])
    p.add_argument("--subjects", nargs="+", type=int, help="subject numbers (default: all)")
    p.add_argument("--exclude", nargs="+", type=int, default=[], help="subjects to skip")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                   help="override any setting of src/fnirs_config.py")
    p.add_argument("--no-save", action="store_true", help="do not write results")
    p.add_argument("--no-figures", action="store_true", help="do not save figures")
    p.add_argument("--show", action="store_true", help="open figure windows")
    p.add_argument("--check-elc", help="check a digitized .elc file against the 10-05 template")
    p.add_argument("--rename-files", action="store_true",
                   help="add SubjectXX_BlockYY_ prefixes to the raw files (asks for confirmation)")
    a = p.parse_args()
    if a.dataset is None or a.analysis is None:
        p.error("--dataset and --analysis are required when arguments are given")
    overrides = {}
    for item in a.set:
        if "=" not in item:
            p.error(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        overrides[k] = parse_value(v)
    return {
        "dataset": a.dataset, "analysis": a.analysis,
        "subjects": a.subjects or "all", "exclude_subjects": a.exclude,
        "save_results": not a.no_save, "save_figures": not a.no_figures,
        "show_figures": a.show, "check_elc": a.check_elc,
        "rename_files": a.rename_files, "overrides": overrides,
    }


def main(s):
    import matplotlib
    if not s["show_figures"]:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    import pandas as pd

    from fnirs_config import describe_config, make_config
    import fnirs_pipeline as fp

    mne.set_log_level("WARNING")
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    cfg = make_config(s["dataset"], s["analysis"], subjects=s["subjects"],
                      exclude_subjects=s["exclude_subjects"], **s["overrides"])
    print(describe_config(cfg))
    fig_dir = cfg["out_dir"] / "figures"

    def save_figures(prefix):
        """Save every open figure as <prefix>_NN.png, then close them."""
        nums = plt.get_fignums()
        if s["save_figures"] and nums:
            fig_dir.mkdir(parents=True, exist_ok=True)
            for i, n in enumerate(nums, start=1):
                plt.figure(n).savefig(fig_dir / f"{prefix}_{i:02d}.png", dpi=120, bbox_inches="tight")
        plt.close("all")

    # --- optional: rename raw files ---
    if s["rename_files"]:
        fp.rename_recordings(cfg, dry_run=True)
        if input("Rename these files? (yes/no): ").strip().lower() == "yes":
            fp.rename_recordings(cfg, dry_run=False)

    # --- optional: digitizer check ---
    if s["check_elc"]:
        import fnirs_montage_qc as mq
        qc = mq.compare_digitized_vs_standard(s["check_elc"])
        mq.plot_montage_qc(qc)
        save_figures(f"montage_qc_{Path(s['check_elc']).stem}")

    # --- 1. recordings ---
    recordings = fp.discover_recordings(cfg)
    print("\nRecordings:")
    print(recordings.assign(file=recordings["file"].map(lambda f: f.name))[
        ["subject", "block", "condition", "date", "time", "file"]].to_string(index=False))

    # --- 2. channels and filter cut-off ---
    channels = fp.build_channels(cfg)
    h_freq = fp.resolve_h_freq(cfg)
    print(f"Band-pass: {cfg['l_freq']} – {h_freq:.4f} Hz")

    # --- 3. subjects ---
    want_plots = s["save_figures"] or s["show_figures"]
    results, failed = {}, {}
    for subject in sorted(recordings["subject"].unique()):
        try:
            res = fp.process_subject(subject, recordings, cfg, channels, h_freq, show_plots=want_plots)
        except Exception as e:  # keep going with the other subjects
            print(f"[ERROR] Subject {subject}: {type(e).__name__}: {e}")
            failed[subject] = f"{type(e).__name__}: {e}"
            plt.close("all")
            continue
        results[subject] = res
        if s["save_results"]:
            fp.save_subject_results(res, cfg)
        save_figures(f"sub-{subject:02d}")

    if s["save_results"]:
        fp.save_config(cfg, h_freq)

    # --- 4. summary ---
    print(f"\n{'=' * 60}\nDone: {len(results)} subject(s) processed -> {cfg['out_dir']}")
    if failed:
        print(f"Failed: {failed}")
    if not results:
        return results

    blocks = pd.concat([r["block_table"] for r in results.values()], ignore_index=True)
    print("\nBlocks:")
    print(blocks[["subject", "block", "condition", "label", "block_type", "fchigh",
                  "duration_processed_s", "montage"]].to_string(index=False))

    qc = pd.concat([r["qc"] for r in results.values()], ignore_index=True)
    low = qc[qc["bad_sci"]]
    print(f"\n{len(low)} channel-block(s) with SCI < {cfg['sci_threshold']} (not excluded)")
    if not low.empty:
        print(low[["subject", "block", "pair", "sci_after"]].to_string(index=False))

    cons = [r["contrasts"] for r in results.values() if r["contrasts"] is not None]
    if cons:
        cons = pd.concat(cons, ignore_index=True)
        print("\nMean contrast effect per subject:")
        print(cons.groupby(["Subject", "Contrast", "Chroma"])["effect"].mean().unstack("Chroma"))
    return results


if __name__ == "__main__":
    main(parse_args() if len(sys.argv) > 1 else SETTINGS)
