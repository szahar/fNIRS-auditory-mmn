"""
fnirs_config.py
===============
Every setting of the subject-level pipeline lives here.

Choose a run with two words:

    DATASET  : "SND" | "ISI" | "ROI"      -> which pilot
    ANALYSIS : "rest" | "block" | "event"  -> how it is processed

    rest  : resting-state recordings only (old 01_preprocessing_rest notebook).
            Preprocessing only, no GLM.
    block : rest + auditory blocks, ONE regressor per block (Rest, Auditory_<label>)
            (old 02_analysis_auditory_with_rest_{SND,ISI,ROI} notebooks).
    event : event-related GLM inside the auditory blocks, standards vs deviants,
            rest used as a z-score baseline (old archive v3 notebook). SND only.

`make_config(DATASET, ANALYSIS, **overrides)` merges, in this order:
    PATHS  ->  DEFAULTS  ->  ANALYSIS_PRESETS[analysis]  ->  DATASET_PRESETS[dataset]
           ->  DATASET_ANALYSIS_PRESETS[(dataset, analysis)]  ->  overrides
and returns a plain dict. Anything can be overridden from the notebook.
"""

from __future__ import annotations

import copy
from pathlib import Path

# ======================================================================
# 1. Paths  (edit these for your machine)
# ======================================================================
PATHS = {
    # Raw data root: <base_root>/<dataset_folder>/{Rest,Auditory}/Raw/SubjectXX/...
    "base_root": Path("/mnt/filearc_eeg/EEG fNIRS auditory/Data"),
    # g.tec optode template file
    "template_xml": Path("/mnt/HDD3/Sélima/Template/optodetemplates.xml"),
    # Where subject-level results are written:
    # <output_root>/Pilot <DATASET>/<analysis>/sub-XX/
    "output_root": Path("/mnt/HDD3/Sélima/fNIRS-EEG project/Processed data"),
    # FreeSurfer subjects dir that contains fsaverage (3D brain maps)
    "subjects_dir": None,  # None -> mne.datasets.fetch_fsaverage() location
}

# ======================================================================
# 2. Defaults shared by all runs
# ======================================================================
DEFAULTS = {
    # --- recording ---
    "template_id": "34",                 # "2 x 4 channel cross"
    "wavelengths": {"hbo": 850, "hbr": 760},
    "has_concentration": True,
    "subjects": "all",                   # "all" or a list, e.g. [1, 3]
    "exclude_subjects": [],

    # --- preprocessing ---
    "remove_upsampling": False,          # undo the recorder's sample repetition
    "set_meas_date": False,
    "od_resample_sfreq": 100.0,          # resample OD before motion correction (None = keep)
    "tddr": True,
    "wavelet": True,
    "wavelet_iqr": 1.5,
    "reorder_by_wavelength": True,       # all 850 nm channels, then all 760 nm, before Beer-Lambert
    "ppf": 6.0,
    "l_freq": 0.01,
    "h_freq": "auto",                    # "auto" = max stimulation rate over the dataset
    "l_trans_bandwidth": 0.01,
    "h_trans_bandwidth": 0.01,
    "cbsi": True,
    "final_sfreq": 10.0,
    "sci_threshold": 0.3,

    # --- montage ---
    # "digitized": per-subject .elc file (find_elc_file + load_digitized_montage)
    # "1010"     : EEG 10-10 positions through `montage_1010_mapping`
    # None       : no montage
    "montage": None,
    "montage_head_size": None,
    "montage_1010_mapping": {
        "D1": "F3", "D2": "F4",
        "S1": "F1", "S2": "FC3", "S3": "F7", "S4": "AF1",
        "S5": "FC4", "S6": "F2", "S7": "FC6", "S8": "AF4",
    },
    "check_specificity": False,          # fold_channel_specificity (needs montage + fsaverage)

    # --- annotations (block / event) ---
    "relabel_fchigh_below": 0.4,         # blocks with 1/min(ISI) below this: "1"->"1_3", "2"->"2_3"
    "start_event_offset": 2.0,           # 's' start event placed this many s before the first sound

    # --- display ---
    "interactive_viewers": False,        # interactive_raw_viewer after each step
    "plot_sci": True,

    # --- ROI channel groups (same optodes, named by where the cap sits) ---
    "regions": {
        "MFG": {"L_MFG": ["S1_D1", "S2_D1", "S3_D1", "S4_D1"],
                "R_MFG": ["S5_D2", "S6_D2", "S7_D2", "S8_D2"]},
        "AG":  {"L_AG":  ["S1_D1", "S2_D1", "S3_D1", "S4_D1"],
                "R_AG":  ["S5_D2", "S6_D2", "S7_D2", "S8_D2"]},
    },
}

# ======================================================================
# 3. Analysis presets
# ======================================================================
ANALYSIS_PRESETS = {
    "rest": {
        "recording_types": ["Rest"],
        "remove_upsampling": True,
        "set_meas_date": True,
        "od_resample_sfreq": None,
        "reorder_by_wavelength": False,
        "l_freq": 0.07,
        "h_freq": 0.13,
        "rest_crop": (15.0, None),       # (tmin, tmax) in s, None = end
        "montage": "1010",
        "run_glm": False,
    },
    "block": {
        "recording_types": ["Rest", "Auditory"],
        "auditory_crop_tmin": 165.0,     # s, start of the analysed auditory segment
        "auditory_crop_after_last": 10.0,  # s kept after the last sound
        "run_glm": True,
        "glm": {
            "hrf_model": "spm",
            "drift_model": "cosine",
            "drift_order": 1,
            "min_onset": -24,
            "oversampling": 50,
            "noise_model": "ar5",
        },
    },
    "event": {
        "recording_types": ["Rest", "Auditory"],
        "auditory_crop_before_first": 0.5,  # s kept before the first sound
        "zscore_to_rest": True,
        "run_glm": True,
        "glm": {
            "hrf_model": "spm",
            "drift_model": "cosine",
            "drift_order": 1,
            "min_onset": -24,
            "oversampling": 50,
            "noise_model": "ar5",
            "high_pass": "auto",         # "auto" = mne_nirs drift_high_pass(raw)
            "block_regressors": True,    # one boxcar per auditory block
            "mask_standards": True,      # keep only standards before a deviant
            "std_dev_min_interval": 1 / 0.3,
            "ridge_alpha": 1.0,
        },
    },
}

# ======================================================================
# 4. Dataset presets
# ======================================================================
# Counterbalancing tables: subject -> label of each AUDITORY block in recording
# order (rest blocks are not counted).
SND_MAP = {
    1: ["P", "M", "P", "M"],
    2: ["M", "P", "M", "P"],
    3: ["P", "M", "P", "M"],
    4: ["M", "P", "P", "M"],
    5: ["P", "M", "M", "P"],
    6: ["M", "M", "P", "P"],
    7: ["P", "M", "M", "P"],   # CHECK: the archive v3 notebook had ["P", "P", "M", "M"]
    8: ["M", "P", "M", "P"],
    9: ["P", "M", "M", "P"],
    10: ["M", "P", "P", "M"],
    # 11-15 only appear in the archive v3 notebook
    11: ["M", "M", "P", "P"],
    12: ["P", "P", "M", "M"],
    13: ["M", "P", "M", "P"],
    14: ["P", "M", "P", "M"],
    15: ["P", "M", "P", "M"],
}

ROI_MAP = {  # F = frontal (MFG) cap position, T = temporal / angular (AG)
    1: ["F", "F", "T", "T"],
    2: ["T", "T", "F", "F"],
    3: ["T", "T", "F", "F"],
    4: ["F", "F", "T", "T"],
}

DATASET_PRESETS = {
    "SND": {
        "dataset_folder": "Pilot SND",
        "block_label_rule": "map",
        "block_label_map": SND_MAP,
        "task_events": ["1", "2"],
        "rest_crop": (0.0, 559.0),
        "montage": "digitized",
        "region_for_label": {"P": "MFG", "M": "MFG"},
    },
    "ISI": {
        "dataset_folder": "Pilot ISI",
        "block_label_rule": "isi",       # '3s' if events 1_3 and 2_3 are present, else '2s'
        "task_events": ["1", "2", "1_3", "2_3"],
        "rest_crop": (0.0, 399.0),
        "montage": None,
        "region_for_label": {"2s": "MFG", "3s": "MFG"},
    },
    "ROI": {
        "dataset_folder": "Pilot ROI",
        "block_label_rule": "map",
        "block_label_map": ROI_MAP,
        "task_events": ["1", "2"],
        "rest_crop": (0.0, 399.0),
        "montage": None,
        "roi_montage_keyword": {"F": "FG", "T": "TG"},  # label -> find_elc_file roi code
        "region_for_label": {"F": "MFG", "T": "AG"},
    },
}

# Settings that depend on both the dataset and the analysis
DATASET_ANALYSIS_PRESETS = {
    ("SND", "rest"): {"montage": "1010"},
    ("ISI", "rest"): {"montage": "1010"},
    ("ROI", "rest"): {"montage": "1010"},

    ("SND", "block"): {
        "glm_high_pass": 0.0004,
        "contrasts": {
            "Auditory_M-Rest": {"Auditory_M": 1, "Rest": -1},
            "Auditory_P-Rest": {"Auditory_P": 1, "Rest": -1},
            "Auditory_M-Auditory_P": {"Auditory_M": 1, "Auditory_P": -1},
        },
    },
    ("ISI", "block"): {
        "glm_high_pass": 0.0003,
        "contrasts": {
            "Auditory_2s-Rest": {"Auditory_2s": 1, "Rest": -1},
            "Auditory_3s-Rest": {"Auditory_3s": 1, "Rest": -1},
        },
    },
    ("ROI", "block"): {
        "glm_high_pass": 0.00125,
        "contrasts": {
            "Auditory_F-Rest": {"Auditory_F": 1, "Rest": -1},
            "Auditory_T-Rest": {"Auditory_T": 1, "Rest": -1},
        },
    },

    ("SND", "event"): {
        # first in each pair = standard, second = deviant
        "event_conditions": ["M_1", "M_2", "P_1", "P_2"],
        "contrasts": {
            "2_M-1_M": {"M_2": 1, "M_1": -1},
            "2_P-1_P": {"P_2": 1, "P_1": -1},
            "Interaction": {"M_2": 1, "M_1": -1, "P_2": -1, "P_1": 1},
        },
        "event_regions": "MFG",
    },
}

VALID_DATASETS = tuple(DATASET_PRESETS)
VALID_ANALYSES = tuple(ANALYSIS_PRESETS)


def _merge(base: dict, new: dict) -> dict:
    """Recursive dict merge (new wins). Count tables / contrasts are replaced, not merged."""
    out = copy.deepcopy(base)
    for k, v in new.items():
        if (
            k in out and isinstance(out[k], dict) and isinstance(v, dict)
            and k in ("glm",)
        ):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def make_config(dataset: str, analysis: str, **overrides) -> dict:
    """Build the full configuration for one run."""
    dataset = dataset.upper()
    analysis = analysis.lower()
    if dataset not in DATASET_PRESETS:
        raise ValueError(f"DATASET must be one of {VALID_DATASETS}, got {dataset!r}")
    if analysis not in ANALYSIS_PRESETS:
        raise ValueError(f"ANALYSIS must be one of {VALID_ANALYSES}, got {analysis!r}")
    if analysis == "event" and (dataset, analysis) not in DATASET_ANALYSIS_PRESETS:
        raise NotImplementedError(
            f"ANALYSIS='event' is only set up for SND (the archive notebook only ran it there). "
            f"Add a ('{dataset}', 'event') entry to DATASET_ANALYSIS_PRESETS to enable it."
        )

    cfg = {k: copy.deepcopy(v) for k, v in PATHS.items()}
    for layer in (
        DEFAULTS,
        ANALYSIS_PRESETS[analysis],
        {k: v for k, v in DATASET_PRESETS[dataset].items()
         if not (analysis == "rest" and k == "rest_crop")},
        DATASET_ANALYSIS_PRESETS.get((dataset, analysis), {}),
        overrides,
    ):
        cfg = _merge(cfg, layer)

    for key in ("base_root", "template_xml", "output_root"):
        cfg[key] = Path(cfg[key])
    if cfg.get("subjects_dir") is not None:
        cfg["subjects_dir"] = Path(cfg["subjects_dir"])

    cfg["dataset"] = dataset
    cfg["analysis"] = analysis
    cfg["dataset_root"] = cfg["base_root"] / cfg["dataset_folder"]
    cfg["annot_root"] = cfg["dataset_root"] / "Auditory" / "Annotations"
    cfg["out_dir"] = cfg["output_root"] / f"Pilot {dataset}" / analysis
    return cfg


def describe_config(cfg: dict) -> str:
    """Short human-readable summary of the settings that change the result."""
    keys = [
        "dataset", "analysis", "subjects", "exclude_subjects", "recording_types",
        "remove_upsampling", "od_resample_sfreq", "tddr", "wavelet", "ppf",
        "l_freq", "h_freq", "cbsi", "final_sfreq", "montage", "rest_crop",
        "auditory_crop_tmin", "auditory_crop_before_first", "glm_high_pass",
        "contrasts", "event_conditions",
    ]
    lines = [f"{k:28s}: {cfg[k]}" for k in keys if k in cfg]
    lines.append(f"{'out_dir':28s}: {cfg['out_dir']}")
    return "\n".join(lines)
