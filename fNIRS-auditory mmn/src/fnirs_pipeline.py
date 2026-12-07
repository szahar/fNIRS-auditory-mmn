"""
fnirs_pipeline.py
=================
Subject-level fNIRS pipeline: find recordings -> build Raw objects ->
preprocess each block -> crop and label blocks -> concatenate -> first-level GLM
-> save everything to disk for the group-level notebook.

All choices come from the config dict made by `fnirs_config.make_config`.
The three analyses ("rest", "block", "event") share the same steps; only
the branches marked `if cfg["analysis"] == ...` differ.

This is a port of the code in the original notebooks
(01_preprocessing_rest, 02_analysis_auditory_with_rest_{SND,ISI,ROI},
archive 02_analysis_auditory_v3). Places where behaviour was changed on
purpose are marked `NOTE (change):`.
"""

from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import mat73
import mne
import mne_nirs
import numpy as np
import pandas as pd
from mne.baseline import rescale
from mne.io.constants import FIFF
from mne.preprocessing.nirs import temporal_derivative_distribution_repair
from scipy.io import loadmat
from sklearn.linear_model import Ridge

from fnirs_utils import (
    Channel,
    estimate_repetition_factor,
    find_elc_file,
    get_fnirs_layout,
    hmrR_MotionCorrectWavelet_matched,
    infer_condition_label,
    interactive_raw_viewer,
    keep_only_pre_deviant_standards,
    load_digitized_montage,
    load_optode_template,
    quality_metrics,
    remove_specific_events,
)

_DT_RE = re.compile(r"\d{2}_\d{2}_\d{4}_\d{2}_\d{2}_\d{2}")


def _desc(annotations):
    """Annotation descriptions as a plain fixed-width str array (works with NumPy 2 StringDType)."""
    return np.array([str(d) for d in annotations.description], dtype=str)


# ======================================================================
# 1. Finding recordings
# ======================================================================

def _parse_datetime(stem):
    m = _DT_RE.findall(stem)
    if not m:
        return None
    d, mo, y, h, mi, s = map(int, m[0].split("_"))
    return datetime(y, mo, d, h, mi, s)


def discover_recordings(cfg, assign_missing_blocks=True):
    """
    List the fNIRS .mat files of the dataset.

    Looks in <dataset_root>/<Rest|Auditory>/Raw/<subject folder>/ for files whose
    name contains "fnirs". Subject and block numbers are read from the
    "SubjectXX_BlockYY_" prefix written by `rename_recordings`. Files without a
    block number get one from recording order (all fNIRS files of a subject,
    rest and auditory together, sorted by the date-time in the file name),
    which is the same rule the renaming used.

    Returns a DataFrame with one row per recording.
    """
    rows = []
    for rtype in cfg["recording_types"]:
        raw_dir = cfg["dataset_root"] / rtype / "Raw"
        if not raw_dir.is_dir():
            raise FileNotFoundError(f"Folder not found: {raw_dir}")
        for subj_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
            for f in sorted(subj_dir.iterdir()):
                if not f.is_file() or "fnirs" not in f.name.lower() or f.suffix.lower() != ".mat":
                    continue
                name = f.name.lower()
                m_subj = re.search(r"subject(\d+)", name) or re.search(r"(\d+)$", subj_dir.name)
                if m_subj is None:
                    print(f"[skip] no subject number in {f}")
                    continue
                m_block = re.search(r"block(\d+)", name)
                dt = _parse_datetime(f.stem)
                if "restingstate" in name:
                    condition = "Rest"
                elif "audiostimulation" in name:
                    condition = "Auditory"
                else:
                    condition = rtype
                rows.append({
                    "subject": int(m_subj.group(1)),
                    "block": int(m_block.group(1)) if m_block else None,
                    "condition": condition,
                    "recording_type": rtype,
                    "datetime": dt,
                    "date": dt.strftime("%Y-%m-%d") if dt else "",
                    "time": dt.strftime("%H:%M:%S") if dt else "",
                    "file": f,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No fNIRS .mat files found under {cfg['dataset_root']}")

    if assign_missing_blocks and df["block"].isna().any():
        for subj, idx in df.groupby("subject").groups.items():
            sub = df.loc[idx]
            if sub["block"].isna().any():
                order = sub.sort_values("datetime").index
                df.loc[order, "block"] = np.arange(1, len(order) + 1)
                print(f"Subject {subj}: block numbers taken from recording order "
                      f"(files are not renamed yet).")
    df["block"] = df["block"].astype("Int64")

    # subject selection
    if cfg["subjects"] != "all":
        df = df[df["subject"].isin([int(s) for s in cfg["subjects"]])]
    if cfg["exclude_subjects"]:
        df = df[~df["subject"].isin([int(s) for s in cfg["exclude_subjects"]])]

    return df.sort_values(["subject", "block"]).reset_index(drop=True)


def rename_recordings(cfg, dry_run=True):
    """
    Prefix each fNIRS file with "SubjectXX_BlockYY_" (block = recording order).
    Same rule as the renaming step of the original notebooks.
    Run once with dry_run=True to see what would change.
    """
    df = discover_recordings({**cfg, "subjects": "all", "exclude_subjects": []},
                             assign_missing_blocks=False)
    for subj, sub in df.groupby("subject"):
        sub = sub.sort_values("datetime")
        for block, (_, r) in enumerate(sub.iterrows(), start=1):
            f = r["file"]
            if re.match(r"subject\d+_block\d+_", f.name.lower()):
                continue
            new = f.with_name(f"Subject{subj:02d}_Block{block:02d}_{f.name}")
            print(("[dry run] " if dry_run else "") + f"{f.name} -> {new.name}")
            if not dry_run:
                f.rename(new)


# ======================================================================
# 2. Channels from the optode template
# ======================================================================

def build_channels(cfg):
    """
    Read the optode template and return the channel list ordered as in the
    recording: for each source-detector pair (sorted by name), HbO/850 nm then
    HbR/760 nm.
    """
    root_xml = load_optode_template(cfg["template_xml"])
    tpl = next((t for t in root_xml.findall(".//OptodeTemplate")
                if t.get("ID") == str(cfg["template_id"])), None)
    if tpl is None:
        raise ValueError(f"No optode template with ID {cfg['template_id']} in {cfg['template_xml']}")

    rx_dict, tx_dict = {}, {}
    for sub in tpl.findall(".//SubTemplate"):
        scale_node = tpl.find(f".//PositionScale[@IDSubTemplate='{sub.attrib.get('ID')}']")
        scale = float(scale_node.text) if scale_node is not None else 1.0
        for rx in sub.findall("./RXOptode"):
            rx_dict[rx.attrib["ID"]] = {"X": float(rx.findtext("X", "0")) * scale,
                                        "Y": float(rx.findtext("Y", "0")) * scale}
        for tx in sub.findall("./TXOptode"):
            tx_dict[tx.attrib["ID"]] = {"X": float(tx.findtext("X", "0")) * scale,
                                        "Y": float(tx.findtext("Y", "0")) * scale}

    channels = []
    for comb in tpl.findall(".//combination"):
        rx_id, tx_id = comb.find("RXOptodeID").text, comb.find("TXOptodeID").text
        rx, tx = rx_dict[rx_id], tx_dict[tx_id]
        midpoint = [(rx["X"] + tx["X"]) / 2, (rx["Y"] + tx["Y"]) / 2]
        base = f"S{tx_id}_D{rx_id}"
        for key, wl in cfg["wavelengths"].items():
            ch = Channel(name=base, det=int(rx_id), src=int(tx_id), midpoint=midpoint,
                         rx_coord=[rx["X"], rx["Y"]], tx_coord=[tx["X"], tx["Y"]], wl=wl)
            ch.deltaOD_name = f"{base} {wl}"
            ch.deltaC_name = f"{base} {key}"
            channels.append(ch)

    wl_order = [cfg["wavelengths"]["hbo"], cfg["wavelengths"]["hbr"]]
    ordered = []
    for base in sorted({c.name for c in channels}):
        for wl in wl_order:
            ordered.append(next(c for c in channels if c.name == base and c.wl == wl))
    print(f"Template {cfg['template_id']} ({tpl.get('name')}): "
          f"{len(ordered) // 2} channels -> {', '.join(sorted({c.name for c in ordered}))}")
    return ordered


# ======================================================================
# 3. Annotations and filter cut-off
# ======================================================================

def annotation_file(cfg, subject, block):
    return cfg["annot_root"] / f"Subject{subject:02d}_Block{block:02d}_annotations.mat"


def _mat_str(x):
    """One description from loadmat: works for char arrays and for cell arrays of strings."""
    while isinstance(x, np.ndarray):
        if x.size == 0:
            return ""
        x = x.item() if x.size == 1 else "".join(map(str, x.ravel()))
    return str(x).strip()


def read_block_annotations(cfg, subject, block):
    """Read one auditory block's annotation file. Returns None if it is missing."""
    f = annotation_file(cfg, subject, block)
    if not f.exists():
        return None
    mat = loadmat(f)
    onsets = np.atleast_1d(mat["onset_sec"].squeeze()).astype(float)
    durations = np.atleast_1d(mat["duration"].squeeze()).astype(float)
    desc = [_mat_str(d) for d in np.atleast_1d(mat["description"].squeeze())]
    fchigh = 1 / np.min(np.diff(onsets)) if len(onsets) > 1 else None
    return {"onsets": onsets, "durations": durations, "descriptions": desc, "fchigh": fchigh}


def resolve_h_freq(cfg):
    """
    Low-pass cut-off for the band-pass filter.

    "auto" = the highest stimulation rate (1 / shortest ISI) over ALL annotation
    files of the dataset, as in the original notebooks.
    NOTE (change): the notebooks took the maximum over the subjects that were
    loaded in that session, so running one subject could give another cut-off.
    Here it is always computed over every annotation file, so a subject gets
    the same filter whether it is processed alone or with the others.
    """
    if cfg["h_freq"] != "auto":
        return float(cfg["h_freq"])
    files = sorted(cfg["annot_root"].glob("*_annotations.mat"))
    rates = []
    for f in files:
        m = re.search(r"subject(\d+)_block(\d+)", f.name.lower())
        if not m:
            continue
        a = read_block_annotations(cfg, int(m.group(1)), int(m.group(2)))
        if a and a["fchigh"] is not None:
            rates.append(a["fchigh"])
    if not rates:
        raise FileNotFoundError(f"h_freq='auto' but no annotation files in {cfg['annot_root']}")
    h = float(np.max(rates))
    print(f"h_freq = {h:.4f} Hz (max stimulation rate over {len(rates)} annotation files)")
    return h


# ======================================================================
# 4. Loading one block
# ======================================================================

def _set_locs(raw, channels, coil_types):
    for idx, ch in enumerate(channels):
        loc = raw.info["chs"][idx]["loc"]
        loc[:3] = np.array([*ch.midpoint, 0]) / 1000
        loc[3:6] = np.array([*ch.tx_coord, 0]) / 1000
        loc[6:9] = np.array([*ch.rx_coord, 0]) / 1000
        loc[9] = ch.wl
        raw.info["chs"][idx]["coil_type"] = coil_types[idx]


def load_block(rec, cfg, channels):
    """
    Load one recording and return (od_raw, c_raw, info_dict), or None when an
    auditory block has no annotation file (it is skipped, as before).
    """
    subj, block = int(rec["subject"]), int(rec["block"])
    data = mat73.loadmat(rec["file"])
    y, sr = np.asarray(data["y"]), float(data["SR"])

    layout = get_fnirs_layout(channels, wavelengths=cfg["wavelengths"],
                              include_stim=True, has_deltaC=cfg["has_concentration"])
    sl = layout["slices"]
    od = y[sl[0], :]
    conc = y[sl[1], :] if cfg["has_concentration"] else None
    sci_device = y[sl[2], :] if len(sl) > 2 else None

    if cfg["remove_upsampling"]:
        factor = max(int(estimate_repetition_factor(od)), 1)
        od, sfreq = od[:, ::factor], sr / factor
        conc = conc[:, ::factor] if conc is not None else None
    else:
        factor, sfreq = 1, sr

    # --- annotations (auditory blocks) ---
    annot, fchigh = None, None
    if rec["condition"] == "Auditory":
        a = read_block_annotations(cfg, subj, block)
        if a is None:
            print(f"[WARNING] No annotations for Subject {subj}, Block {block} "
                  f"({annotation_file(cfg, subj, block).name}) -> block skipped")
            return None
        fchigh = a["fchigh"]
        desc = a["descriptions"]
        if fchigh is not None and fchigh < cfg["relabel_fchigh_below"]:
            desc = ["1_3" if d == "1" else "2_3" if d == "2" else d for d in desc]
        onsets, durations = a["onsets"], a["durations"]
        start = max(0.0, onsets[0] - cfg["start_event_offset"]) if len(onsets) else 0.0
        annot = mne.Annotations(onset=np.insert(onsets, 0, start),
                                duration=np.insert(durations, 0, 1e-6),
                                description=np.insert(np.array(desc, dtype=object), 0, "s"))

    meas_date = None
    if cfg["set_meas_date"] and rec["date"]:
        meas_date = datetime.strptime(f"{rec['date']} {rec['time']}",
                                      "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)

    # --- ΔOD ---
    od_info = mne.create_info([c.deltaOD_name for c in channels], sfreq, "fnirs_od")
    od_raw = mne.io.RawArray(od, od_info, verbose=False)
    if meas_date is not None:
        od_raw.set_meas_date(meas_date)
    _set_locs(od_raw, channels, [FIFF.FIFFV_COIL_FNIRS_OD] * len(channels))
    if annot is not None:
        od_raw.set_annotations(annot)

    # --- ΔC (recorder's own concentrations, kept for reference) ---
    c_raw = None
    if conc is not None:
        wl_to_chrom = {cfg["wavelengths"]["hbo"]: "hbo", cfg["wavelengths"]["hbr"]: "hbr"}
        types = [wl_to_chrom[c.wl] for c in channels]
        c_raw = mne.io.RawArray(conc, mne.create_info([c.deltaC_name for c in channels],
                                                      sfreq, types), verbose=False)
        if meas_date is not None:
            c_raw.set_meas_date(meas_date)
        _set_locs(c_raw, channels, [FIFF.FIFFV_COIL_FNIRS_HBO if t == "hbo"
                                    else FIFF.FIFFV_COIL_FNIRS_HBR for t in types])
        if annot is not None:
            c_raw.set_annotations(annot)

    info = {
        "subject": subj, "block": block, "condition": rec["condition"],
        "file": str(rec["file"]), "date": rec["date"], "time": rec["time"],
        "sfreq_file": sr, "upsampling_factor": factor, "sfreq": sfreq,
        "fchigh": fchigh, "duration_s": od_raw.times[-1],
        "sci_device_mean": (np.mean(sci_device, axis=1) if sci_device is not None else None),
    }
    return od_raw, c_raw, info


# ======================================================================
# 5. Montage
# ======================================================================

def montage_from_1010(mapping, head_radius=0.09):
    """
    fNIRS montage from EEG 10-10 positions (sphere scaled to `head_radius` m).
    NOTE (change): the original cell multiplied the fiducials by head_radius
    twice, which put nasion/LPA/RPA ~11x too close to the head centre.
    """
    from eeg_positions import get_elec_coords
    names = list(dict.fromkeys(list(mapping.values()) + ["NAS", "LPA", "RPA"]))
    df = get_elec_coords(elec_names=names, system="1010", dim="3d", drop_landmarks=False)
    pos = {r["label"]: np.array([r["x"], r["y"], r["z"]]) * head_radius for _, r in df.iterrows()}
    return mne.channels.make_dig_montage(
        ch_pos={k: pos[v] for k, v in mapping.items()},
        nasion=pos["NAS"], lpa=pos["LPA"], rpa=pos["RPA"], coord_frame="head")


def get_montage(cfg, subject, label=None):
    """Montage for one block, following cfg['montage']."""
    kind = cfg["montage"]
    if kind is None:
        return None, None
    if kind == "1010":
        return montage_from_1010(cfg["montage_1010_mapping"]), "10-10 template"
    if kind == "digitized":
        roi_code = None
        if cfg["dataset"] == "ROI":
            roi_code = cfg.get("roi_montage_keyword", {}).get(label, label)
        elc = find_elc_file(cfg["base_root"], cfg["dataset"], subject, roi_for_block=roi_code)
        return load_digitized_montage(elc, head_size=cfg["montage_head_size"]), elc.name
    raise ValueError(f"Unknown montage setting {kind!r}")


# ======================================================================
# 6. Block labels
# ======================================================================

def block_label(cfg, subject, auditory_index, annotations):
    """
    Label of an auditory block:
      rule "map": cfg['block_label_map'][subject][auditory_index]  (SND: P/M, ROI: F/T)
      rule "isi": '3s' if events 1_3 and 2_3 are present, else '2s'  (ISI)

    `auditory_index` counts auditory blocks only (0 = first auditory block).
    NOTE (change): the SND notebook used block_num - 1, i.e. it also counted the
    rest recording. That only gives the right label when the rest block is
    recorded last; counting auditory blocks (as the ROI notebook did) is right
    in both cases.
    """
    rule = cfg["block_label_rule"]
    if rule == "isi":
        d = set(_desc(annotations))
        return "3s" if {"1_3", "2_3"} <= d else "2s"
    if rule == "map":
        table = cfg["block_label_map"]
        if subject not in table:
            raise KeyError(f"Subject {subject} is missing from block_label_map "
                           f"(fnirs_config, dataset {cfg['dataset']}). Add its block order.")
        if auditory_index >= len(table[subject]):
            raise IndexError(f"Subject {subject} has more auditory blocks than entries in "
                             f"block_label_map ({table[subject]}).")
        return table[subject][auditory_index]
    raise ValueError(f"Unknown block_label_rule {rule!r}")


# ======================================================================
# 7. Preprocessing one block
# ======================================================================

def preprocess_block(od_raw, cfg, channels, h_freq, montage=None, title=""):
    """
    ΔOD -> (resample) -> TDDR -> wavelet -> Beer-Lambert -> band-pass -> CBSI.
    Returns (raw_haemo, qc) where qc holds SCI before/after.
    """
    view = cfg["interactive_viewers"]
    od = od_raw.copy()
    if montage is not None:
        od.set_montage(montage)
    if view:
        interactive_raw_viewer(od, window_sec=12, n_visible_ch=16, var_name=f"ΔOD raw {title}")

    if cfg["od_resample_sfreq"]:
        od.resample(sfreq=cfg["od_resample_sfreq"], npad="auto")

    sci_before, _ = quality_metrics(od)

    if cfg["tddr"]:
        od = temporal_derivative_distribution_repair(od)
        if view:
            interactive_raw_viewer(od, window_sec=12, n_visible_ch=16, var_name=f"After TDDR {title}")

    if cfg["wavelet"]:
        n = od.info["nchan"]
        cleaned = hmrR_MotionCorrectWavelet_matched(
            [od.get_data().T], [np.ones(n, dtype=int)], [np.ones(n, dtype=int)],
            iqr_value=cfg["wavelet_iqr"], turnon=1)[0]
        od_w = mne.io.RawArray(cleaned.T, od.info.copy(), first_samp=od.first_samp, verbose=False)
        od_w.set_annotations(od.annotations.copy())
        od = od_w

    sci_after, bads = quality_metrics(od)

    names = [c.deltaOD_name for c in channels]
    od = od.copy().pick(names)
    if cfg["reorder_by_wavelength"]:
        hbo_wl, hbr_wl = cfg["wavelengths"]["hbo"], cfg["wavelengths"]["hbr"]
        od.reorder_channels([c.deltaOD_name for c in channels if c.wl == hbo_wl]
                            + [c.deltaOD_name for c in channels if c.wl == hbr_wl])

    haemo = mne.preprocessing.nirs.beer_lambert_law(od, ppf=cfg["ppf"])
    if view:
        interactive_raw_viewer(haemo, window_sec=12, n_visible_ch=16, var_name=f"HbO/HbR {title}")

    haemo = haemo.filter(l_freq=cfg["l_freq"], h_freq=h_freq,
                         l_trans_bandwidth=cfg["l_trans_bandwidth"],
                         h_trans_bandwidth=cfg["h_trans_bandwidth"], verbose=False)
    if view:
        interactive_raw_viewer(haemo, window_sec=12, n_visible_ch=16, var_name=f"Filtered {title}")

    if cfg["cbsi"]:
        haemo = mne_nirs.signal_enhancement.enhance_negative_correlation(haemo)
        if view:
            interactive_raw_viewer(haemo, window_sec=12, n_visible_ch=16, var_name=f"CBSI {title}")

    pair_names = sorted({c.name for c in channels})
    qc = pd.DataFrame({"pair": pair_names,
                       "sci_before": np.asarray(sci_before)[:len(pair_names)],
                       "sci_after": np.asarray(sci_after)[:len(pair_names)]})
    qc["bad_sci"] = qc["sci_after"] < cfg["sci_threshold"]
    return haemo, qc


def plot_sci(qc, title=""):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(qc["pair"], qc["sci_before"], "o-", label="SCI before")
    ax.plot(qc["pair"], qc["sci_after"], "s-", label="SCI after")
    ax.axhline(0.3, ls="--", c="0.5", lw=0.8)
    ax.set_xlabel("Channel")
    ax.set_ylabel("SCI")
    ax.set_title(f"Scalp Coupling Index before vs after motion correction {title}")
    ax.legend()
    plt.tight_layout()
    plt.show()
    return fig


# ======================================================================
# 8. Cropping and labelling blocks
# ======================================================================

def _reset_time(raw_cropped):
    """New RawArray starting at t = 0, annotations shifted with it (as in the notebooks)."""
    old = raw_cropped.annotations.copy()
    raw0 = mne.io.RawArray(raw_cropped.get_data(), raw_cropped.info.copy(), verbose=False)
    raw0.set_annotations(mne.Annotations(onset=old.onset - raw_cropped.first_time,
                                         duration=old.duration, description=_desc(old)))
    return raw0


def crop_block(raw, cfg, is_auditory):
    """Crop one preprocessed block according to the analysis."""
    tlast = raw.times[-1]
    if cfg["analysis"] == "rest" or not is_auditory:
        tmin, tmax = cfg["rest_crop"]
        tmax = tlast if tmax is None else min(tmax, tlast)
        return raw.copy().crop(tmin=tmin, tmax=tmax)

    on = raw.annotations.onset
    if cfg["analysis"] == "block":
        # NOTE (change): the SND notebook's t_max line was missing (it reused a
        # value left over from another cell); this is the ISI/ROI rule.
        tmin = cfg["auditory_crop_tmin"]
        tmax = min(on[-1] + cfg["auditory_crop_after_last"], tlast)
    else:  # event
        tmin = on[0] - cfg["auditory_crop_before_first"]
        tmax = tlast
    return _reset_time(raw.copy().crop(tmin=tmin, tmax=tmax))


def label_block(raw, cfg, label):
    """
    Set the annotations used by the GLM.

    block : one annotation per block spanning the whole block
            ("Auditory_<label>" at the first task event, or "Rest" at 0).
    event : auditory -> keep the 's' start event and prefix every sound with
            "<label>_" (e.g. "P_1"); rest -> one "Rest" spanning the block.
    rest  : annotations left as they are.
    Returns (raw, block_type).
    """
    ann = raw.annotations
    task = set(cfg.get("task_events", []))
    task_idx = [i for i, d in enumerate(_desc(ann)) if d in task]

    if cfg["analysis"] == "rest":
        return raw, "Rest"

    if not task_idx and len(ann) > 0 and cfg["analysis"] == "block":
        raise ValueError("Annotations are present, but no valid auditory event was found: "
                         f"{ann.description.tolist()}")

    duration = raw.n_times / raw.info["sfreq"]
    if cfg["analysis"] == "block":
        if task_idx:
            i0 = task_idx[0]
            block_type = f"Auditory_{label}"
            raw.set_annotations(mne.Annotations(onset=[ann.onset[i0]], duration=[duration],
                                                description=[block_type], orig_time=ann.orig_time))
        else:
            block_type = "Rest"
            raw.set_annotations(mne.Annotations(onset=[0.0], duration=[duration],
                                                description=["Rest"]))
        # NOTE: the notebooks called set_durations(block duration) afterwards; same result.
        return raw, block_type

    # event
    if task_idx:
        desc = _desc(ann)
        new_desc = np.concatenate((desc[:1], np.char.add(f"{label}_", desc[1:])))
        raw.set_annotations(mne.Annotations(onset=ann.onset, duration=ann.duration,
                                            description=new_desc, orig_time=ann.orig_time))
        return raw, f"Auditory_{label}"
    sf = raw.info["sfreq"]
    raw.set_annotations(mne.Annotations(onset=[raw.first_samp / sf],
                                        duration=[(raw.last_samp - raw.first_samp) / sf],
                                        description=["Rest"]))
    return raw, "Rest"


# ======================================================================
# 9. Concatenation
# ======================================================================

def _drop_bad_edge(raw):
    d = _desc(raw.annotations)
    keep = np.array([not (x.lower().startswith("bad") or x.lower().startswith("edge")) for x in d])
    a = raw.annotations
    raw.set_annotations(mne.Annotations(onset=a.onset[keep], duration=a.duration[keep],
                                        description=d[keep], orig_time=None))
    return raw


def concatenate_blocks(blocks, cfg):
    """
    Join a subject's processed blocks (dict block -> Raw) in block order.
    event: z-score every channel to the rest block, then keep only the task
           part (first 's' to last sound), as in the archive notebook.
    """
    raws = [blocks[b].copy() for b in sorted(blocks)]
    raw = raws[0] if len(raws) == 1 else mne.concatenate_raws(raws)

    if cfg["analysis"] == "event" and len(raws) > 1:
        a = raw.annotations
        d = _desc(a)
        if "Rest" not in d or "s" not in d:
            warnings.warn("event analysis: no Rest or no 's' annotation -> z-scoring skipped")
        else:
            t_rest = a.onset[d == "Rest"][0]
            rest_dur = a.duration[d == "Rest"][0]
            t_task = a.onset[d == "s"][0]
            t_end = a.onset[d != "Rest"][-1]
            if cfg["zscore_to_rest"]:
                if t_rest < t_task:
                    baseline = (int(t_rest), int(t_task))      # as in the notebook
                else:
                    # NOTE (change): rest recorded after the task -> use the rest block itself
                    baseline = (t_rest, t_rest + rest_dur)
                raw = raw.apply_function(rescale, times=raw.times, baseline=baseline, mode="zscore")
            raw = _reset_time(raw.copy().crop(tmin=int(t_task), tmax=t_end, include_tmax=True))

    return _drop_bad_edge(raw)


# ======================================================================
# 10. ROI columns
# ======================================================================

def _label_from(text):
    """'Auditory_M' -> 'M', 'P_1' -> 'P'."""
    text = str(text)
    if text.startswith("Auditory_"):
        return text[len("Auditory_"):]
    if "_" in text:
        return text.split("_")[0]
    return None


def add_roi_columns(df, cfg, label_col):
    """
    Add ROI_TYPE (MFG / AG, from the block label) and ROI_name (L_MFG, R_AG, ...)
    for each channel row. For contrasts the label is taken from the condition
    with a positive weight.
    """
    if df.empty:
        return df
    df = df.copy()
    region_for_label = cfg.get("region_for_label", {})
    default_region = next(iter(region_for_label.values()), "MFG")

    def row_region(val):
        lab = _label_from(val)
        return region_for_label.get(lab, default_region)

    if label_col == "Contrast":
        pos = {name: next((c for c, w in weights.items() if w > 0), None)
               for name, weights in cfg.get("contrasts", {}).items()}
        df["ROI_TYPE"] = df["Contrast"].map(lambda c: row_region(pos.get(c, c)))
    else:
        df["ROI_TYPE"] = df[label_col].map(row_region)

    def roi_name(row):
        pair = str(row["ch_name"]).split()[0]
        for name, chans in cfg["regions"].get(row["ROI_TYPE"], {}).items():
            if pair in chans:
                return name
        return np.nan

    df["ROI_name"] = df.apply(roi_name, axis=1)
    return df


# ======================================================================
# 11. First-level GLM
# ======================================================================

def _design_matrix(raw, cfg, high_pass, add_regs=None, add_reg_names=None):
    g = cfg["glm"]
    return mne_nirs.experimental_design.make_first_level_design_matrix(
        raw, stim_dur=raw.annotations.duration, hrf_model=g["hrf_model"],
        drift_model=g["drift_model"], high_pass=high_pass, drift_order=g["drift_order"],
        add_regs=add_regs, add_reg_names=add_reg_names,
        min_onset=g["min_onset"], oversampling=g["oversampling"])


def _contrast_vector(design_cols, weights):
    vec = np.zeros(len(design_cols))
    for i, col in enumerate(design_cols):
        if col in weights:
            vec[i] = weights[col]
    return vec


def run_block_glm(raw, cfg, subject, verbose=True):
    """
    GLM with one regressor per block type (Rest, Auditory_<label>), as in the
    with_rest notebooks. `effect` of a contrast = weighted sum of the condition
    betas (beta difference for the usual +1/-1 contrasts).
    Returns (design_matrix, theta_df, contrast_df), or None if a condition is missing.
    """
    contrasts = cfg["contrasts"]
    required = sorted({c for w in contrasts.values() for c in w})
    present = set(_desc(raw.annotations))
    missing = set(required) - present
    if missing:
        print(f"[WARNING] Subject {subject}: missing annotations {missing} -> GLM skipped")
        return None

    dm = _design_matrix(raw, cfg, cfg["glm_high_pass"])
    cols = list(dm.columns)
    if verbose:
        print("Design matrix columns:", cols)
    missing = [c for c in required if c not in cols]
    if missing:
        print(f"[WARNING] Subject {subject}: missing design regressors {missing} -> GLM skipped")
        return None

    glm = mne_nirs.statistics.run_glm(raw, dm, noise_model=cfg["glm"]["noise_model"])
    theta = glm.to_dataframe().copy()
    theta["Subject"] = subject

    betas = (theta.loc[theta["Condition"].isin(required), ["ch_name", "Condition", "theta"]]
             .pivot(index="ch_name", columns="Condition", values="theta").reset_index())

    tables = []
    for name, weights in contrasts.items():
        vec = _contrast_vector(cols, weights)
        if np.all(vec == 0):
            print(f"[WARNING] Subject {subject}: empty contrast vector for {name}")
            continue
        con = glm.compute_contrast(vec.reshape(1, -1)).to_dataframe().copy()
        con["Subject"] = subject
        con["Contrast"] = name
        eff = betas[["ch_name"]].copy()
        eff["effect"] = sum(w * betas[c] for c, w in weights.items())
        con = con.drop(columns=["effect"], errors="ignore").merge(eff, on="ch_name", how="left")
        tables.append(con)

    con_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    theta = add_roi_columns(theta, cfg, "Condition")
    con_df = add_roi_columns(con_df, cfg, "Contrast")
    return dm, theta, con_df


def run_event_glm(raw, cfg, subject, verbose=True):
    """
    Event-related GLM inside the auditory blocks (archive v3 notebook):
    standards kept only before a deviant, one boxcar regressor per auditory
    block, ridge betas, contrasts from cfg['contrasts'], ROI averages.

    NOTE (change): the archive version replaced the Condition column with
    "1"/"2" before writing the ridge betas, so the ridge `theta` never matched
    and was never stored. Here Condition is kept and the short label goes to
    a separate ConditionGroup column (as in fnirs_utils.run_fNIRS_glm_index_masked).
    """
    g = cfg["glm"]
    conditions = cfg["event_conditions"]
    regions = cfg["regions"][cfg["event_regions"]]
    descs = set(_desc(raw.annotations))
    valid = [c for c in conditions if c in descs]
    if not valid:
        print(f"[WARNING] Subject {subject}: none of {conditions} found -> GLM skipped")
        return None
    if verbose:
        print(f"Conditions found: {valid}")

    add_regs, add_names = None, None
    if g["block_regressors"]:
        starts = sorted(o for o, d in zip(raw.annotations.onset, raw.annotations.description) if d == "s")
        starts.append(raw.times[-1] + 1.0)
        regs = []
        for i in range(len(starts) - 1):
            regs.append(((raw.times >= starts[i]) & (raw.times < starts[i + 1])).astype(float))
        if regs:
            add_regs, add_names = np.array(regs).T, [f"Block_{i + 1}" for i in range(len(regs))]

    raw_clean = remove_specific_events(raw.copy(), *valid)
    high_pass = (mne_nirs.experimental_design.drift_high_pass(raw_clean)
                 if g["high_pass"] == "auto" else g["high_pass"])

    raw_m = (keep_only_pre_deviant_standards(raw_clean, conditions=conditions,
                                             min_interval=g["std_dev_min_interval"],
                                             irrelevant_label="i")
             if g["mask_standards"] else raw_clean)

    dm = _design_matrix(raw_m, cfg, high_pass, add_regs, add_names)
    cols = list(dm.columns)
    glm = mne_nirs.statistics.run_glm(raw_m, dm, noise_model=g["noise_model"])
    theta = glm.to_dataframe().copy()
    theta["Subject"] = subject
    theta["ConditionGroup"] = theta["Condition"].map(
        lambda x: infer_condition_label(x) if str(x) in conditions else np.nan)

    # ridge betas
    betas = {}
    if g.get("ridge_alpha"):
        X, data = dm.to_numpy(), raw_m.get_data().T
        for i, ch in enumerate(raw_m.ch_names):
            b = Ridge(alpha=g["ridge_alpha"], fit_intercept=True).fit(X, data[:, i]).coef_
            betas[ch] = b
            for j, col in enumerate(cols):
                theta.loc[(theta["ch_name"] == ch) & (theta["Condition"] == col), "theta_ridge"] = b[j]

    tables = []
    for name, weights in cfg["contrasts"].items():
        absent = [c for c in weights if c not in cols]
        if absent:
            print(f"[WARNING] Subject {subject}: contrast {name} needs {absent} -> skipped")
            continue
        vec = _contrast_vector(cols, weights)
        con = glm.compute_contrast(vec.reshape(1, -1)).to_dataframe().copy()
        if betas:
            con["effect"] = con["ch_name"].map(lambda ch: betas[ch] @ vec)
        con["Contrast"] = name
        con["Subject"] = subject
        con["ConditionGroup"] = infer_condition_label(name)
        tables.append(con)
    con_df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()

    def roi_effect(df, value_col):
        if df.empty or value_col not in df:
            return df
        df = df.copy()
        df["ROI_effect"], df["ROI_name"] = np.nan, np.nan
        df["ROI_name"] = df["ROI_name"].astype(object)
        group_cols = [c for c in ["Subject", "Condition", "ConditionGroup", "Contrast", "Chroma"]
                      if c in df.columns]
        for region, chans in regions.items():
            for chroma in ["hbo", "hbr"]:
                mask = df["ch_name"].isin([f"{c} {chroma}" for c in chans])
                if not mask.any():
                    continue
                df.loc[mask, "ROI_effect"] = (df.loc[mask].groupby(group_cols, dropna=False)[value_col]
                                              .transform("mean").to_numpy())
                df.loc[mask, "ROI_name"] = region
        return df

    theta = roi_effect(theta, "theta_ridge" if betas else "theta")
    con_df = roi_effect(con_df, "effect")
    theta["ROI_TYPE"] = cfg["event_regions"]
    if not con_df.empty:
        con_df["ROI_TYPE"] = cfg["event_regions"]
    return dm, theta, con_df


def plot_design(dm, title=""):
    from nilearn.plotting import plot_design_matrix
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    plot_design_matrix(dm, axes=ax[0])
    corr = np.corrcoef(dm.to_numpy(), rowvar=False)
    im = ax[1].imshow(corr, vmin=-1, vmax=1, cmap="viridis")
    ax[1].set_xticks(range(len(dm.columns)), dm.columns, rotation=90, fontsize=7)
    ax[1].set_yticks(range(len(dm.columns)), dm.columns, fontsize=7)
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04, label="Correlation")
    fig.suptitle(f"Design matrix {title}")
    plt.tight_layout()
    plt.show()
    return fig


def plot_hbo_timecourse(raw, title=""):
    """One row per HbO channel with annotation onsets (sanity check of the concatenation)."""
    picks = [c for c in raw.ch_names if c.endswith("hbo")]
    data, t = raw.get_data(picks=picks), raw.times
    fig, axes = plt.subplots(len(picks), 1, figsize=(18, 2 * len(picks)), sharex=True)
    axes = np.atleast_1d(axes)
    for name, sig, ax in zip(picks, data, axes):
        ax.plot(t, sig, lw=0.7)
        for on, d in zip(raw.annotations.onset, raw.annotations.description):
            ax.axvline(on, ls="--", lw=0.8, alpha=0.3)
            ax.text(on, 0.98, d, rotation=90, transform=ax.get_xaxis_transform(),
                    va="top", ha="right", fontsize=7)
        ax.set_ylabel(name, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(f"{title} — HbO channels", fontsize=14)
    plt.tight_layout()
    plt.show()
    return fig


# ======================================================================
# 12. One subject, start to finish
# ======================================================================

def process_subject(subject, recordings, cfg, channels, h_freq, show_plots=True):
    """
    Run the whole subject-level pipeline for one subject.

    Returns a dict with:
      blocks       : {block: processed Raw}
      block_table  : DataFrame (one row per block: condition, label, duration, ...)
      qc           : DataFrame (SCI per channel and block)
      concat       : concatenated Raw (block / event) or None
      design_matrix, theta, contrasts : GLM outputs (or None)
    """
    recs = recordings[recordings["subject"] == subject].sort_values("block")
    print(f"\n{'=' * 60}\nSubject {subject}: {len(recs)} recording(s)\n{'=' * 60}")

    # Load all blocks first (auditory labels need the block order)
    loaded = []
    for _, rec in recs.iterrows():
        out = load_block(rec, cfg, channels)
        if out is not None:
            loaded.append(out)

    # Labels of auditory blocks, in recording order
    aud_idx, labels = 0, {}
    for od_raw, _, info in loaded:
        if info["condition"] == "Auditory":
            labels[info["block"]] = block_label(cfg, subject, aud_idx, od_raw.annotations)
            aud_idx += 1
    first_label = next(iter(labels.values()), None)

    blocks, rows, qcs = {}, [], []
    for od_raw, _, info in loaded:
        b, is_aud = info["block"], info["condition"] == "Auditory"
        label = labels.get(b, first_label)  # rest blocks use the first auditory block's cap position
        title = f"- Subject {subject} Block {b} ({info['condition']})"
        print(f"\nProcessing Subject {subject}, Block {b} [{info['condition']}"
              + (f", label {labels[b]}" if is_aud else "") + "]")

        montage, montage_src = get_montage(cfg, subject, label)
        if montage_src:
            print(f"  montage: {montage_src}")

        haemo, qc = preprocess_block(od_raw, cfg, channels, h_freq, montage, title)
        qc.insert(0, "block", b)
        qc.insert(0, "subject", subject)
        qcs.append(qc)
        if show_plots and cfg["plot_sci"]:
            plot_sci(qc, title)
        n_bad = int(qc["bad_sci"].sum())
        if n_bad:
            print(f"  {n_bad} channel(s) with SCI < {cfg['sci_threshold']}: "
                  f"{qc.loc[qc['bad_sci'], 'pair'].tolist()} (not excluded)")

        if cfg["check_specificity"] and montage is not None:
            from mne_nirs.io import fold_channel_specificity
            fold_channel_specificity(haemo, atlas="Loni", interpolate=True)

        block_raw = crop_block(haemo, cfg, is_aud)
        block_raw.resample(sfreq=cfg["final_sfreq"], npad="auto")
        block_raw, block_type = label_block(block_raw, cfg, labels.get(b))
        blocks[b] = block_raw

        dur = block_raw.n_times / block_raw.info["sfreq"]
        print(f"  -> {block_type}, {dur:.1f} s at {block_raw.info['sfreq']} Hz, "
              f"annotations: {sorted(set(block_raw.annotations.description))[:6]}")
        rows.append({**{k: v for k, v in info.items() if k != "sci_device_mean"},
                     "label": labels.get(b), "block_type": block_type,
                     "duration_processed_s": dur, "montage": montage_src})

    result = {"subject": subject, "blocks": blocks, "block_table": pd.DataFrame(rows),
              "qc": pd.concat(qcs, ignore_index=True) if qcs else pd.DataFrame(),
              "concat": None, "design_matrix": None, "theta": None, "contrasts": None}

    if not blocks or cfg["analysis"] == "rest":
        return result

    concat = concatenate_blocks(blocks, cfg)
    result["concat"] = concat
    print(f"\nSubject {subject}: concatenated {len(blocks)} block(s), "
          f"{concat.n_times / concat.info['sfreq']:.1f} s")
    if show_plots:
        plot_hbo_timecourse(concat, f"Subject {subject}")

    if cfg["run_glm"]:
        glm_fn = run_block_glm if cfg["analysis"] == "block" else run_event_glm
        out = glm_fn(concat, cfg, subject)
        if out is not None:
            dm, theta, con = out
            result.update(design_matrix=dm, theta=theta, contrasts=con)
            if show_plots:
                plot_design(dm, f"Subject {subject}")
    return result


# ======================================================================
# 13. Saving / loading
# ======================================================================

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


def save_config(cfg, h_freq=None):
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    meta = _jsonable({**cfg, "h_freq_used": h_freq, "saved": datetime.now().isoformat(timespec="seconds"),
                      "mne": mne.__version__, "mne_nirs": mne_nirs.__version__})
    (cfg["out_dir"] / "config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def subject_dir(cfg, subject):
    return cfg["out_dir"] / f"sub-{int(subject):02d}"


def save_subject_results(result, cfg):
    """
    Write a subject's outputs to <out_dir>/sub-XX/:
      sub-XX_block-YY_<type>_raw.fif   processed block (final sampling rate)
      sub-XX_concat_raw.fif            concatenated data used by the GLM
      sub-XX_blocks.csv / sub-XX_qc.csv
      sub-XX_glm_theta.csv / sub-XX_glm_contrasts.csv / sub-XX_design_matrix.csv
    """
    s = result["subject"]
    d = subject_dir(cfg, s)
    d.mkdir(parents=True, exist_ok=True)
    tag = f"sub-{s:02d}"
    written = []
    for b, raw in result["blocks"].items():
        btype = result["block_table"].set_index("block").loc[b, "block_type"]
        f = d / f"{tag}_block-{b:02d}_{btype}_raw.fif"
        raw.save(f, overwrite=True, verbose=False)
        written.append(f.name)
    if result["concat"] is not None:
        f = d / f"{tag}_concat_raw.fif"
        result["concat"].save(f, overwrite=True, verbose=False)
        written.append(f.name)
    for key, fname in [("block_table", "blocks"), ("qc", "qc"), ("theta", "glm_theta"),
                       ("contrasts", "glm_contrasts")]:
        df = result.get(key)
        if df is not None and not df.empty:
            out = df.copy()
            out["Dataset"] = cfg["dataset"]
            out["Analysis"] = cfg["analysis"]
            out.to_csv(d / f"{tag}_{fname}.csv", index=False)
            written.append(f"{tag}_{fname}.csv")
    if result["design_matrix"] is not None:
        result["design_matrix"].to_csv(d / f"{tag}_design_matrix.csv")
        written.append(f"{tag}_design_matrix.csv")
    print(f"Saved {len(written)} files to {d}")
    return written
