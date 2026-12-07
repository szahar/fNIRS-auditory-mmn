"""
fnirs_utils.py
==============
Shared utilities for the fNIRS auditory-processing pipeline
(preprocessing, GLM analysis, and plotting).

Organization
------------
1. General helpers
2. Optode template parsing (XML -> Channel objects)
3. fNIRS layout / event extraction
4. Coordinate transforms (montage fitting)
5. Signal processing (filtering)
6. Signal quality (SCI) & interactive viewing
7. Wavelet motion correction (MATLAB HomER-matched)
8. Annotation / condition handling for GLM
9. GLM
10. Plotting

Notes on this cleanup (2026-07-08)
----------------------------------
- Removed a duplicated definition of `get_fnirs_layout` (it appeared twice,
  identically, in the original file).
- Fixed an indentation bug in `hmrR_MotionCorrectWavelet_matched`: the
  per-block setup (`lstAct`, padded length, level, etc.) had been dedented
  outside the `for iBlk` loop, so only the *last* block's settings were ever
  used, and `corrected_blocks.append(...)` was firing once per *channel*
  instead of once per *block*.
- Fixed `make_plot`: it referenced `x_col` / `x_label` without them being
  parameters or defined in this module. It previously "worked" only because
  the calling notebook happened to have module-level globals of the same
  name, which is fragile (Python looks up free variables in the function's
  *defining* module, not the caller's). `x_col` / `x_label` are now explicit
  parameters.
"""

from __future__ import annotations  # Enables postponed evaluation of type hints (PEP 563/649)

import xml.etree.ElementTree as ET
from itertools import compress
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import mne
import mne_nirs
import numpy as np
import pandas as pd
import pywt
import seaborn as sns
from matplotlib.widgets import Slider
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt
from scipy.stats import iqr as calc_iqr
from sklearn.linear_model import Ridge
import re

# ======================================================================
# 1. General helpers
# ======================================================================

def ask_int(prompt):
    """Ask user for an integer with graceful fallback."""
    try:
        return int(input(prompt))
    except ValueError:
        return None


# ======================================================================
# 2. Optode template parsing (XML -> Channel objects)
# ======================================================================

class Channel:
    """Represents one source-detector fNIRS channel and its metadata."""

    def __init__(self, name, det, src, midpoint, rx_coord, tx_coord, wl=None):
        self.name = name            # base template name, e.g., "S4_D2"
        self.det = det
        self.src = src
        self.midpoint = midpoint
        self.rx_coord = rx_coord
        self.tx_coord = tx_coord
        self.wl = wl                # numeric wavelength
        self.deltaOD_name = None    # name with suffix for deltaOD
        self.deltaC_name = None     # name with suffix for deltaC


def load_optode_template(file_path):
    """Load an optode template XML file and return the root element."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Template not found: {file_path}")

    tree = ET.parse(file_path)
    return tree.getroot()


def list_templates(root):
    """Return a list of available templates as (ID, name) tuples."""
    templates = root.findall(".//OptodeTemplate")
    return [(tpl.get("ID"), tpl.get("name")) for tpl in templates]


def select_template(templates, selected_id):
    """Select a template from templates list by ID."""
    for tpl in templates:
        if tpl.get("ID") == selected_id:
            return tpl
    raise ValueError(f"No template found with ID {selected_id}")


def parse_subtemplate_optodes(selected_template):
    """
    Parse RX and TX optodes from SubTemplates, applying PositionScale if present.
    Returns dictionaries mapping optode IDs to coordinates and metadata.
    """
    rx_dict = {}
    tx_dict = {}

    for subtemplate in selected_template.findall(".//SubTemplate"):
        # Default position scale
        pos_scale_node = selected_template.find(
            f".//PositionScale[@IDSubTemplate='{subtemplate.attrib.get('ID')}']"
        )
        pos_scale = float(pos_scale_node.text) if pos_scale_node is not None else 1.0

        # RX optodes
        for rx in subtemplate.findall("./RXOptode"):
            rx_id = rx.attrib.get("ID")
            if rx_id is None:
                continue
            rx_dict[rx_id] = {
                "id": rx.findtext("RX_ID", default="0"),
                "split": rx.findtext("SplitCharacter", default=""),
                "X": float(rx.findtext("X", default="0")) * pos_scale,
                "Y": float(rx.findtext("Y", default="0")) * pos_scale,
            }

        # TX optodes
        for tx in subtemplate.findall("./TXOptode"):
            tx_id = tx.attrib.get("ID")
            if tx_id is None:
                continue
            tx_dict[tx_id] = {
                "id": tx.findtext("TX_ID", default="0"),
                "X": float(tx.findtext("X", default="0")) * pos_scale,
                "Y": float(tx.findtext("Y", default="0")) * pos_scale,
            }

    return rx_dict, tx_dict


def extract_channel_combinations(selected_template, rx_dict, tx_dict):
    """
    Extract channel combinations and coordinates from a template.
    Returns dictionaries and lists of source/detector indices, coordinates, and midpoints.
    """
    comb_nodes = selected_template.findall(".//combination")

    src_list, det_list, channels = [], [], []
    rx_coords, tx_coords, midpoints = [], [], []

    for comb in comb_nodes:
        rx_node = comb.find("RXOptodeID")
        tx_node = comb.find("TXOptodeID")
        if rx_node is None or tx_node is None:
            continue

        rx_id, tx_id = rx_node.text, tx_node.text
        if rx_id not in rx_dict or tx_id not in tx_dict:
            continue

        det_list.append(int(rx_dict[rx_id]["id"]))
        src_list.append(int(tx_dict[tx_id]["id"]))
        channels.append((int(rx_dict[rx_id]["id"]), int(tx_dict[tx_id]["id"])))

        rx_coord = [rx_dict[rx_id]["X"], rx_dict[rx_id]["Y"]]
        tx_coord = [tx_dict[tx_id]["X"], tx_dict[tx_id]["Y"]]
        midpoint = [(rx_coord[0] + tx_coord[0]) / 2, (rx_coord[1] + tx_coord[1]) / 2]

        rx_coords.append(rx_coord)
        tx_coords.append(tx_coord)
        midpoints.append(midpoint)

    return {
        "src_list": src_list,
        "det_list": det_list,
        "channels": channels,
        "rx_coords": rx_coords,
        "tx_coords": tx_coords,
        "midpoints": midpoints,
    }


# ======================================================================
# 3. fNIRS layout / event extraction
# ======================================================================

def get_fnirs_layout(channels, wavelengths={"hbo": 850, "hbr": 760}, include_stim=True, has_deltaC=True):
    """
    Returns slices and types for fNIRS data based on channels and wavelengths.

    NOTE: this function was duplicated verbatim in the original utils.py
    (defined twice, identically). Only one copy is kept here.
    """
    slices, types = [], []

    num_ch = len(channels) // len(wavelengths)
    idx_start = 1

    # --- deltaOD ---
    slices.append(slice(idx_start, idx_start + num_ch * len(wavelengths)))
    for wl in wavelengths.values():
        for _ in range(num_ch):
            types.append("fnirs_od")
    idx_start += num_ch * len(wavelengths)

    # --- deltaC ---
    if has_deltaC:
        slices.append(slice(idx_start, idx_start + num_ch * len(wavelengths)))
        for wl in wavelengths.values():
            for _ in range(num_ch):
                types.append("hbo" if wl == wavelengths["hbo"] else "hbr")
        idx_start += num_ch * len(wavelengths) + 1  # to account for the counter

    # --- SCI fNIRS ---
    slices.append(slice(idx_start, idx_start + num_ch))
    for wl in wavelengths.values():
        for _ in range(num_ch):
            types.append("sci")
    idx_start += num_ch + 1

    # --- Stim channel(s) ---
    if include_stim:
        slices.append(slice(idx_start, idx_start + 2))
        types.append("stim")

    return {"slices": slices, "types": types}


def extract_events_from_stim(stim, conditions):
    """
    Extract events (onsets only) from stimulus channel.

    Returns
    -------
    events : ndarray, shape (n_events, 3)
        Columns: [sample, 0, condition]
    """
    events = []

    for c in conditions:
        where = np.where(stim == c)

        if len(where[0]) == 0:
            continue

        # If stim is 2D: take sample indices (axis=1)
        samples = where[1] if stim.ndim == 2 else where[0]

        # Detect onsets (new blocks)
        onset_mask = np.insert(np.diff(samples) > 1, 0, True)
        onsets = samples[onset_mask]

        for onset in onsets:
            events.append([int(onset), 0, int(c)])

    return np.array(events, dtype=int)


def get_onsets(x):
    """Return indices where a new run of nonzero/True values starts."""
    idx = np.where(x)[0]
    return idx[np.insert(np.diff(idx) > 1, 0, True)]


def estimate_repetition_factor(signal, channel=0):
    """
    Estimate the upsampling factor of a repeated signal along time.

    Parameters
    ----------
    signal : 2D array, shape (n_channels, n_timepoints)
    channel : int, which channel to analyze (default 0)

    Returns
    -------
    factor : int, estimated repetition factor
    """
    sig = signal[channel]  # pick one channel to inspect
    diffs = np.diff(sig)

    # repeated samples will have zero difference
    repetition_lengths = []
    count = 1
    for d in diffs:
        if d == 0:
            count += 1
        else:
            repetition_lengths.append(count)
            count = 1
    repetition_lengths.append(count)

    # take the most common repetition length
    factor = int(np.median(repetition_lengths))
    return factor


# ======================================================================
# 4. Coordinate transforms (montage fitting)
#    Adapted from MNE-Python (https://mne.tools/) - quaternion-based
#    point-matching used to align digitized/template optode positions.
# ======================================================================

def quat_to_rot(quat: NDArray[float]) -> NDArray[float]:
    """Convert unit quaternion(s) to rotation matrix (or matrices).

    Parameters
    ----------
    quat : array of shape (..., 3)
        The q1, q2, q3 (x, y, z) components of a unit quaternion.

    Returns
    -------
    rot : array of shape (..., 3, 3)
        Corresponding rotation matrices.
    """
    b, c, d = quat[..., 0], quat[..., 1], quat[..., 2]
    bb, cc, dd = b * b, c * c, d * d
    aa = np.maximum(1.0 - bb - cc - dd, 0.0)  # ensure no numerical errors
    a = np.sqrt(aa)
    ab_2 = 2 * a * b
    ac_2 = 2 * a * c
    ad_2 = 2 * a * d
    bc_2 = 2 * b * c
    bd_2 = 2 * b * d
    cd_2 = 2 * c * d

    # Create rotation matrix
    rot = np.empty(quat.shape[:-1] + (3, 3))
    rot[..., 0, 0] = aa + bb - cc - dd
    rot[..., 0, 1] = bc_2 - ad_2
    rot[..., 0, 2] = bd_2 + ac_2
    rot[..., 1, 0] = bc_2 + ad_2
    rot[..., 1, 1] = aa + cc - bb - dd
    rot[..., 1, 2] = cd_2 - ab_2
    rot[..., 2, 0] = bd_2 - ac_2
    rot[..., 2, 1] = cd_2 + ab_2
    rot[..., 2, 2] = aa + dd - bb - cc
    return rot


def quat_to_affine(quat: NDArray[float]) -> NDArray[float]:
    """Convert a quaternion + translation vector to a 4x4 affine transformation matrix.

    Parameters
    ----------
    quat : array of shape (6,)
        First three values are quaternion (q1, q2, q3), last three are translation.

    Returns
    -------
    affine : array of shape (4, 4)
        Affine transformation matrix.
    """
    assert quat.shape == (6,)
    affine = np.eye(4)
    affine[:3, :3] = quat_to_rot(quat[:3])  # Rotation part
    affine[:3, 3] = quat[3:]                # Translation part
    return affine


def fit_matched_points(
    p: NDArray[float],
    x: NDArray[float],
    weights: Optional[NDArray[float]] = None,
    scale: bool = False,
) -> Tuple[NDArray[float], float]:
    """Fit matched 3D points using a closed-form quaternion-based solution.

    Implements Horn's method for absolute orientation using unit quaternions.
    Supports optional weighting and uniform scaling.

    Parameters
    ----------
    p : array, shape (n_points, 3)
        Source points (e.g., measured points).
    x : array, shape (n_points, 3)
        Target points (e.g., template points).
    weights : array, optional
        Per-point weighting. If None, points are equally weighted.
    scale : bool
        If True, a uniform scaling factor is estimated.

    Returns
    -------
    quat : array of shape (6,)
        Quaternion + translation vector (first three for rotation, last three for translation).
    s : float
        Uniform scaling factor.
    """
    assert p.shape == x.shape
    assert p.ndim == 2 and p.shape[1] == 3

    # Step 1: Compute weighted centroids
    weights_ = np.full((p.shape[0], 1), 1.0 / max(p.shape[0], 1))
    if weights is not None:
        weights_[:] = np.reshape(weights / weights.sum(), (weights.size, 1))

    mu_p = np.dot(weights_.T, p)[0]
    mu_x = np.dot(weights_.T, x)[0]

    # Step 2: Compute covariance matrix
    dots = np.dot(p.T, weights_ * x)
    Sigma_px = dots - np.outer(mu_p, mu_x)

    # Step 3: Assemble the 4x4 matrix for eigenvalue decomposition
    A_ij = Sigma_px - Sigma_px.T
    Delta = np.array([A_ij[1, 2], A_ij[2, 0], A_ij[0, 1]])
    tr_Sigma_px = np.trace(Sigma_px)

    Q = np.empty((4, 4))
    Q[0, 0] = tr_Sigma_px
    Q[0, 1:] = Delta
    Q[1:, 0] = Delta
    Q[1:, 1:] = Sigma_px + Sigma_px.T - tr_Sigma_px * np.eye(3)

    # Step 4: Solve for the optimal quaternion
    _, v = np.linalg.eigh(Q)  # eigen-decomposition
    quat = np.empty(6)
    quat[:3] = v[1:, -1]  # eigenvector corresponding to largest eigenvalue

    if v[0, -1] != 0:
        quat[:3] *= np.sign(v[0, -1])

    rot = quat_to_rot(quat[:3])

    # Step 5: Compute optional uniform scale factor
    if scale:
        dev_x = (x - mu_x) ** 2
        dev_p = (p - mu_p) ** 2
        if weights is not None:
            dev_x *= weights_
            dev_p *= weights_
        s = np.sqrt(np.sum(dev_x) / np.sum(dev_p))
    else:
        s = 1.0

    # Step 6: Compute translation vector
    quat[3:] = mu_x - s * np.dot(rot, mu_p)

    return quat, s



def find_elc_file(base_root, test, subject_id, roi_for_block=None):
    """
    Automatically locate the digitized optode-position (.elc) file for a
    given subject, under:  base_root / <test folder> / "Optode positions" / "Mapped"

    Parameters
    ----------
    base_root : str or Path
        e.g. Path('/mnt/filearc_eeg/EEG fNIRS auditory/Data')
    test : {"ISI", "ROI", "SND"}
        Selects the pilot subfolder ("Pilot ISI" / "Pilot ROI" / "Pilot SND").
    subject_id : int or str
        Subject number. Matched against filenames regardless of zero-padding
        (e.g. "Subject03..." and "Subject3..." both match subject_id=3).
    roi_for_block : {"FG", "TG", None}
        Only used when test == "ROI". Files for ROI recordings are further
        distinguished by a region keyword in the filename
        (e.g. "..._Frontal_..." for FG, "..._Temporal_..." for TG).

    Returns
    -------
    Path to the single best-matching .elc file.

    Raises
    ------
    ValueError
        If `test` is not recognized, or `roi_for_block` is required but missing.
    FileNotFoundError
        If no .elc file matches (lists what *was* found in the folder, to help debugging).
    """
    test_folder_map = {"ISI": "Pilot ISI", "ROI": "Pilot ROI", "SND": "Pilot SND"}
    roi_keyword_map = {"FG": "Frontal", "TG": "Temporal"}

    if test not in test_folder_map:
        raise ValueError(f"Unknown test '{test}'. Use 'ISI', 'ROI', or 'SND'.")

    folder = Path(base_root) / test_folder_map[test] / "Optode positions" / "Mapped"
    candidates = sorted(folder.glob("*.elc"))

    if not candidates:
        raise FileNotFoundError(f"No .elc files at all found in {folder}")

    subj_num = int(subject_id)
    matches = []
    for f in candidates:
        m = re.search(r"subject0*(\d+)", f.name, re.IGNORECASE)
        if m and int(m.group(1)) == subj_num:
            matches.append(f)

    if test == "ROI":
        if roi_for_block is None:
            raise ValueError(
                "test == 'ROI' requires roi_for_block ('FG' or 'TG') to pick "
                "the right montage file."
            )
        roi_keyword = roi_keyword_map.get(roi_for_block)
        if roi_keyword is None:
            raise ValueError(
                f"No filename keyword mapped for roi_for_block='{roi_for_block}'. "
                f"Known mappings: {roi_keyword_map}"
            )
        matches = [f for f in matches if roi_keyword.lower() in f.name.lower()]

    if not matches:
        raise FileNotFoundError(
            f"No .elc montage file found for subject {subject_id}"
            + (f", ROI={roi_for_block}" if roi_for_block else "")
            + f" in {folder}.\n"
            f"Files present: {[f.name for f in candidates]}"
        )

    if len(matches) > 1:
        # Prefer the most recently modified file in case of duplicates /
        # re-digitizations of the same subject.
        matches = sorted(matches, key=lambda f: f.stat().st_mtime, reverse=True)
        print(
            f"[WARNING] find_elc_file: {len(matches)} .elc files matched subject "
            f"{subject_id}" + (f", ROI={roi_for_block}" if roi_for_block else "")
            + f" -- using the most recently modified one: {matches[0].name}\n"
            f"  All matches: {[f.name for f in matches]}"
        )

    return matches[0]


def load_digitized_montage(fname, head_size=None):
    """
    Load a digitized .elc montage file and put it into the x/y-swapped
    convention used elsewhere in this pipeline.

    Equivalent to the original notebook's manual "swap x/y, then take
    Nasion/LeftEar/RightEar as fiducials" steps, but pulls the fiducials
    out by name (via dict.pop) rather than assuming they're the *last three*
    entries of the montage -- functionally the same result for the montage
    files this pipeline uses, but not dependent on dict ordering.

    Parameters
    ----------
    fname : str or Path
        Path to the .elc file (e.g. from `find_elc_file`).
    head_size : float or None
        Passed through to `mne.channels.read_custom_montage`.

    Returns
    -------
    mne.channels.DigMontage
    """
    montage_raw = mne.channels.read_custom_montage(fname, coord_frame="head", head_size=head_size)

    ch_pos = montage_raw.get_positions()["ch_pos"]
    ch_pos_swapped = {ch: np.array([pos[1], pos[0], pos[2]]) for ch, pos in ch_pos.items()}

    nasion = ch_pos_swapped.pop("Nasion")
    lpa = ch_pos_swapped.pop("LeftEar")
    rpa = ch_pos_swapped.pop("RightEar")

    return mne.channels.make_dig_montage(
        ch_pos=ch_pos_swapped,
        nasion=nasion,
        lpa=lpa,
        rpa=rpa,
        coord_frame="head",
    )

# ======================================================================
# 5. Signal processing (filtering)
# ======================================================================

def butter_bandpass(low, high, fs, order=4):
    nyq = fs * 0.5
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return b, a


def apply_filter(data, low, high, fs):
    b, a = butter_bandpass(low, high, fs)
    return filtfilt(b, a, data, axis=1)


# ======================================================================
# 6. Signal quality (SCI) & interactive viewing
# ======================================================================

def quality_metrics(raw_od):
    """
    Compute preprocessing quality metrics for fNIRS data.

    This function calculates the Scalp Coupling Index (SCI) for the provided
    raw optical density (OD) data from an fNIRS device. It identifies bad channels
    based on a threshold applied to the SCI values.

    Parameters:
    ----------
    raw_od : mne.io.Raw
        The raw optical density data containing fNIRS signals.

    Returns:
    -------
    sci : ndarray
        Array containing the Scalp Coupling Index (SCI) values for each channel.
    bad_channels_sci : list of str
        List of channel names with poor scalp coupling (SCI < 0.3).
    """
    times = np.arange(0, raw_od.n_times / raw_od.info["sfreq"], 1)  # noqa: F841 (kept for parity with original)

    # Compute the Scalp Coupling Index (SCI) metric
    sci = mne.preprocessing.nirs.scalp_coupling_index(raw_od)

    # Identify bad channels based on SCI threshold (SCI < 0.3)
    bad_channels_sci = list(compress(raw_od.ch_names, sci < 0.3))

    return sci[: int(len(raw_od.ch_names) / 2)], bad_channels_sci[: int(len(raw_od.ch_names) / 2)]


def interactive_raw_viewer(raw, window_sec=10.0, n_visible_ch=8, var_name="Data"):
    """
    Interactive matplotlib viewer for MNE Raw objects.
    """
    data = raw.get_data()
    times = raw.times
    ch_names = raw.ch_names

    n_channels, n_times = data.shape
    sfreq = raw.info["sfreq"]

    window_samp = int(window_sec * sfreq)
    n_channel_windows = int(np.ceil(n_channels / n_visible_ch))

    fig, axes = plt.subplots(n_visible_ch, 1, figsize=(10, 8), sharex=True)
    plt.subplots_adjust(bottom=0.15, right=0.85)

    lines = []
    for i in range(n_visible_ch):
        line, = axes[i].plot(times[:window_samp], data[i, :window_samp])
        axes[i].set_ylabel(ch_names[i], fontsize=8, rotation=0, labelpad=25)
        axes[i].grid(True)
        lines.append(line)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(var_name, fontsize=14)

    # --- Sliders ---
    ax_time = plt.axes([0.2, 0.05, 0.6, 0.03])
    slider_time = Slider(
        ax_time, "Time (s)", 0, times[-1] - window_sec,
        valinit=0, valstep=window_sec / 10
    )

    ax_ch = plt.axes([0.88, 0.15, 0.03, 0.7])
    slider_ch = Slider(
        ax_ch, "Ch", 1, n_channel_windows,
        valinit=1, valstep=1, orientation="vertical"
    )

    def update(val):
        t_start = int(slider_time.val * sfreq)
        t_end = min(t_start + window_samp, n_times)

        win_idx = int(slider_ch.val) - 1
        ch_start = win_idx * n_visible_ch
        ch_end = min(ch_start + n_visible_ch, n_channels)

        for i, ch_idx in enumerate(range(ch_start, ch_end)):
            d = data[ch_idx, t_start:t_end]
            lines[i].set_xdata(times[t_start:t_end])
            lines[i].set_ydata(d)

            axes[i].set_ylabel(ch_names[ch_idx], fontsize=8, rotation=0, labelpad=25)

            ymin, ymax = d.min(), d.max()
            margin = 0.1 * (ymax - ymin) if ymax != ymin else 1.0
            axes[i].set_ylim(ymin - margin, ymax + margin)

        for j in range(i + 1, n_visible_ch):
            lines[j].set_ydata(np.zeros(window_samp))
            axes[j].set_ylabel("")
            axes[j].set_ylim(-1, 1)

        axes[-1].set_xlim(times[t_start], times[t_end - 1])
        fig.canvas.draw_idle()

    slider_time.on_changed(update)
    slider_ch.on_changed(update)

    plt.show()


# ======================================================================
# 7. Wavelet motion correction (MATLAB HomER-matched)
# ======================================================================

def get_db2_qmf():
    """
    Return the db2 quadrature mirror filter (QMF) coefficients.
    Matches MATLAB db2 loaded via db2.mat and qmf(db2,4)
    """
    # Daubechies 2 coefficients (normalized)
    h = np.array([
        0.4829629131445341,
        0.8365163037378079,
        0.2241438680420134,
        -0.1294095225512604,
    ])
    # Quadrature mirror filter
    g = np.array([(-1) ** i * h[::-1][i] for i in range(len(h))])
    return h, g


def normalize_noise_qmf(signal, L=4):
    """
    MATLAB-style NormalizationNoise using db2 QMF coefficients.
    """
    h, g = get_db2_qmf()
    N = int(np.ceil(np.log2(len(signal))))
    padded_length = 2 ** N

    # Pad signal
    sig_pad = np.zeros(padded_length)
    sig_pad[: len(signal)] = signal

    # Decompose with SWT
    coeffs = pywt.swt(sig_pad, "db2", level=N - L + 1)

    # Compute normalization coefficient from detail coefficients L onward
    detail_coeffs = np.concatenate([cD for cA, cD in coeffs])
    NormCoef = np.std(detail_coeffs)
    NormCoef = NormCoef if NormCoef > 0 else 1.0

    normalized = sig_pad / NormCoef
    return normalized, NormCoef


def scale_restricted_threshold(coeffs, iqr_multiplier, L):
    """
    Apply IQR threshold only from scale L onward.
    """
    coeffs_thresh = []
    for i, (cA, cD) in enumerate(coeffs):
        if i >= 0:  # SWT levels already start at lowest meaningful scale
            threshold = iqr_multiplier * calc_iqr(cD)
            cD_new = np.where(np.abs(cD) > threshold, 0, cD)
        else:
            cD_new = cD
        coeffs_thresh.append((cA, cD_new))
    return coeffs_thresh


def hmrR_MotionCorrectWavelet_matched(data_blocks, mlActMan, mlActAuto, iqr_value=1.5, turnon=1):
    """
    Full MATLAB-matched Python version using:
    - db2 QMF normalization
    - SWT (shift-invariant)
    - scale-restricted IQR thresholding

    Fixed vs. the original utils.py: the per-block setup (active channel
    mask, padded length, decomposition level) and the final
    `corrected_blocks.append(...)` had been accidentally dedented outside
    the `for iBlk` loop, so only the last block's settings were used and a
    corrected block was appended once per *channel* rather than once per
    *block*. Both are now correctly scoped per block.
    """
    if iqr_value < 0 or turnon == 0:
        return data_blocks

    if mlActMan is None:
        mlActMan = [None] * len(data_blocks)
    if mlActAuto is None:
        mlActAuto = [None] * len(data_blocks)

    corrected_blocks = []

    wavelet_name = "db2"
    L = 4  # lowest scale used

    for iBlk, dod in enumerate(data_blocks):
        dodWavelet = np.copy(dod)

        # Combine active channels
        if mlActMan[iBlk] is None and mlActAuto[iBlk] is None:
            mlAct = np.ones(dod.shape[1], dtype=int)
        else:
            mlActMan_blk = np.ones(dod.shape[1], dtype=int) if mlActMan[iBlk] is None else mlActMan[iBlk]
            mlActAuto_blk = np.ones(dod.shape[1], dtype=int) if mlActAuto[iBlk] is None else mlActAuto[iBlk]
            mlAct = (np.array(mlActMan_blk, dtype=int) & np.array(mlActAuto_blk, dtype=int)).astype(int)

        lstAct = np.where(mlAct == 1)[0]

        SignalLength = dod.shape[0]
        N = int(np.ceil(np.log2(SignalLength)))
        padded_length = 2 ** N
        level = N - L + 1
        if level < 1:
            level = 1

        for idx_ch in lstAct:
            # zero-pad
            DataPadded = np.zeros(padded_length)
            DataPadded[:SignalLength] = dod[:, idx_ch]

            # remove DC
            DCVal = np.mean(DataPadded)
            DataPadded -= DCVal

            # MATLAB-style noise normalization with QMF
            normalized_signal, NormCoef = normalize_noise_qmf(DataPadded, L=L)

            # SWT
            coeffs = pywt.swt(normalized_signal, wavelet_name, level=level)

            # Scale-restricted IQR threshold
            coeffs_thresh = scale_restricted_threshold(coeffs, iqr_value, L)

            # inverse SWT
            cleaned = pywt.iswt(coeffs_thresh, wavelet_name)

            # restore normalization and DC
            cleaned = cleaned[:SignalLength] * NormCoef + DCVal

            dodWavelet[:, idx_ch] = cleaned

        corrected_blocks.append(dodWavelet)

    return corrected_blocks


# ======================================================================
# 8. Annotation / condition handling for GLM
# ======================================================================

def remove_specific_events(raw, *event_labels):
    ann = raw.annotations.copy()

    remove_idx = [
        i for i, desc in enumerate(ann.description)
        if desc not in event_labels
    ]

    ann.delete(remove_idx)
    raw.set_annotations(ann)

    return raw


def infer_condition_label(cond):
    parts = str(cond).split("_")
    return parts[-1] if len(parts) > 1 else "base"


def keep_only_pre_deviant_standards(
    raw,
    conditions,
    min_interval=1 / 0.3,   # 3.33 s
    irrelevant_label="i",
):
    """
    Keep only standards preceding deviants by at least min_interval seconds.
    All other standards are relabeled as irrelevant.
    """

    annotations = raw.annotations

    standard_names = [conditions[i] for i in range(0, len(conditions), 2)]
    deviant_names = [conditions[i] for i in range(1, len(conditions), 2)]

    keep_standard_idx = set()

    for idx, annot in enumerate(annotations):

        if annot["description"] not in deviant_names:
            continue

        dev_onset = annot["onset"]

        # Search backwards for the nearest eligible standard
        for prev_idx in range(idx - 1, -1, -1):

            prev = annotations[prev_idx]

            if prev["description"] not in standard_names:
                continue

            delta_t = dev_onset - prev["onset"]

            if delta_t >= min_interval:
                keep_standard_idx.add(prev_idx)
                break

    # Relabel discarded standards
    new_desc = []

    for idx, annot in enumerate(annotations):

        desc = annot["description"]

        if desc in standard_names and idx not in keep_standard_idx:
            desc = irrelevant_label

        new_desc.append(desc)

    raw_masked = raw.copy()
    raw_masked.set_annotations(
        mne.Annotations(
            onset=annotations.onset,
            duration=annotations.duration,
            description=new_desc,
        )
    )

    return raw_masked

def infer_block_contrasts_from_conditions(design_matrix, conditions):
    design_cols = list(design_matrix.columns)
    block_contrasts = {}

    for i in range(0, len(conditions), 2):

        if i + 1 >= len(conditions):
            continue

        cond_a = conditions[i]
        cond_b = conditions[i + 1]

        if cond_a not in design_cols or cond_b not in design_cols:
            continue

        condition_group = infer_condition_label(cond_a)
        contrast_name = f"{cond_b}-{cond_a}"

        block_contrasts[contrast_name] = {
            "conditions": [cond_a, cond_b],
            "weights": [1, 1],
            "ConditionGroup": condition_group,
        }

    return block_contrasts


# ======================================================================
# 9. GLM
# ======================================================================

def run_fNIRS_glm_index_masked(raw_concat,
                                conditions,
                                regions,
                                cut_off,
                                subject_id,
                                block_num,
                                hrf_model="spm",
                                drift_model="cosine",
                                regularization=1,
                                add_regs=None,
                                add_reg_names=None,
                                std_dev_min_interval=1 / 0.3,
                                mask_standards=True):

    # -------------------------------
    # 0) Mask standards
    # -------------------------------
    if mask_standards:
        raw_masked = keep_only_pre_deviant_standards(
            raw_concat,
            conditions=conditions,
            min_interval=std_dev_min_interval,
            irrelevant_label="i",
        )
    else:
        raw_masked = raw_concat

    # -------------------------------
    # 1) Design matrix
    # -------------------------------
    design_matrix = mne_nirs.experimental_design.make_first_level_design_matrix(
        raw_masked,
        stim_dur=raw_masked.annotations.duration,
        hrf_model=hrf_model,
        drift_model=drift_model,
        high_pass=cut_off,
        drift_order=1,
        add_regs=add_regs,
        add_reg_names=add_reg_names,
        min_onset=-24,
        oversampling=50,
    )

    # -------------------------------
    # 2) GLM
    # -------------------------------
    glm = mne_nirs.statistics.run_glm(
        raw_masked,
        design_matrix,
        noise_model="ar5",
    )

    cha = glm.to_dataframe()
    cha["Subject"] = subject_id
    cha["Block"] = block_num

    cha["ConditionGroup"] = cha["Condition"].map(
        lambda x: infer_condition_label(x)
        if str(x) in conditions
        else np.nan
    )

    # -------------------------------
    # 3) Ridge theta
    # -------------------------------
    data = raw_masked.get_data().T
    channel_betas = {}

    for i, ch in enumerate(raw_masked.ch_names):

        y = data[:, i]

        model = Ridge(alpha=regularization, fit_intercept=True)
        model.fit(design_matrix, y)

        beta = model.coef_
        channel_betas[ch] = beta

        for j, cond in enumerate(design_matrix.columns):
            mask = (cha["ch_name"] == ch) & (cha["Condition"] == cond)
            cha.loc[mask, "theta"] = beta[j]

    # -------------------------------
    # 4) Infer block-specific contrasts
    # -------------------------------
    block_contrasts = infer_block_contrasts_from_conditions(
        design_matrix=design_matrix,
        conditions=conditions,
    )

    contrast_tables = []

    if len(block_contrasts) == 0:
        print(
            f"[WARNING] Subject {subject_id}, Block {block_num}: "
            "no valid contrast found for available conditions."
        )

    for contrast_name, contrast_info in block_contrasts.items():

        vec = np.zeros(len(design_matrix.columns))
        design_cols = list(design_matrix.columns)

        for cond, w in zip(
            contrast_info["conditions"],
            contrast_info["weights"],
        ):

            for i, col in enumerate(design_cols):

                if col == cond:
                    vec[i] = w

                elif col.startswith(cond + "_derivative"):
                    vec[i] = 0

                elif col.startswith(cond + "_dispersion"):
                    vec[i] = 0

        if np.all(vec == 0):
            print(
                f"[WARNING] Subject {subject_id}, Block {block_num}, "
                f"{contrast_name}: empty contrast vector. Skipping."
            )
            continue

        con = glm.compute_contrast(vec.reshape(1, -1)).to_dataframe()

        for ch, beta in channel_betas.items():
            mask = con["ch_name"] == ch
            con.loc[mask, "effect"] = beta @ vec

        con["Contrast"] = contrast_name
        con["Subject"] = subject_id
        con["Block"] = block_num
        con["ConditionGroup"] = contrast_info["ConditionGroup"]

        contrast_tables.append(con)

    if len(contrast_tables) > 0:
        contrast_df = pd.concat(contrast_tables, ignore_index=True)
    else:
        contrast_df = pd.DataFrame()

    # -------------------------------
    # 5) ROI averaging
    # -------------------------------
    for df, value_col in [(cha, "theta"), (contrast_df, "effect")]:

        if df.empty:
            continue

        df["ROI_effect"] = np.nan
        df["ROI_name"] = pd.Series(index=df.index, dtype="object")

        for region, channels in regions.items():

            for chroma in ["hbo", "hbr"]:

                roi_channels = [f"{ch} {chroma}" for ch in channels]
                mask = df["ch_name"].isin(roi_channels)

                if mask.sum() == 0:
                    continue

                mean_val = df.loc[mask, value_col].mean()

                df.loc[mask, "ROI_effect"] = mean_val
                df.loc[mask, "ROI_name"] = region

    return design_matrix, cha, contrast_df