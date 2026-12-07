"""
fnirs_montage_qc.py
===================
Check a digitized EEG cap (.elc) against the standard 10-05 template
(ported from the montage-check cells of the SND notebook).

1. Head frame from the fiducials (no manual axis swapping).
2. Standard template scaled/centred onto the digitized points (sphere fit).
3. Error per electrode using the labels in the file.
4. Best one-to-one relabelling (Hungarian algorithm) to find label/order mix-ups.

Use:
    qc = compare_digitized_vs_standard(elc_file)
    plot_montage_qc(qc)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.colors import Normalize
from scipy.optimize import linear_sum_assignment


def _sphere(E):
    A = np.c_[2 * E, np.ones(len(E))]
    s = np.linalg.lstsq(A, (E ** 2).sum(1), rcond=None)[0]
    c = s[:3]
    return c, np.sqrt(s[3] + c @ c)


def _similarity(A, B):
    """s, R, t minimising |s R A + t - B| (proper rotation, no mirroring)."""
    ma, mb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ma).T @ (B - mb))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = (U @ D @ Vt).T
    s = (S * np.diag(D)).sum() / ((A - ma) ** 2).sum()
    return lambda Z: s * (Z - ma) @ R.T + mb


def _to2d(Z):
    """Azimuthal-equidistant projection around the fitted sphere centre, nose up."""
    c, _ = _sphere(Z)
    v = Z - c
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    theta = np.arccos(np.clip(v[:, 2], -1, 1))
    phi = np.arctan2(v[:, 1], v[:, 0])
    return np.c_[theta * np.cos(phi), theta * np.sin(phi)]


def compare_digitized_vs_standard(fname, template="standard_1005", n_iter=30, verbose=True):
    """Return a dict with positions, errors (mm) and the best relabelling."""
    m = mne.channels.read_custom_montage(fname, head_size=None)
    pos = dict(m.get_positions()["ch_pos"])
    nas, lpa, rpa = pos.pop("Nasion"), pos.pop("LeftEar"), pos.pop("RightEar")
    dig = mne.channels.make_dig_montage(ch_pos=pos, nasion=nas, lpa=lpa, rpa=rpa,
                                        coord_frame="unknown")
    dig.apply_trans(mne.channels.compute_native_head_t(dig))  # -> MNE head frame (RAS)

    P = dig.get_positions()
    std = mne.channels.make_standard_montage(template).get_positions()["ch_pos"]
    names = [n for n in P["ch_pos"] if n in std]
    skipped = [n for n in P["ch_pos"] if n not in std]
    if verbose and skipped:
        print(f"Not in {template} (ignored): {skipped}")
    X = np.array([P["ch_pos"][n] for n in names])
    Y0 = np.array([std[n] for n in names])

    cx, rx = _sphere(X)
    cy, ry = _sphere(Y0)
    Y_lab = (Y0 - cy) * rx / ry + cx
    err_lab = np.linalg.norm(X - Y_lab, axis=1) * 1e3

    Y = Y_lab.copy()
    for _ in range(n_iter):
        C = np.linalg.norm(X[:, None] - Y[None], axis=2)
        r, c = linear_sum_assignment(C)
        Y = _similarity(Y[c], X[r])(Y)
    C = np.linalg.norm(X[:, None] - Y[None], axis=2)
    r, c = linear_sum_assignment(C)
    err_best = C[r, c] * 1e3

    if verbose:
        print(f"Using file labels : median error {np.median(err_lab):.1f} mm")
        print(f"Best relabelling  : median error {np.median(err_best):.1f} mm, "
              f"{(r != c).sum()} of {len(r)} labels change")
        for i, j in zip(r, c):
            if i != j:
                print(f"  {names[i]:6s} -> {names[j]:6s} ({err_best[i]:4.1f} mm)  <-- mismatch")
        d = np.linalg.norm(X[:, None] - X[None], axis=2) * 1e3
        np.fill_diagonal(d, np.inf)
        for i, j in zip(*np.where(np.triu(d < 5))):
            print(f"WARNING: {names[i]} and {names[j]} are {d[i, j]:.1f} mm apart (double click?)")
        worst = [(names[c[i]], e, names[i]) for i, e in enumerate(err_best) if e > 15]
        if worst:
            print("Electrodes > 15 mm:", ", ".join(f"{b} {e:.0f} mm (file: {f})" for b, e, f in worst))

    return {"dig": dig, "positions": P, "names": names, "X": X, "Y_label": Y_lab, "Y_fit": Y,
            "err_label_mm": err_lab, "row": r, "col": c, "err_best_mm": err_best}


def plot_montage_qc(qc, show_3d=False):
    """Error bar chart + head maps (digitized vs fitted standard)."""
    names, X, Y, r, c, err = (qc[k] for k in ("names", "X", "Y_fit", "row", "col", "err_best_mm"))
    P = qc["positions"]
    best = [names[j] for j in c]
    order = np.argsort(err)[::-1]

    # 1. bar chart, worst first
    fig1, ax = plt.subplots(figsize=(16, 5))
    ax.bar(range(len(order)), err[order],
           color=["C3" if e > 20 else ("C1" if e > 10 else "C0") for e in err[order]])
    ax.set_xticks(range(len(order)), [best[i] for i in order], rotation=90, fontsize=8)
    for h in (10, 20):
        ax.axhline(h, ls="--", c="0.5", lw=0.8)
    ax.set_ylabel("distance to fitted standard position (mm)")
    ax.set_title(f"Error per electrode (median {np.median(err):.1f} mm)")
    plt.tight_layout()
    plt.show()

    # 2. head maps on MNE's head outline sized to this head
    cen, rad = _sphere(X)
    sph = (*cen, rad)

    def info_from(xyz):
        info = mne.create_info(best, 1000.0, "eeg")
        info.set_montage(mne.channels.make_dig_montage(
            dict(zip(best, xyz)), nasion=P["nasion"], lpa=P["lpa"], rpa=P["rpa"], coord_frame="head"))
        return info

    def coords_2d(info):
        f, a = plt.subplots()
        mne.viz.plot_sensors(info, kind="topomap", sphere=sph, axes=a, show=False)
        xy = a.collections[0].get_offsets().data.copy()
        plt.close(f)
        return xy

    info_dig = info_from(X)
    xy_dig, xy_std = coords_2d(info_dig), coords_2d(info_from(Y[c]))
    fig2, axs = plt.subplots(1, 2, figsize=(16, 8))
    norm, cmap = Normalize(0, 30), plt.get_cmap("RdYlGn_r")
    for a in axs:
        mne.viz.plot_sensors(info_dig, kind="topomap", sphere=sph, axes=a, show=False, pointsize=0)
    a = axs[0]
    for k in range(len(X)):
        a.plot(*np.c_[xy_dig[k], xy_std[k]], c=cmap(norm(err[k])), lw=2, zorder=3)
    a.scatter(*xy_std.T, s=25, facecolor="none", edgecolor="0.4", zorder=4, label="standard (fitted)")
    a.scatter(*xy_dig.T, s=25, c="k", zorder=5, label="digitized")
    for k, n in enumerate(best):
        a.annotate(n, xy_dig[k], xytext=(3, 3), textcoords="offset points", fontsize=7)
    a.legend(loc="lower left", frameon=False, fontsize=8)
    a.set_title("Digitized vs fitted standard position")
    a = axs[1]
    sc = a.scatter(*xy_dig.T, c=err, cmap=cmap, norm=norm, s=170, edgecolor="k", lw=0.5, zorder=5)
    for k, n in enumerate(best):
        a.text(*xy_dig[k], f"{err[k]:.0f}", ha="center", va="center", fontsize=6.5, zorder=6)
        a.annotate(n, xy_dig[k], xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7)
    fig2.colorbar(sc, ax=a, shrink=0.7, extend="max", label="error (mm)")
    a.set_title(f"Error per electrode (median {np.median(err):.1f} mm)")
    for a in axs:
        a.set_aspect("equal")
    plt.tight_layout()
    plt.show()

    if show_3d:
        qc["dig"].plot(kind="3d", show_names=True)
    return fig1, fig2
