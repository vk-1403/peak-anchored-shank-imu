"""
make_figure2.py
===============
Figure 2 (master signal-anatomy / algorithm-in-action figure).

Four-panel composite, all built from the Pacini Panebianco (2020) dataset:

  (a) Multi-cycle overview - both shanks, ~10 s window of a representative
      trial with detected and force-plate-derived ground-truth events
      overlaid; faint vertical lines show the FP-derived GT events.
  (b) Annotated single-cycle "Rosetta-stone" view - the canonical shank
      gyroscope landmarks (HS dip, stance plateau, push-off bump, mid-swing
      peak) labelled, with the four-state machine phases shown as background
      shading.
  (c) Adaptive thresholds in action - several cycles showing how the rolling
      75th- and 15th-percentile thresholds track changing signal amplitude.
  (d) Cross-modality alignment - the same time window with shank gyroscope
      and the synchronised vertical force-plate signal, illustrating how the
      20 N threshold rising / falling edges define the ground-truth events.

Output: figures/Figure2_demonstration.png  (300 dpi, JoB-ready)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import scipy.io as sio
from pathlib import Path
from gait_event_detection import detect_events, Params

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REAL_DIR = DATA_DIR / "pacini_real"
RAW_DIR  = DATA_DIR / "Foot Platform and Inertial Wearable Sensor Data Gait"
FIG_DIR  = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
FS = 200.0
FS_FP = 707.8

C_HS = "#D55E00"
C_TO = "#0072B2"
C_RSH = "#1F3B5B"
C_LSH = "#A05A1F"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.linewidth": 0.8,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def find_dense_window(rsh, lsh, target_dur=12.0):
    gt = np.union1d(np.flatnonzero(rsh["gt_HS"].values),
                    np.flatnonzero(lsh["gt_HS"].values))
    if len(gt) == 0:
        return 0, int(target_dur * FS)
    half = int(target_dur * FS) // 2
    best_n, best_c = 0, gt[0]
    for c in gt:
        lo, hi = max(c - half, 0), min(c + half, len(rsh))
        n = ((gt >= lo) & (gt < hi)).sum()
        if n > best_n:
            best_n, best_c = n, c
    return max(best_c - half, 0), min(best_c + half, len(rsh))


def panel_overview(ax, T):
    rsh = pd.read_csv(REAL_DIR / f"pacini_T{T:02d}_rshank.csv")
    lsh = pd.read_csv(REAL_DIR / f"pacini_T{T:02d}_lshank.csv")
    out_r = detect_events(rsh["gyro_z_rad_s"].values, fs=FS, params=Params(fs=FS))
    out_l = detect_events(lsh["gyro_z_rad_s"].values, fs=FS, params=Params(fs=FS))
    t = rsh["time_s"].values
    gf_r, gf_l = out_r["gyro_filt"], out_l["gyro_filt"]
    gt_hs = np.union1d(np.flatnonzero(rsh["gt_HS"].values),
                       np.flatnonzero(lsh["gt_HS"].values))
    gt_to = np.union1d(np.flatnonzero(rsh["gt_TO"].values),
                       np.flatnonzero(lsh["gt_TO"].values))
    det_hs = np.sort(np.concatenate([out_r["hs_idx"], out_l["hs_idx"]]))
    det_to = np.sort(np.concatenate([out_r["to_idx"], out_l["to_idx"]]))
    lo, hi = find_dense_window(rsh, lsh, target_dur=12.0)

    ax.plot(t[lo:hi], gf_r[lo:hi], color=C_RSH, lw=1.0,
            label="right shank gyro$_z$")
    ax.plot(t[lo:hi], gf_l[lo:hi], color=C_LSH, lw=1.0, alpha=0.85,
            label="left shank gyro$_z$")
    in_win = lambda idx: idx[(idx >= lo) & (idx < hi)]
    for s in in_win(gt_hs):
        ax.axvline(t[s], color=C_HS, lw=0.6, alpha=0.45)
    for s in in_win(gt_to):
        ax.axvline(t[s], color=C_TO, lw=0.6, alpha=0.45)
    gf_combined = np.where(np.abs(gf_r) > np.abs(gf_l), gf_r, gf_l)
    ax.scatter(t[in_win(det_hs)], gf_combined[in_win(det_hs)],
               marker="v", s=44, color=C_HS, edgecolor="black",
               linewidth=0.4, zorder=5, label="detected HS")
    ax.scatter(t[in_win(det_to)], gf_combined[in_win(det_to)],
               marker="^", s=44, color=C_TO, edgecolor="black",
               linewidth=0.4, zorder=5, label="detected TO")
    ax.set_xlim(t[lo], t[hi - 1])
    ymax = max(np.percentile(gf_r[lo:hi], 99), np.percentile(gf_l[lo:hi], 99)) * 1.15
    ymin = min(np.percentile(gf_r[lo:hi], 1), np.percentile(gf_l[lo:hi], 1)) * 1.30
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Sagittal angular\nvelocity (rad/s)")
    ax.set_title("(a) Multi-cycle overview, both shanks",
                 loc="left", fontweight="bold")
    ax.grid(True, alpha=0.25, lw=0.4)
    ax.legend(loc="lower right", ncol=2, framealpha=0.92, fontsize=7.0,
              handlelength=1.4)
    return rsh, lsh, out_r, out_l


def panel_annotated_cycle(ax, rsh, out_r):
    """Annotated single cycle with phase shading, landmarks labelled."""
    g = rsh["gyro_z_rad_s"].values
    gf = out_r["gyro_filt"]
    t  = rsh["time_s"].values

    # find a clean cycle: pick a HS that has a TO ~600 ms before it
    hs_arr = out_r["hs_idx"]; to_arr = out_r["to_idx"]
    best_cycle = None
    for i, hs in enumerate(hs_arr[1:], start=1):
        prev_hs = hs_arr[i - 1]
        if (hs - prev_hs) < int(0.7 * FS) or (hs - prev_hs) > int(1.6 * FS):
            continue
        between_to = to_arr[(to_arr > prev_hs) & (to_arr < hs)]
        if len(between_to) != 1:
            continue
        best_cycle = (prev_hs, int(between_to[0]), hs)
        break
    if best_cycle is None:
        # fallback: pick first cycle
        if len(hs_arr) >= 2 and len(to_arr) >= 1:
            best_cycle = (int(hs_arr[0]), int(to_arr[0]), int(hs_arr[1]))
        else:
            return
    hs0, to0, hs1 = best_cycle

    # build a window with ~150 ms padding either side
    pad = int(0.18 * FS)
    lo = max(hs0 - pad, 0); hi = min(hs1 + pad, len(g) - 1)

    # find mid-swing peak (max gf between TO and HS)
    seg = gf[to0:hs1]
    ms_local = int(np.argmax(seg)) + to0

    # phase shading (STANCE: hs0->to0; PRE_SWING: to0->ms_local; SWING: ms_local->hs1-pad/3; PRE_STANCE: ...->hs1)
    # use simple 4-band: STANCE, PRE_SWING, SWING, PRE_STANCE
    pre_stance_start = hs1 - int(0.10 * FS)
    bands = [(hs0,             to0,                "#E6F5E6", "stance"),
             (to0,              ms_local,           "#FFE9D5", "pre-swing"),
             (ms_local,         pre_stance_start,   "#E8F1FA", "swing"),
             (pre_stance_start, hs1,                "#FFD9D9", "pre-stance")]
    ymin_band, ymax_band = -3.5, 7.5
    for s_, e_, color, name in bands:
        ax.add_patch(Rectangle((t[s_], ymin_band), t[e_]-t[s_], ymax_band-ymin_band,
                               color=color, alpha=0.6, zorder=0))
        # label centred at top of band
        mid_t = (t[s_] + t[e_]) / 2
        ax.text(mid_t, ymin_band + 0.4, name, ha="center", va="bottom",
                fontsize=8.0, color="0.20", style="italic", weight="bold", zorder=1)

    ax.plot(t[lo:hi], g[lo:hi], color="0.65", lw=0.7,
            label="raw gyro$_z$", zorder=2)
    ax.plot(t[lo:hi], gf[lo:hi], color="0.10", lw=1.4,
            label="filtered", zorder=3)

    # landmarks
    landmarks = [
        (hs0,        "heel-strike",  C_HS, (-30, -28)),
        (to0,        "toe-off",      C_TO, ( 10, -28)),
        (ms_local,   "mid-swing peak", "#444444", (0, 18)),
        (hs1,        "heel-strike",  C_HS, ( 30, -28)),
    ]
    for s_, name, color, dxy in landmarks:
        ax.plot([t[s_]], [gf[s_]], marker="o", ms=9,
                markeredgecolor=color, markerfacecolor="white",
                markeredgewidth=1.5, zorder=6)
        ax.annotate(name, xy=(t[s_], gf[s_]),
                    xytext=(t[s_] + dxy[0]*0.005, gf[s_] + dxy[1]*0.05),
                    fontsize=8, color=color, fontweight="bold", zorder=7,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6))

    ax.set_xlim(t[lo], t[hi]); ax.set_ylim(ymin_band, ymax_band)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sagittal angular\nvelocity (rad/s)")
    ax.set_title("(b) Annotated single cycle",
                 loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, lw=0.4)
    ax.legend(loc="lower right", framealpha=0.9, fontsize=7.5)


def panel_adaptive_thresholds(ax, rsh, out_r):
    """Multiple cycles showing how rolling-percentile thresholds track signal."""
    gf = out_r["gyro_filt"]
    t  = rsh["time_s"].values
    thr_h = out_r["thr_high"]; thr_l = out_r["thr_low"]

    # pick a window with several detected cycles
    hs = out_r["hs_idx"]
    if len(hs) < 5:
        lo = 0; hi = min(len(gf), int(8 * FS))
    else:
        # find a window with 4-6 consecutive HS events
        lo = int(hs[len(hs)//3]) - int(0.8 * FS)
        hi = int(hs[len(hs)//3 + 5]) + int(0.5 * FS) if len(hs) > len(hs)//3 + 5 else len(gf) - 1
    lo = max(lo, 0); hi = min(hi, len(gf) - 1)

    ax.plot(t[lo:hi], gf[lo:hi], color="0.10", lw=1.1, label="filtered gyro$_z$")
    ax.plot(t[lo:hi], thr_h[lo:hi], "--", color=C_TO, lw=1.0,
            label="thr$_{high}$  (0.55 × P75 over 1.5 s window)")
    ax.plot(t[lo:hi], thr_l[lo:hi], "--", color=C_HS, lw=1.0,
            label="thr$_{low}$  (0.55 × P15 over 1.5 s window)")
    ax.fill_between(t[lo:hi], thr_l[lo:hi], thr_h[lo:hi],
                    color="0.93", alpha=0.6, zorder=0)
    ax.axhline(0, color="0.5", lw=0.4, ls=":")

    in_win = lambda idx: idx[(idx >= lo) & (idx < hi)]
    ax.scatter(t[in_win(out_r["hs_idx"])], gf[in_win(out_r["hs_idx"])],
               marker="v", s=44, color=C_HS, edgecolor="black", linewidth=0.4,
               zorder=5, label="detected HS")
    ax.scatter(t[in_win(out_r["to_idx"])], gf[in_win(out_r["to_idx"])],
               marker="^", s=44, color=C_TO, edgecolor="black", linewidth=0.4,
               zorder=5, label="detected TO")
    ax.set_xlim(t[lo], t[hi])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sagittal angular\nvelocity (rad/s)")
    ax.set_title("(c) Adaptive thresholds tracking the signal",
                 loc="left", fontweight="bold")
    ax.grid(True, alpha=0.25, lw=0.4)
    ax.legend(loc="upper right", ncol=2, framealpha=0.9, fontsize=7.0,
              handlelength=1.6)


def panel_cross_modality(ax, T):
    """Plot shank gyro and force-plate F_V on same time axis."""
    # load IMU and FP from raw .mat
    imu = sio.loadmat(RAW_DIR / "IMU data" / f"Walking_{T}.mat",
                      squeeze_me=True, struct_as_record=False)["Walking"]
    fp = sio.loadmat(RAW_DIR / "Synchronized Force Platform Data" / f"Walking_Plate_{T}.mat",
                     squeeze_me=True, struct_as_record=False)
    rsh_gz = imu.rshank.gyr[:, 2] * np.pi / 180.0  # rad/s
    n_imu = len(rsh_gz)
    t_imu = np.arange(n_imu) / FS

    fv1 = fp["footplate_1"].F_V
    fv2 = fp["footplate_2"].F_V
    n_fp = len(fv1)
    t_fp  = np.arange(n_fp) / FS_FP

    # find time window where any FP shows a contact
    above = (fv1 > 50) | (fv2 > 50)
    hits = np.flatnonzero(above)
    if len(hits) == 0:
        t_start = 0; t_end = 8
    else:
        t_first = hits[0] / FS_FP
        t_start = max(0, t_first - 1.5)
        t_end   = min(t_fp[-1], t_first + 4.0)

    # filter gyro for plotting
    from scipy.signal import butter, filtfilt
    b, a = butter(4, 15.0 / (0.5 * FS), btype="low")
    gz_f = filtfilt(b, a, rsh_gz - np.median(rsh_gz))

    ax2 = ax.twinx()
    l1 = ax.plot(t_imu, gz_f, color=C_RSH, lw=1.0,
                 label="right shank gyro$_z$ (rad/s)")
    l2 = ax2.plot(t_fp, fv1, color="#7B3F00", lw=1.0, alpha=0.9,
                  label="FP1 vertical force F$_V$ (N)")
    l3 = ax2.plot(t_fp, fv2, color="#5C8F4C", lw=1.0, alpha=0.9,
                  label="FP2 vertical force F$_V$ (N)")
    ax2.axhline(20, color="0.5", lw=0.5, ls="--")
    ax2.text(t_end - 0.05, 25, "20 N threshold",
             ha="right", va="bottom", fontsize=7.5, color="0.40")

    ax.set_xlim(t_start, t_end)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sagittal angular\nvelocity (rad/s)", color=C_RSH)
    ax2.set_ylabel("Vertical force F$_V$ (N)", color="0.20")
    ax.tick_params(axis="y", labelcolor=C_RSH)
    ax2.tick_params(axis="y", labelcolor="0.20")
    ax.set_title("(d) Cross-modality alignment with force platform",
                 loc="left", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, lw=0.4)
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines],
              loc="upper right", framealpha=0.9, fontsize=7.5)


# Pick a representative trial
chosen = None
for rsh_csv in sorted(REAL_DIR.glob("pacini_T*_rshank.csv")):
    T = int(rsh_csv.stem.replace("pacini_T", "").split("_")[0])
    rsh = pd.read_csv(rsh_csv)
    n_gt = int(rsh["gt_HS"].sum())
    if n_gt >= 3:
        chosen = T
        break
print("Figure 2 representative trial:", chosen)

# ---- assemble ----
fig = plt.figure(figsize=(13.5, 9.5))
gs = GridSpec(2, 2, figure=fig, hspace=0.55, wspace=0.30,
              left=0.06, right=0.97, top=0.95, bottom=0.07)

ax_a = fig.add_subplot(gs[0, 0])
rsh, lsh, out_r, out_l = panel_overview(ax_a, chosen)

ax_b = fig.add_subplot(gs[0, 1])
panel_annotated_cycle(ax_b, rsh, out_r)

ax_c = fig.add_subplot(gs[1, 0])
panel_adaptive_thresholds(ax_c, rsh, out_r)

ax_d = fig.add_subplot(gs[1, 1])
panel_cross_modality(ax_d, chosen)

# no suptitle (figure caption carries that role)
fig.subplots_adjust(top=0.94, bottom=0.07, left=0.06, right=0.97,
                    hspace=0.45, wspace=0.30)

out = FIG_DIR / "Figure2_demonstration.png"
plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print("Wrote", out)
