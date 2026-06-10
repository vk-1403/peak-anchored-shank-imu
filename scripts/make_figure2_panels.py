"""
make_figure2_panels.py
======================
Save each of the four demonstration panels (Fig. 2) as an individual PNG
with no title and no (a)-(d) label inside the image. The labels are
placed in the LaTeX subfigure captions instead.

Outputs:
  figures/Figure2a_multicycle_overview.png
  figures/Figure2b_annotated_cycle.png
  figures/Figure2c_adaptive_thresholds.png
  figures/Figure2d_cross_modality.png
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
    "font.size": 10.5,
    "axes.linewidth": 0.8,
    "axes.labelsize": 11.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, name):
    out = FIG_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", out)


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


# Pick the representative trial (same logic as make_figure2.py)
chosen = None
for rsh_csv in sorted(REAL_DIR.glob("pacini_T*_rshank.csv")):
    T = int(rsh_csv.stem.replace("pacini_T", "").split("_")[0])
    rsh_quick = pd.read_csv(rsh_csv)
    if int(rsh_quick["gt_HS"].sum()) >= 3:
        chosen = T
        break
print("Figure 2 representative trial:", chosen)

rsh = pd.read_csv(REAL_DIR / f"pacini_T{chosen:02d}_rshank.csv")
lsh = pd.read_csv(REAL_DIR / f"pacini_T{chosen:02d}_lshank.csv")
out_r = detect_events(rsh["gyro_z_rad_s"].values, fs=FS, params=Params(fs=FS))
out_l = detect_events(lsh["gyro_z_rad_s"].values, fs=FS, params=Params(fs=FS))


# ============================================================================
# (a) Multi-cycle overview
# ============================================================================
fig, ax = plt.subplots(figsize=(6.5, 4.2))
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
           marker="v", s=50, color=C_HS, edgecolor="black",
           linewidth=0.4, zorder=5, label="detected HS")
ax.scatter(t[in_win(det_to)], gf_combined[in_win(det_to)],
           marker="^", s=50, color=C_TO, edgecolor="black",
           linewidth=0.4, zorder=5, label="detected TO")
ax.set_xlim(t[lo], t[hi - 1])
ymax = max(np.percentile(gf_r[lo:hi], 99), np.percentile(gf_l[lo:hi], 99)) * 1.15
ymin = min(np.percentile(gf_r[lo:hi], 1), np.percentile(gf_l[lo:hi], 1)) * 1.30
ax.set_ylim(ymin, ymax)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Sagittal angular velocity (rad/s)")
ax.grid(True, alpha=0.25, lw=0.4)
ax.legend(loc="upper left", ncol=2, framealpha=0.92, fontsize=8.0,
          handlelength=1.4)
save(fig, "Figure2a_multicycle_overview.png")


# ============================================================================
# (b) Annotated single cycle
# ============================================================================
fig, ax = plt.subplots(figsize=(6.5, 4.2))
g = rsh["gyro_z_rad_s"].values
gf = out_r["gyro_filt"]
t = rsh["time_s"].values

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
    if len(hs_arr) >= 2 and len(to_arr) >= 1:
        best_cycle = (int(hs_arr[0]), int(to_arr[0]), int(hs_arr[1]))

hs0, to0, hs1 = best_cycle
pad = int(0.18 * FS)
lo_b = max(hs0 - pad, 0); hi_b = min(hs1 + pad, len(g) - 1)
seg = gf[to0:hs1]
ms_local = int(np.argmax(seg)) + to0

pre_stance_start = hs1 - int(0.10 * FS)
bands = [(hs0,             to0,                "#E6F5E6", "stance"),
         (to0,              ms_local,           "#FFE9D5", "pre-swing"),
         (ms_local,         pre_stance_start,   "#E8F1FA", "swing"),
         (pre_stance_start, hs1,                "#FFD9D9", "pre-stance")]
ymin_band, ymax_band = -3.5, 7.5
for s_, e_, color, name in bands:
    ax.add_patch(Rectangle((t[s_], ymin_band), t[e_]-t[s_], ymax_band-ymin_band,
                           color=color, alpha=0.6, zorder=0))
    mid_t = (t[s_] + t[e_]) / 2
    ax.text(mid_t, ymin_band + 0.4, name, ha="center", va="bottom",
            fontsize=9.0, color="0.20", style="italic", weight="bold", zorder=1)

ax.plot(t[lo_b:hi_b], g[lo_b:hi_b], color="0.65", lw=0.7,
        label="raw gyro$_z$", zorder=2)
ax.plot(t[lo_b:hi_b], gf[lo_b:hi_b], color="0.10", lw=1.5,
        label="filtered", zorder=3)

landmarks = [
    (hs0,        "heel-strike",  C_HS, (-30, -28)),
    (to0,        "toe-off",      C_TO, ( 10, -28)),
    (ms_local,   "mid-swing peak", "#444444", (0, 18)),
    (hs1,        "heel-strike",  C_HS, ( 30, -28)),
]
for s_, name, color, dxy in landmarks:
    ax.plot([t[s_]], [gf[s_]], marker="o", ms=10,
            markeredgecolor=color, markerfacecolor="white",
            markeredgewidth=1.6, zorder=6)
    ax.annotate(name, xy=(t[s_], gf[s_]),
                xytext=(t[s_] + dxy[0]*0.005, gf[s_] + dxy[1]*0.05),
                fontsize=9, color=color, fontweight="bold", zorder=7,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6))

ax.set_xlim(t[lo_b], t[hi_b]); ax.set_ylim(ymin_band, ymax_band)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Sagittal angular velocity (rad/s)")
ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.legend(loc="upper right", framealpha=0.9, fontsize=8.5)
save(fig, "Figure2b_annotated_cycle.png")


# ============================================================================
# (c) Adaptive thresholds
# ============================================================================
fig, ax = plt.subplots(figsize=(6.5, 4.2))
gf = out_r["gyro_filt"]
t = rsh["time_s"].values
thr_h = out_r["thr_high"]; thr_l = out_r["thr_low"]

hs = out_r["hs_idx"]
if len(hs) < 5:
    lo_c = 0; hi_c = min(len(gf), int(8 * FS))
else:
    lo_c = int(hs[len(hs)//3]) - int(0.8 * FS)
    hi_c = int(hs[len(hs)//3 + 5]) + int(0.5 * FS) if len(hs) > len(hs)//3 + 5 else len(gf) - 1
lo_c = max(lo_c, 0); hi_c = min(hi_c, len(gf) - 1)

ax.plot(t[lo_c:hi_c], gf[lo_c:hi_c], color="0.10", lw=1.2, label="filtered gyro$_z$")
ax.plot(t[lo_c:hi_c], thr_h[lo_c:hi_c], "--", color=C_TO, lw=1.1,
        label="thr$_{high}$  (0.55 $\\times$ P75 over 1.5 s window)")
ax.plot(t[lo_c:hi_c], thr_l[lo_c:hi_c], "--", color=C_HS, lw=1.1,
        label="thr$_{low}$  (0.55 $\\times$ P15 over 1.5 s window)")
ax.fill_between(t[lo_c:hi_c], thr_l[lo_c:hi_c], thr_h[lo_c:hi_c],
                color="0.93", alpha=0.6, zorder=0)
ax.axhline(0, color="0.5", lw=0.4, ls=":")

in_win_c = lambda idx: idx[(idx >= lo_c) & (idx < hi_c)]
ax.scatter(t[in_win_c(out_r["hs_idx"])], gf[in_win_c(out_r["hs_idx"])],
           marker="v", s=50, color=C_HS, edgecolor="black", linewidth=0.4,
           zorder=5, label="detected HS")
ax.scatter(t[in_win_c(out_r["to_idx"])], gf[in_win_c(out_r["to_idx"])],
           marker="^", s=50, color=C_TO, edgecolor="black", linewidth=0.4,
           zorder=5, label="detected TO")
ax.set_xlim(t[lo_c], t[hi_c])
ax.set_xlabel("Time (s)")
ax.set_ylabel("Sagittal angular velocity (rad/s)")
ax.grid(True, alpha=0.25, lw=0.4)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3,
          framealpha=0.95, fontsize=8.0, handlelength=1.6,
          borderaxespad=0.2)
save(fig, "Figure2c_adaptive_thresholds.png")


# ============================================================================
# (d) Cross-modality alignment
# ============================================================================
fig, ax = plt.subplots(figsize=(6.5, 4.2))
imu = sio.loadmat(RAW_DIR / "IMU data" / f"Walking_{chosen}.mat",
                  squeeze_me=True, struct_as_record=False)["Walking"]
fp = sio.loadmat(RAW_DIR / "Synchronized Force Platform Data" / f"Walking_Plate_{chosen}.mat",
                 squeeze_me=True, struct_as_record=False)
rsh_gz = imu.rshank.gyr[:, 2] * np.pi / 180.0
n_imu = len(rsh_gz)
t_imu = np.arange(n_imu) / FS

fv1 = fp["footplate_1"].F_V
fv2 = fp["footplate_2"].F_V
n_fp = len(fv1)
t_fp  = np.arange(n_fp) / FS_FP

above = (fv1 > 50) | (fv2 > 50)
hits = np.flatnonzero(above)
if len(hits) == 0:
    t_start = 0; t_end = 8
else:
    t_first = hits[0] / FS_FP
    t_start = max(0, t_first - 1.5)
    t_end   = min(t_fp[-1], t_first + 4.0)

from scipy.signal import butter, filtfilt
b, a = butter(4, 15.0 / (0.5 * FS), btype="low")
gz_f = filtfilt(b, a, rsh_gz - np.median(rsh_gz))

ax2 = ax.twinx()
l1 = ax.plot(t_imu, gz_f, color=C_RSH, lw=1.1,
             label="right shank gyro$_z$ (rad/s)")
l2 = ax2.plot(t_fp, fv1, color="#7B3F00", lw=1.1, alpha=0.9,
              label="FP1 vertical force F$_V$ (N)")
l3 = ax2.plot(t_fp, fv2, color="#5C8F4C", lw=1.1, alpha=0.9,
              label="FP2 vertical force F$_V$ (N)")
ax2.axhline(20, color="0.5", lw=0.5, ls="--")
ax2.text(t_end - 0.05, 25, "20 N threshold",
         ha="right", va="bottom", fontsize=8.5, color="0.40")

ax.set_xlim(t_start, t_end)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Sagittal angular velocity (rad/s)", color=C_RSH)
ax2.set_ylabel("Vertical force F$_V$ (N)", color="0.20")
ax.tick_params(axis="y", labelcolor=C_RSH)
ax2.tick_params(axis="y", labelcolor="0.20")
ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)
lines = l1 + l2 + l3
ax.legend(lines, [l.get_label() for l in lines],
          loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3,
          framealpha=0.95, fontsize=8.0, borderaxespad=0.2)
save(fig, "Figure2d_cross_modality.png")
