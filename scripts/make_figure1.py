"""
make_figure1.py
===============
Figure 1: six-stage IMU gait event detection workflow.

The recommended pipeline is built around mid-swing peak anchoring and
per-stride heel-strike / toe-off pairing. The bottom-left inset shows the
peak-anchored event-pairing schematic. The bottom-right inset shows the
single-cycle gyroscope trace with the pairing landmarks. A small banner
under the workflow strip names the three baseline comparators (fixed
threshold, four-state FSM, bare prominence peak) that are evaluated in
Section 5 of the manuscript.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from pathlib import Path

plt.rcParams["font.family"] = "DejaVu Serif"

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

W, H = 16.0, 8.0
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

blue = "#1F3B5B"
light_blue = "#E8F1FA"
light_orange = "#FFF1DD"
light_green = "#E6F5E6"
orange = "#D55E00"
toe_blue = "#0072B2"
grey = "#222222"

# ============================================================================
# Top row: six pipeline stages
# ============================================================================
stages = [
    ("1", "Sensor & placement", [
        "Shank-mounted IMU",
        "Sagittal Z medio-lateral",
        "Sample rate ≥ 100 Hz",
        "3-axis accel + gyro",
    ]),
    ("2", "Preprocessing", [
        "Zero-phase Butterworth",
        "Low-pass at 15 Hz",
        "Rolling-median baseline",
        "Window 1 to 2 s",
    ]),
    ("3", "Axis selection", [
        "Sagittal ωz primary",
        "Vertical accel cross-check",
        "Confirms HS impact",
        "Resolves ∼50 ms transient",
    ]),
    ("4", "Mid-swing anchor", [
        "Prominence-based peaks",
        "0.30 × (P75 − P25)",
        "Min spacing 450 ms",
        "Adapts to amplitude",
    ]),
    ("5", "Per-stride pairing", [
        "TO = latest neg. peak",
        "before mid-swing",
        "HS = earliest neg. peak",
        "after mid-swing",
    ]),
    ("6", "Event extraction", [
        "Toe-off, heel-strike",
        "Force-plate validation",
        "Bland–Altman analysis",
        "Multi-tolerance reporting",
    ]),
]

margin_x = 0.50
gap = 0.40
n = len(stages)
box_w = (W - 2 * margin_x - (n - 1) * gap) / n
box_h = 2.05
y_box = 4.35

x_positions = [margin_x + i * (box_w + gap) for i in range(n)]

for i, (num, title, lines) in enumerate(stages):
    fill = light_green if i == 5 else (light_blue if i < 3 else light_orange)
    x = x_positions[i]
    ax.add_patch(FancyBboxPatch(
        (x, y_box), box_w, box_h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.1, edgecolor=blue, facecolor=fill,
    ))
    ax.text(x + box_w / 2, y_box + box_h - 0.22,
            f"{num}. {title}",
            fontsize=9.4, fontweight="bold", color=blue,
            ha="center", va="top")
    ax.plot([x + 0.18, x + box_w - 0.18],
            [y_box + box_h - 0.50, y_box + box_h - 0.50],
            color=blue, lw=0.5, alpha=0.5)
    for j, line in enumerate(lines):
        ax.text(x + box_w / 2, y_box + box_h - 0.78 - 0.27 * j, line,
                fontsize=8.2, color=grey, ha="center", va="top")

# arrows between boxes
for i in range(n - 1):
    s = (x_positions[i] + box_w + 0.06, y_box + box_h / 2)
    e = (x_positions[i + 1] - 0.06, y_box + box_h / 2)
    ax.add_patch(FancyArrowPatch(
        s, e, arrowstyle="-|>", mutation_scale=14,
        linewidth=1.2, color=blue,
    ))

# group banners
y_banner = y_box + box_h + 0.50
ax.plot([x_positions[0], x_positions[2] + box_w],
        [y_banner - 0.18, y_banner - 0.18], color=blue, lw=1.0)
ax.plot([x_positions[3], x_positions[5] + box_w],
        [y_banner - 0.18, y_banner - 0.18], color=orange, lw=1.0)
ax.text((x_positions[0] + x_positions[2] + box_w) / 2, y_banner,
        "PREPROCESSING", fontsize=12.0, fontweight="bold",
        color=blue, ha="center", va="center")
ax.text((x_positions[3] + x_positions[5] + box_w) / 2, y_banner,
        "PEAK-ANCHORED EVENT DETECTION", fontsize=12.0, fontweight="bold",
        color=orange, ha="center", va="center")

# ----------------------------------------------------------------------------
# Baseline-comparators strip below the boxes
# ----------------------------------------------------------------------------
y_baseline = y_box - 0.45
ax.text(margin_x, y_baseline,
        "Baseline comparators (Section 5):",
        fontsize=9.4, color=blue, fontweight="bold", ha="left", va="center")
ax.text(margin_x + 4.0, y_baseline,
        "fixed threshold (Greene)   •   four-state FSM   •   bare prominence peak",
        fontsize=9.4, color=grey, ha="left", va="center", style="italic")

# ============================================================================
# Bottom row: two insets
# ============================================================================
inset_y, inset_h = 0.30, 3.10
left_x, left_w = 0.50, 7.40
right_x, right_w = 8.20, 7.30

ax.add_patch(FancyBboxPatch(
    (left_x, inset_y), left_w, inset_h,
    boxstyle="round,pad=0.05,rounding_size=0.10",
    linewidth=1.0, edgecolor=blue, facecolor="white",
))
ax.add_patch(FancyBboxPatch(
    (right_x, inset_y), right_w, inset_h,
    boxstyle="round,pad=0.05,rounding_size=0.10",
    linewidth=1.0, edgecolor=blue, facecolor="white",
))

ax.text(left_x + 0.25, inset_y + inset_h - 0.18,
        "Peak-anchored event pairing (per stride)",
        fontsize=9.4, fontweight="bold", color=blue, ha="left", va="top")
ax.text(right_x + 0.25, inset_y + inset_h - 0.18,
        "One-cycle gyroscope trace and event landmarks",
        fontsize=9.4, fontweight="bold", color=blue, ha="left", va="top")

# ----------------------------------------------------------------------------
# LEFT INSET: peak-anchored pairing schematic (two cycles)
# ----------------------------------------------------------------------------
sx_lo = left_x + 0.55
sx_hi = left_x + left_w - 0.45
sy_base = inset_y + 1.45
sy_amp = 0.78

def cycle(t, c):
    return (-0.85 * np.exp(-((t - c - 0.10) / 0.045) ** 2)
            + 0.18 * np.exp(-((t - c - 0.43) / 0.06) ** 2)
            + 1.20 * np.exp(-((t - c - 0.72) / 0.085) ** 2)
            - 0.10 * np.exp(-((t - c - 0.96) / 0.05) ** 2))

xs = np.linspace(0, 2.2, 600)
ys_left = cycle(xs, 0.0) + cycle(xs, 1.10)

xp = sx_lo + (sx_hi - sx_lo) * (xs / 2.2)
yp = sy_base + sy_amp * ys_left
ax.plot(xp, yp, color=blue, linewidth=1.5)
ax.plot([sx_lo, sx_hi], [sy_base, sy_base],
        color="#888888", lw=0.5, linestyle=":")

def y_at_left(t):
    return sy_base + sy_amp * (cycle(np.array([t]), 0.0)[0]
                               + cycle(np.array([t]), 1.10)[0])

cycle_offsets = [0.0, 1.10]
for c in cycle_offsets:
    msw_t = c + 0.72
    to_t = c + 0.10
    hs_t = c + 0.96
    msw_x = sx_lo + (sx_hi - sx_lo) * (msw_t / 2.2)
    to_x = sx_lo + (sx_hi - sx_lo) * (to_t / 2.2)
    hs_x = sx_lo + (sx_hi - sx_lo) * (hs_t / 2.2)
    msw_y = y_at_left(msw_t)
    to_y = y_at_left(to_t)
    hs_y = y_at_left(hs_t)

    ax.add_patch(Circle((msw_x, msw_y), 0.09,
                        facecolor=orange, edgecolor=orange, linewidth=0.9))
    ax.add_patch(Circle((to_x, to_y), 0.07,
                        facecolor=toe_blue, edgecolor=toe_blue, linewidth=0.9))
    ax.add_patch(Circle((hs_x, hs_y), 0.07,
                        facecolor=blue, edgecolor=blue, linewidth=0.9))
    ax.add_patch(FancyArrowPatch(
        (to_x, to_y - 0.05), (msw_x - 0.12, msw_y - 0.18),
        connectionstyle="arc3,rad=-0.25",
        arrowstyle="-|>", mutation_scale=10,
        linewidth=0.9, color="#888888"))
    ax.add_patch(FancyArrowPatch(
        (msw_x + 0.12, msw_y - 0.18), (hs_x, hs_y - 0.05),
        connectionstyle="arc3,rad=0.25",
        arrowstyle="-|>", mutation_scale=10,
        linewidth=0.9, color="#888888"))

# legend at bottom of inset
lx = left_x + 0.55
ly = inset_y + 0.50
ax.add_patch(Circle((lx, ly), 0.09,
                    facecolor=orange, edgecolor=orange))
ax.text(lx + 0.20, ly, "mid-swing peak (anchor)",
        fontsize=8.6, color=grey, ha="left", va="center")
ax.add_patch(Circle((lx + 2.85, ly), 0.07,
                    facecolor=toe_blue, edgecolor=toe_blue))
ax.text(lx + 3.05, ly, "toe-off (latest neg. peak before)",
        fontsize=8.6, color=grey, ha="left", va="center")
ax.add_patch(Circle((lx, ly - 0.36), 0.07,
                    facecolor=blue, edgecolor=blue))
ax.text(lx + 0.20, ly - 0.36,
        "heel-strike (earliest neg. peak after)",
        fontsize=8.6, color=grey, ha="left", va="center")

# ----------------------------------------------------------------------------
# RIGHT INSET: single-cycle annotated gyro trace
# ----------------------------------------------------------------------------
gx_lo = right_x + 0.60
gx_hi = right_x + right_w - 0.50
gy_baseline = inset_y + 1.30
gy_amp = 0.80

xs1 = np.linspace(0, 1, 360)
ys1 = (
    -0.85 * np.exp(-((xs1 - 0.10) / 0.045) ** 2)
    + 0.18 * np.exp(-((xs1 - 0.43) / 0.06) ** 2)
    + 1.20 * np.exp(-((xs1 - 0.72) / 0.085) ** 2)
    - 0.10 * np.exp(-((xs1 - 0.96) / 0.05) ** 2)
)
xp1 = gx_lo + (gx_hi - gx_lo) * xs1
yp1 = gy_baseline + gy_amp * ys1
ax.plot(xp1, yp1, color=blue, linewidth=1.7)
ax.plot([gx_lo, gx_hi], [gy_baseline, gy_baseline],
        color="#888888", lw=0.6, linestyle=":")

ax.text(gx_lo - 0.20, gy_baseline + 1.15, "$\\omega_z$",
        fontsize=10.5, color=grey, ha="center", va="center")
ax.text((gx_lo + gx_hi) / 2, gy_baseline - 1.40,
        "gait-cycle time", fontsize=9.0, color=grey,
        ha="center", va="center")

def y_at(t):
    return gy_baseline + gy_amp * (
        -0.85 * np.exp(-((t - 0.10) / 0.045) ** 2)
        + 0.18 * np.exp(-((t - 0.43) / 0.06) ** 2)
        + 1.20 * np.exp(-((t - 0.72) / 0.085) ** 2)
        - 0.10 * np.exp(-((t - 0.96) / 0.05) ** 2)
    )

landmarks = [
    (0.10, "heel-strike", blue, (0.00, -0.55)),
    (0.43, "toe-off", toe_blue, (0.30, 0.45)),
    (0.72, "mid-swing peak", orange, (0.00, 0.45)),
]
for t, label, color, (dx, dy) in landmarks:
    px = gx_lo + (gx_hi - gx_lo) * t
    py = y_at(t)
    ax.add_patch(Circle((px, py), 0.08,
                        facecolor=color, edgecolor=color, linewidth=0.9))
    ax.plot([px, px + dx], [py, py + dy], color=color, lw=0.7, alpha=0.7)
    ax.text(px + dx, py + dy, label, fontsize=8.6, color=color,
            ha="center", va="center", fontweight="bold")

plt.savefig(FIG_DIR / "Figure1_workflow.png",
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("Wrote", FIG_DIR / "Figure1_workflow.png")
