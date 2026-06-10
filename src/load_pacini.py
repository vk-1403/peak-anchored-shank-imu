"""
load_pacini.py
==============
Adapter for the Pacini Panebianco et al. (2020) Mendeley dataset

  "Foot Platform and Inertial Wearable Sensor Data Gait"
  DOI: 10.17632/92xd6g4xpk.3,  CC BY 4.0

Converts paired (IMU, force-platform) walking trials into the same truncated
CSV format used elsewhere in this project:

    time_s, gyro_z_rad_s, acc_y_m_s2, gt_HS, gt_TO

Sampling rates determined from the data:
    IMU            : 200 Hz   (units in the source: deg/s for gyro, g for accel)
    Force platform : 707.8 Hz (units: N)

Sagittal-plane shank rotation is in the **z**-axis of the source files.

For each paired trial we:
  1. Load right-shank and left-shank IMU.
  2. Load both force platforms (footplate_1 and footplate_2 vertical force).
  3. Identify "real" foot contacts on each platform - rising / falling edges of
     a 20 N threshold with a minimum contact duration of 200 ms.
  4. Convert force-platform event indices to the IMU time base (200 Hz).
  5. Decide which platform corresponds to which shank by checking which side's
     low-pass-filtered gyro_z has a clearer local minimum near each FP rising
     edge (heel-strike).
  6. Save one CSV per shank with ground-truth HS / TO marked only on the
     samples that the corresponding force platform validated.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import butter, filtfilt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "Foot Platform and Inertial Wearable Sensor Data Gait"
IMU_DIR = DATASET_DIR / "IMU data"
FP_DIR  = DATASET_DIR / "Synchronized Force Platform Data"
OUT_DIR = ROOT / "data" / "pacini_real"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FS_IMU = 200.0          # samples / second
FS_FP  = 707.8          # samples / second
GRF_THRESHOLD = 20.0    # N, standard for HS / TO from vertical GRF
MIN_CONTACT_S = 0.20    # seconds, reject brief threshold flickers


# ---------------------------------------------------------------------------
# Dataset listing
# ---------------------------------------------------------------------------
def paired_trials() -> list[int]:
    """Return trial numbers for which both an IMU and a force-platform file exist."""
    imu_ids = {int(p.stem.split("_")[-1]) for p in IMU_DIR.glob("Walking_*.mat")}
    fp_ids  = {int(p.stem.split("_")[-1]) for p in FP_DIR.glob("Walking_Plate_*.mat")}
    return sorted(imu_ids & fp_ids)


# ---------------------------------------------------------------------------
# Force-platform event detection
# ---------------------------------------------------------------------------
def fp_events(fv: np.ndarray, fs: float = FS_FP,
              threshold: float = GRF_THRESHOLD,
              min_contact_s: float = MIN_CONTACT_S):
    """
    Return list of (rise_idx, fall_idx) pairs for sustained contacts.
    Indices are in the FP sample base.
    """
    above = (fv > threshold).astype(int)
    rising  = np.flatnonzero(np.diff(above) == 1)  + 1
    falling = np.flatnonzero(np.diff(above) == -1) + 1
    pairs = []
    min_n = int(round(min_contact_s * fs))
    for r in rising:
        f = falling[falling > r]
        if not len(f):
            break
        f0 = f[0]
        if (f0 - r) >= min_n:
            pairs.append((int(r), int(f0)))
    return pairs


# ---------------------------------------------------------------------------
# Per-trial conversion
# ---------------------------------------------------------------------------
def _filter_gyr(g: np.ndarray) -> np.ndarray:
    b, a = butter(4, 15.0 / (0.5 * FS_IMU), btype="low")
    return filtfilt(b, a, g)


def assign_platform_to_shank(rsh_gz: np.ndarray, lsh_gz: np.ndarray,
                              hs_imu_idx: int, win_s: float = 0.20) -> str:
    """
    Decide which shank owns a heel-strike at hs_imu_idx by comparing the depth
    of the local gyro_z minimum within +/- win_s around that sample.
    The shank in stance has the deeper negative dip.
    """
    half = int(win_s * FS_IMU)
    a = max(hs_imu_idx - half, 0)
    b = min(hs_imu_idx + half, len(rsh_gz) - 1)
    return "rshank" if rsh_gz[a:b].min() < lsh_gz[a:b].min() else "lshank"


def convert_trial(trial: int) -> dict:
    """Load and convert one paired trial. Returns a dict with one entry per shank
    that received at least one validated event."""
    imu = sio.loadmat(IMU_DIR / f"Walking_{trial}.mat",
                      squeeze_me=True, struct_as_record=False)["Walking"]
    fp  = sio.loadmat(FP_DIR / f"Walking_Plate_{trial}.mat",
                      squeeze_me=True, struct_as_record=False)

    # ---- IMU: extract sagittal gyro and vertical acc, convert units ----
    deg2rad = np.pi / 180.0
    rsh = imu.rshank
    lsh = imu.lshank
    rsh_gz = rsh.gyr[:, 2] * deg2rad        # rad/s
    lsh_gz = lsh.gyr[:, 2] * deg2rad
    rsh_ay = rsh.acc[:, 0] * 9.81           # m/s^2  (axis 0 has gravity -> vertical)
    lsh_ay = lsh.acc[:, 0] * 9.81

    n_imu = len(rsh_gz)
    t_imu = np.arange(n_imu) / FS_IMU

    rsh_gz_f = _filter_gyr(rsh_gz)
    lsh_gz_f = _filter_gyr(lsh_gz)

    # ---- FP: events on each platform ----
    fp_pairs = []   # list of (platform_name, rise_imu_idx, fall_imu_idx)
    for pname, key in [("footplate_1", "footplate_1"), ("footplate_2", "footplate_2")]:
        if key not in fp:
            continue
        fv = getattr(fp[key], "F_V")
        for r, f in fp_events(fv):
            r_imu = int(round(r * FS_IMU / FS_FP))
            f_imu = int(round(f * FS_IMU / FS_FP))
            if 0 <= r_imu < n_imu and 0 <= f_imu < n_imu:
                fp_pairs.append((pname, r_imu, f_imu))

    if not fp_pairs:
        return {}

    # ---- Assign each event to the right or left shank ----
    out = {"rshank": {"gz": rsh_gz, "ay": rsh_ay, "hs": [], "to": []},
           "lshank": {"gz": lsh_gz, "ay": lsh_ay, "hs": [], "to": []}}
    for pname, r_imu, f_imu in fp_pairs:
        side = assign_platform_to_shank(rsh_gz_f, lsh_gz_f, r_imu)
        out[side]["hs"].append(r_imu)
        out[side]["to"].append(f_imu)

    return {side: d for side, d in out.items() if d["hs"]}


def save_trial_csvs(trial: int, data: dict):
    """Write one CSV per shank that has events."""
    for side, d in data.items():
        n = len(d["gz"])
        gt_hs = np.zeros(n, dtype=int); gt_hs[d["hs"]] = 1
        gt_to = np.zeros(n, dtype=int); gt_to[d["to"]] = 1
        df = pd.DataFrame({
            "time_s":       np.round(np.arange(n) / FS_IMU, 6),
            "gyro_z_rad_s": np.round(d["gz"], 5),
            "acc_y_m_s2":   np.round(d["ay"], 5),
            "gt_HS":        gt_hs,
            "gt_TO":        gt_to,
        })
        out = OUT_DIR / f"pacini_T{trial:02d}_{side}.csv"
        df.to_csv(out, index=False)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------
def main():
    trials = paired_trials()
    print(f"Found {len(trials)} paired trials")
    n_csv = 0; n_events = 0
    for t in trials:
        try:
            d = convert_trial(t)
        except Exception as e:
            print(f"  trial {t}: SKIPPED ({e})")
            continue
        if not d:
            continue
        save_trial_csvs(t, d)
        for side, sd in d.items():
            n_csv += 1
            n_events += len(sd["hs"])
        sides = "+".join(d.keys())
        n_evt_trial = sum(len(sd["hs"]) for sd in d.values())
        print(f"  trial {t:2d}: {sides:15s}  {n_evt_trial} HS/TO events")

    print(f"\nSaved {n_csv} CSV files to {OUT_DIR}")
    print(f"Total ground-truth heel-strike events: {n_events}")


if __name__ == "__main__":
    main()
