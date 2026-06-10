"""
harmonize_camargo.py
====================
Convert Camargo et al. 2021 (J Biomech) IMU + gait-cycle .mat files into
the Pacini-compatible CSV schema used by the rest of this codebase:
    time_s, gyro_z_rad_s, acc_y_m_s2, gt_HS, gt_TO

The Camargo files are stored as MATLAB MCOS tables, which scipy / mat73 /
pymatreader cannot decode directly.  We instead extract miMATRIX entries
from each file's ``__function_workspace__`` blob.

IMU table column order (25 columns):
  [0]  Header (timestamp, s)
  [1-3]  foot_Accel_{X,Y,Z}
  [4-6]  foot_Gyro_{X,Y,Z}
  [7-9]  shank_Accel_{X,Y,Z}      X is gravity-aligned (vertical)
  [10-12]  shank_Gyro_{X,Y,Z}     Y is the sagittal mid-swing axis
  [13-15]  thigh_Accel_{X,Y,Z}
  [16-18]  thigh_Gyro_{X,Y,Z}
  [19-21]  trunk_Accel_{X,Y,Z}
  [22-24]  trunk_Gyro_{X,Y,Z}

gcRight table (3 columns):
  [0] Header,  [1] HeelStrike phase %,  [2] ToeOff phase %
HS / TO sample indices are the resets diff(col) < -50.

Pacini -> Camargo axis mapping:
   pacini gyro_z_rad_s  <-  camargo shank_Gyro_Y
   pacini acc_y_m_s2    <-  camargo shank_Accel_X * 9.80665   (g -> m/s^2)

The raw directory layout in this repo is:
   data/camargo_2021_raw/
     Part1/Data repository.../  AB06.zip .. AB14.zip
     Part2/Subjects_Part2_AB15-AB24.zip      (contains AB15/..AB24/ folders)
     Part 3/Subjects_Part3_AB25-AB30.zip     (contains AB25/..AB30/ folders)

This harmonizer:
  1. Discovers each subject in any of those layouts (per-subject .zip,
     pre-extracted folder, or multi-subject .zip).
  2. Streams just the wanted files (imu/, gcRight/) for that subject to
     a temporary work dir.
  3. Decodes and writes CSVs to data/camargo_2021/.
  4. Cleans up the temp dir, then moves on.

Output (data/camargo_2021/):
   camargo_<subject>_<mode>_<trial>.csv     - one CSV per trial
   _summary.csv                              - per-trial event counts

Usage:
   python harmonize_camargo.py                    # process all 22 subjects
   python harmonize_camargo.py --subject AB06     # one subject
   python harmonize_camargo.py --max-trials 5     # quick smoke test
"""
from __future__ import annotations

import argparse
import struct
import zipfile
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from pymatreader import read_mat

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "camargo_2021_raw"
OUT_DIR = ROOT / "data" / "camargo_2021"
WORK_DIR = ROOT / "data" / "camargo_2021_work"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

G = 9.80665
FS = 200.0
IMU_SHANK_GYRO_Y = 11
IMU_SHANK_ACCEL_X = 7
IMU_HEADER = 0

WANTED_SENSORS = {"imu", "gcRight", "gcright"}
SKIP_MODES = {"treadmill"}
MODE_ALIASES = {       # lowercase -> canonical
    "levelground": "levelground",
    "ramp":        "ramp",
    "stair":       "stair",
}


# ---------------------------------------------------------------------------
# Low-level MCOS table decoding
# ---------------------------------------------------------------------------
def extract_arrays(fw_bytes: bytes) -> list:
    arrays = []
    offset = 0
    n = len(fw_bytes)
    while offset < n - 8:
        typ = struct.unpack("<I", fw_bytes[offset:offset + 4])[0]
        if typ == 14:
            siz = struct.unpack("<I", fw_bytes[offset + 4:offset + 8])[0]
            if 100 < siz < 5_000_000:
                try:
                    p = offset + 8
                    fl_siz = struct.unpack("<I", fw_bytes[p + 4:p + 8])[0]
                    cls = fw_bytes[p + 8]
                    p += 8 + fl_siz
                    dim_siz = struct.unpack("<I", fw_bytes[p + 4:p + 8])[0]
                    n_dim = dim_siz // 4
                    dims = struct.unpack(f"<{n_dim}I",
                                         fw_bytes[p + 8:p + 8 + dim_siz])
                    p += 8 + dim_siz
                    if dim_siz % 8 != 0:
                        p += 8 - (dim_siz % 8)
                    nm_typ_raw = struct.unpack("<I", fw_bytes[p:p + 4])[0]
                    nm_siz_raw = struct.unpack("<I",
                                                fw_bytes[p + 4:p + 8])[0]
                    if (nm_typ_raw >> 16) != 0:
                        p += 8
                    else:
                        nm_siz = nm_siz_raw
                        p += 8 + nm_siz
                        if nm_siz % 8 != 0:
                            p += 8 - (nm_siz % 8)
                    d_typ = struct.unpack("<I", fw_bytes[p:p + 4])[0]
                    d_siz = struct.unpack("<I", fw_bytes[p + 4:p + 8])[0]
                    p += 8
                    if d_typ == 9:
                        arr = np.frombuffer(fw_bytes[p:p + d_siz],
                                             dtype="<f8").copy()
                        arrays.append({"dims": dims, "class": cls,
                                        "data": arr})
                        offset = offset + 8 + siz
                        continue
                except Exception:
                    pass
        offset += 4
    return arrays


def load_imu_table(path: Path):
    m = read_mat(str(path))
    arrs = extract_arrays(m["__function_workspace__"].tobytes())
    if len(arrs) < 25:
        return None
    header = arrs[IMU_HEADER]["data"]
    gyro_z = arrs[IMU_SHANK_GYRO_Y]["data"]
    acc_y  = arrs[IMU_SHANK_ACCEL_X]["data"] * G
    return header, gyro_z, acc_y


def load_gc_table(path: Path):
    m = read_mat(str(path))
    arrs = extract_arrays(m["__function_workspace__"].tobytes())
    if len(arrs) < 3:
        return None
    header = arrs[0]["data"]
    hs_phase = arrs[1]["data"]
    to_phase = arrs[2]["data"]
    hs_idx = np.flatnonzero(np.diff(hs_phase) < -50.0) + 1
    to_idx = np.flatnonzero(np.diff(to_phase) < -50.0) + 1
    return header, hs_idx, to_idx


# ---------------------------------------------------------------------------
# Per-trial conversion
# ---------------------------------------------------------------------------
def process_trial(imu_path: Path, gc_path: Path, out_csv: Path):
    imu = load_imu_table(imu_path)
    gc = load_gc_table(gc_path)
    if imu is None or gc is None:
        return None
    header_imu, gyro_z, acc_y = imu
    header_gc, hs_idx, to_idx = gc
    n = min(len(header_imu), len(header_gc))
    if n < 200:
        return None
    gt_hs = np.zeros(n, dtype=np.int8)
    gt_to = np.zeros(n, dtype=np.int8)
    hs_idx = hs_idx[hs_idx < n]
    to_idx = to_idx[to_idx < n]
    gt_hs[hs_idx] = 1
    gt_to[to_idx] = 1
    df = pd.DataFrame({
        "time_s": header_imu[:n] - header_imu[0],
        "gyro_z_rad_s": gyro_z[:n],
        "acc_y_m_s2": acc_y[:n],
        "gt_HS": gt_hs,
        "gt_TO": gt_to,
    })
    df.to_csv(out_csv, index=False)
    return {"trial": out_csv.stem, "n_samples": n,
            "n_HS": int(gt_hs.sum()), "n_TO": int(gt_to.sum())}


def process_subject_dir(subject_dir: Path, subject: str,
                         max_trials: int | None = None) -> list:
    """Walk an extracted AB## directory tree; process every trial we find."""
    summaries = []
    n = 0
    for date_dir in sorted(subject_dir.iterdir()):
        if not date_dir.is_dir():
            continue
        for mode_dir in sorted(date_dir.iterdir()):
            if not mode_dir.is_dir():
                continue
            mode_key = mode_dir.name.lower()
            if mode_key in SKIP_MODES:
                continue
            canonical_mode = MODE_ALIASES.get(mode_key, mode_key)
            imu_dir = None
            gc_dir = None
            for sd in mode_dir.iterdir():
                if sd.is_dir():
                    nm = sd.name.lower()
                    if nm == "imu":
                        imu_dir = sd
                    elif nm == "gcright":
                        gc_dir = sd
            if not (imu_dir and gc_dir):
                continue
            for imu_path in sorted(imu_dir.glob("*.mat")):
                if max_trials is not None and n >= max_trials:
                    return summaries
                gc_path = gc_dir / imu_path.name
                if not gc_path.exists():
                    continue
                out_csv = OUT_DIR / (
                    f"camargo_{subject}_{canonical_mode}_{imu_path.stem}.csv")
                try:
                    s = process_trial(imu_path, gc_path, out_csv)
                    if s:
                        s["subject"] = subject
                        s["mode"] = canonical_mode
                        summaries.append(s)
                        n += 1
                except Exception as e:
                    print(f"  ERROR {imu_path.name}: {type(e).__name__}: {e}")
    return summaries


# ---------------------------------------------------------------------------
# Subject discovery: handle 3 raw layouts
# ---------------------------------------------------------------------------
def discover_sources() -> dict:
    """Return dict[subject -> (source_type, path[, ab_name])].
    source_type in {'dir', 'zip', 'multizip'}."""
    sources = {}
    if not RAW_DIR.exists():
        return sources

    # 1) Already-extracted AB## directories (anywhere under camargo_2021_raw)
    for p in RAW_DIR.rglob("AB*"):
        if p.is_dir() and len(p.name) == 4 and p.name[2:].isdigit():
            sources.setdefault(p.name, ("dir", p))

    # 2) Per-subject AB##.zip files
    for p in RAW_DIR.rglob("AB*.zip"):
        stem = p.stem
        if len(stem) == 4 and stem[2:].isdigit():
            sources.setdefault(stem, ("zip", p))

    # 3) Multi-subject zips Subjects_Part*_AB*.zip
    for p in RAW_DIR.rglob("Subjects_Part*.zip"):
        try:
            with zipfile.ZipFile(p, "r") as zp:
                ab_names = set()
                for n in zp.namelist():
                    top = n.split("/")[0]
                    if (len(top) == 4 and top.startswith("AB")
                            and top[2:].isdigit()):
                        ab_names.add(top)
                for ab in ab_names:
                    sources.setdefault(ab, ("multizip", p, ab))
        except Exception:
            pass
    return sources


def materialize_subject(source: tuple, ab: str, work_dir: Path) -> Path | None:
    """Materialize a subject's relevant files (imu + gcRight) under work_dir/ab.
    Returns the root path of the extracted subject (work_dir/ab), or None."""
    kind = source[0]
    if kind == "dir":
        return source[1]    # already there
    target_root = work_dir / ab
    if target_root.exists():
        shutil.rmtree(target_root, ignore_errors=True)
    if kind == "zip":
        zip_path = source[1]
        with zipfile.ZipFile(zip_path, "r") as zp:
            to_extract = []
            for n in zp.namelist():
                if n.endswith("/"):
                    continue
                parts = n.split("/")
                if len(parts) >= 5:
                    mode, sensor = parts[2].lower(), parts[3].lower()
                    if mode in SKIP_MODES:
                        continue
                    if sensor in WANTED_SENSORS:
                        to_extract.append(n)
            zp.extractall(str(work_dir), members=to_extract)
        return target_root if target_root.exists() else None
    if kind == "multizip":
        zip_path = source[1]
        with zipfile.ZipFile(zip_path, "r") as zp:
            to_extract = []
            for n in zp.namelist():
                if n.endswith("/"):
                    continue
                parts = n.split("/")
                if parts[0] != ab:
                    continue
                if len(parts) >= 4:
                    mode, sensor = parts[2].lower(), parts[3].lower()
                    if mode in SKIP_MODES:
                        continue
                    if sensor in WANTED_SENSORS:
                        to_extract.append(n)
            zp.extractall(str(work_dir), members=to_extract)
        return target_root if target_root.exists() else None
    return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", help="process only this subject (e.g. AB06)")
    ap.add_argument("--max-trials", type=int, default=None,
                    help="cap trials per subject (smoke test)")
    ap.add_argument("--keep-work", action="store_true",
                    help="do not delete the work dir after each subject")
    args = ap.parse_args()

    sources = discover_sources()
    print(f"Discovered {len(sources)} subjects in {RAW_DIR}")
    if not sources:
        print("Nothing to process - check camargo_2021_raw layout.")
        return

    subjects_to_do = sorted(sources)
    if args.subject:
        if args.subject not in sources:
            print(f"Subject {args.subject} not found in raw data.")
            return
        subjects_to_do = [args.subject]

    all_summary = []
    for ab in subjects_to_do:
        src = sources[ab]
        print(f"--- {ab}   source={src[0]:8s}  path={src[1].name}")
        try:
            subj_root = materialize_subject(src, ab, WORK_DIR)
        except Exception as e:
            print(f"  could not materialize {ab}: {type(e).__name__}: {e}")
            continue
        if subj_root is None or not subj_root.exists():
            print(f"  no usable subject dir for {ab}")
            continue
        try:
            summaries = process_subject_dir(subj_root, ab,
                                             max_trials=args.max_trials)
            all_summary.extend(summaries)
            print(f"  -> {len(summaries)} trials, "
                  f"{sum(s['n_HS'] for s in summaries)} HS, "
                  f"{sum(s['n_TO'] for s in summaries)} TO")
        finally:
            if src[0] != "dir" and not args.keep_work:
                shutil.rmtree(subj_root, ignore_errors=True)

    if all_summary:
        df = pd.DataFrame(all_summary)
        df.to_csv(OUT_DIR / "_summary.csv", index=False)
        print()
        print("=== Camargo harmonization summary ===")
        print("  Subjects processed:", df["subject"].nunique())
        print("  Trials written   :", len(df))
        print("  Total HS events  :", int(df["n_HS"].sum()))
        print("  Total TO events  :", int(df["n_TO"].sum()))
        print()
        print("  Per mode breakdown:")
        print(df.groupby("mode")[["n_HS", "n_TO"]].sum())


if __name__ == "__main__":
    main()
