#!/usr/bin/env python3
"""
Diagnostic script to verify joint reorder correctness across all dataset/robot combinations.

Checks {Egodex, VITRA} x {ALLEX, GR1} raw source data and converted LeRobot data
to detect bugs in STATE_REORDER_INDICES (like the GR1 waist bug where alphabetical
joint ordering was used instead of HDF5 storage ordering).

Usage:
    /fsx/rlwrld/sejune/rw_retargeting/.venv/bin/python runner/utils/validate_joint_reorder.py
"""

import sys
import json
import os

import h5py
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/fsx/rlwrld/sejune/rw_retargeting/src")
from rwrt.utils.lerobot_utils import (
    GR1_STATE_REORDER_INDICES,
    ALLEX_STATE_REORDER_INDICES,
    GR1_HDF5_JOINT_NAMES,
    GR1_HDF5_JOINT_MAP,
    GR1_JOINT_MAP,
    ALLEX_JOINT_MAP,
    GR1_ACTION_INDEX_TO_JOINT,
    ALLEX_ACTION_INDEX_TO_JOINT,
)

# ── Joint group definitions (action-space indices) ──────────────────────────

GR1_JOINT_GROUPS = {
    "left_arm":  (0, 7),
    "left_hand": (7, 13),
    "left_leg":  (13, 19),
    "neck":      (19, 22),
    "right_arm": (22, 29),
    "right_hand":(29, 35),
    "right_leg": (35, 41),
    "waist":     (41, 44),
}

ALLEX_JOINT_GROUPS = {
    "right_arm":  (0, 7),
    "left_arm":   (7, 14),
    "right_hand": (14, 29),
    "left_hand":  (29, 44),
    "neck":       (44, 46),
    "waist":      (46, 48),
}

# ── Paths ───────────────────────────────────────────────────────────────────

EGODEX_ALLEX_RAW = "/fsx/ns1/datasets/egodex_RobotName.ALLEX_multi_high_zed_mini_20_left_v5"
EGODEX_GR1_RAW   = "/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v4"

VITRA_ALLEX_RAW = "/fsx/ns1/datasets/vitra_RobotName.ALLEX_multi_high_zed_mini_20_left_v5/Annotation"

EGODEX_ALLEX_LEROBOT = "/fsx/ns1/datasets/egodex_RobotName.ALLEX_multi_high_zed_mini_20_left_v5_lerobot/allex"
EGODEX_GR1_LEROBOT   = "/fsx/ns1/datasets/egodex_RobotName.GR1_multi_egoview_camera_v4_lerobot/gr1"
VITRA_ALLEX_LEROBOT  = "/fsx/ns1/datasets/vitra_RobotName.ALLEX_multi_high_zed_mini_20_left_v5_lerobot_shard0/allex"
VITRA_GR1_LEROBOT    = "/fsx/ns1/datasets/vitra_RobotName.GR1_multi_egoview_camera_v4_lerobot/gr1"

# ── Helpers ─────────────────────────────────────────────────────────────────

def sample_files_fast(root_dir, ext, n_samples=5):
    """Sample files by walking directories, without enumerating all files."""
    collected = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        matching = [os.path.join(dirpath, f) for f in filenames if f.endswith(ext)]
        if matching:
            # Take up to 2 from each directory to get variety
            collected.extend(matching[:2])
            if len(collected) >= n_samples * 10:
                break
    if not collected:
        return []
    rng = np.random.default_rng(42)
    indices = rng.choice(len(collected), min(n_samples, len(collected)), replace=False)
    return [collected[i] for i in indices]


def sample_parquet_fast(root_dir, n_samples=3):
    """Find a few parquet files quickly by walking into first data/ directories."""
    collected = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        matching = [os.path.join(dirpath, f) for f in filenames if f.endswith(".parquet")]
        if matching:
            collected.extend(matching[:2])
            if len(collected) >= n_samples * 5:
                break
    if not collected:
        return []
    rng = np.random.default_rng(42)
    indices = rng.choice(len(collected), min(n_samples, len(collected)), replace=False)
    return [collected[i] for i in indices]


def is_all_zero(arr, axis=0, atol=1e-8):
    """Check if each column/dim is all zeros."""
    return np.all(np.abs(arr) < atol, axis=axis)


def print_group_summary(label, arr, joint_groups, raw_dims_map=None):
    """Print zero/non-zero status for each joint group."""
    for group_name, (start, end) in joint_groups.items():
        group_data = arr[:, start:end]
        zeros = is_all_zero(group_data, axis=0)
        n_zero = int(np.sum(zeros))
        n_total = end - start
        status = "ALL ZERO" if n_zero == n_total else ("PARTIAL ZERO" if n_zero > 0 else "OK (non-zero)")
        raw_info = ""
        if raw_dims_map and group_name in raw_dims_map:
            raw_info = f" (raw dims {raw_dims_map[group_name]})"
        tag = "  WARN" if "ZERO" in status else "    OK"
        print(f"  [{tag}] {label} {group_name:>12s} [action {start:2d}:{end:2d}]{raw_info} -> {status} ({n_zero}/{n_total} zero dims)")


def check_joint_name_ordering(actual_names, expected_map, label):
    """Compare actual joint names from data with expected joint map ordering."""
    expected_names = sorted(expected_map.keys(), key=lambda k: expected_map[k])
    mismatches = []
    for i, (actual, expected) in enumerate(zip(actual_names, expected_names)):
        actual_str = actual.decode("utf-8") if isinstance(actual, bytes) else str(actual)
        if actual_str != expected:
            mismatches.append((i, actual_str, expected))
    if mismatches:
        print(f"  [  WARN] {label}: joint name ordering MISMATCHES ({len(mismatches)} diffs):")
        for i, actual, expected in mismatches[:5]:
            print(f"           dim {i}: file='{actual}' vs expected='{expected}'")
        if len(mismatches) > 5:
            print(f"           ... and {len(mismatches) - 5} more")
        return False
    else:
        print(f"  [    OK] {label}: joint names match expected ordering ({len(actual_names)} joints)")
        return True


# ── Check 1: GR1 Egodex (HDF5) ────────────────────────────────────────────

def check_gr1_egodex(n_samples=5):
    print("\n" + "=" * 80)
    print("CHECK 1: GR1 Egodex (HDF5)")
    print("=" * 80)

    sample_files = sample_files_fast(EGODEX_GR1_RAW, ".hdf5", n_samples)
    if not sample_files:
        print("  [ERROR] No GR1 Egodex HDF5 files found!")
        return []

    print(f"  Sampled {len(sample_files)} HDF5 files")

    results = []
    for fpath in sample_files:
        print(f"\n  File: .../{'/'.join(fpath.split('/')[-3:])}")
        with h5py.File(fpath, "r") as f:
            if "robot_joint_names" in f:
                names = f["robot_joint_names"][:]
                names_str = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]
                match = all(a == b for a, b in zip(names_str, GR1_HDF5_JOINT_NAMES))
                if match:
                    print(f"  [    OK] robot_joint_names matches GR1_HDF5_JOINT_NAMES ({len(names)} joints)")
                else:
                    print(f"  [  WARN] robot_joint_names DOES NOT match GR1_HDF5_JOINT_NAMES!")
                    for i, (a, b) in enumerate(zip(names_str, GR1_HDF5_JOINT_NAMES)):
                        if a != b:
                            print(f"           dim {i}: file='{a}' vs expected='{b}'")

                alpha_match = check_joint_name_ordering(names, GR1_JOINT_MAP, "vs GR1_JOINT_MAP (alphabetical)")
                if alpha_match:
                    print("  [  WARN] HDF5 is in ALPHABETICAL order -> using GR1_JOINT_MAP would be correct")
                    print("           but GR1_HDF5_JOINT_MAP was introduced because it's NOT alphabetical!")

            raw_state = f["robot_joints"][:]
            print(f"  Raw shape: {raw_state.shape}")

            zero_mask = is_all_zero(raw_state, axis=0)
            zero_dims = np.where(zero_mask)[0].tolist()
            print(f"  Raw all-zero dims: {zero_dims if zero_dims else 'none'}")
            print(f"  Raw waist dims 0-2 zero? {all(zero_mask[i] for i in range(0, 3))}")
            print(f"  Raw neck  dims 3-5 zero? {all(zero_mask[i] for i in range(3, 6))}")
            print(f"  Raw legs dims 32-43 zero? {all(zero_mask[i] for i in range(32, 44))}")

            reordered = raw_state[:, GR1_STATE_REORDER_INDICES]
            print(f"\n  After GR1_STATE_REORDER_INDICES ({len(GR1_STATE_REORDER_INDICES)} dims):")
            print_group_summary("GR1 Egodex", reordered, GR1_JOINT_GROUPS,
                                raw_dims_map={"waist": "0-2", "neck": "3-5", "left_leg": "32-37", "right_leg": "38-43"})

            results.append({
                "dataset": "Egodex", "robot": "GR1", "file": fpath,
                "waist_zero_after_reorder": bool(np.all(np.abs(reordered[:, 41:44]) < 1e-8)),
                "neck_zero_after_reorder": bool(np.all(np.abs(reordered[:, 19:22]) < 1e-8)),
            })
    return results


# ── Check 2: ALLEX Egodex (HDF5) ──────────────────────────────────────────

def check_allex_egodex(n_samples=5):
    print("\n" + "=" * 80)
    print("CHECK 2: ALLEX Egodex (HDF5)")
    print("=" * 80)

    sample_files = sample_files_fast(EGODEX_ALLEX_RAW, ".hdf5", n_samples)
    if not sample_files:
        print("  [ERROR] No ALLEX Egodex HDF5 files found!")
        return []

    print(f"  Sampled {len(sample_files)} HDF5 files")

    results = []
    for fpath in sample_files:
        print(f"\n  File: .../{'/'.join(fpath.split('/')[-3:])}")
        with h5py.File(fpath, "r") as f:
            if "robot_joint_names" in f:
                names = f["robot_joint_names"][:]
                names_str = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]

                alpha_match = check_joint_name_ordering(names, ALLEX_JOINT_MAP, "vs ALLEX_JOINT_MAP (alphabetical)")
                if alpha_match:
                    print("  [    OK] ALLEX HDF5 IS in alphabetical order -> ALLEX_JOINT_MAP is correct source ordering")
                else:
                    print("  [  WARN] ALLEX HDF5 is NOT in alphabetical order -> ALLEX needs an HDF5_JOINT_MAP fix!")
                    print("           Actual ordering from file:")
                    for i, n in enumerate(names_str):
                        expected_idx = ALLEX_JOINT_MAP.get(n, "???")
                        print(f"             dim {i}: '{n}' (ALLEX_JOINT_MAP index: {expected_idx})")
            else:
                print("  [  WARN] No robot_joint_names dataset in file!")

            raw_state = f["robot_joints"][:]
            print(f"  Raw shape: {raw_state.shape}")

            zero_mask = is_all_zero(raw_state, axis=0)
            zero_dims = np.where(zero_mask)[0].tolist()
            print(f"  Raw all-zero dims: {zero_dims if zero_dims else 'none'}")
            print(f"  Raw neck  dims 22-23 (alpha) zero? {all(zero_mask[i] for i in range(22, 24))}")
            print(f"  Raw waist dims 46-47 (alpha) zero? {all(zero_mask[i] for i in range(46, 48))}")

            reordered = raw_state[:, ALLEX_STATE_REORDER_INDICES]
            print(f"\n  After ALLEX_STATE_REORDER_INDICES ({len(ALLEX_STATE_REORDER_INDICES)} dims):")
            print_group_summary("ALLEX Egodex", reordered, ALLEX_JOINT_GROUPS,
                                raw_dims_map={"neck": "22-23 (alpha)", "waist": "46-47 (alpha)"})

            results.append({
                "dataset": "Egodex", "robot": "ALLEX", "file": fpath,
                "waist_zero_after_reorder": bool(np.all(np.abs(reordered[:, 46:48]) < 1e-8)),
                "neck_zero_after_reorder": bool(np.all(np.abs(reordered[:, 44:46]) < 1e-8)),
            })
    return results


# ── Check 3: ALLEX VITRA (NPY) ────────────────────────────────────────────

def check_allex_vitra(n_samples=5):
    print("\n" + "=" * 80)
    print("CHECK 3: ALLEX VITRA (NPY)")
    print("=" * 80)

    sample_files = sample_files_fast(VITRA_ALLEX_RAW, ".npy", n_samples)
    if not sample_files:
        print("  [ERROR] No ALLEX VITRA NPY files found!")
        return []

    print(f"  Sampled {len(sample_files)} NPY files")

    results = []
    for fpath in sample_files:
        print(f"\n  File: .../{'/'.join(fpath.split('/')[-3:])}")
        data = np.load(fpath, allow_pickle=True).item()

        if "robot_joint_names" in data:
            names = data["robot_joint_names"]
            names_str = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in names]
            alpha_match = check_joint_name_ordering(names, ALLEX_JOINT_MAP, "vs ALLEX_JOINT_MAP (alphabetical)")
            if alpha_match:
                print("  [    OK] VITRA ALLEX NPY is in alphabetical order -> ALLEX_JOINT_MAP is correct")
            else:
                print("  [  WARN] VITRA ALLEX NPY is NOT in alphabetical order -> needs HDF5_JOINT_MAP fix!")
        else:
            print("  [  WARN] No robot_joint_names key in NPY file!")

        raw_state = data["robot_joints"]
        print(f"  Raw shape: {raw_state.shape}")

        if raw_state.shape[0] < 2:
            print("  [  WARN] Too few frames, skipping stats")
            continue

        zero_mask = is_all_zero(raw_state, axis=0)
        zero_dims = np.where(zero_mask)[0].tolist()
        print(f"  Raw all-zero dims: {zero_dims if zero_dims else 'none'}")
        print(f"  Raw neck  dims 22-23 (alpha) zero? {all(zero_mask[i] for i in range(22, 24))}")
        print(f"  Raw waist dims 46-47 (alpha) zero? {all(zero_mask[i] for i in range(46, 48))}")

        reordered = raw_state[:, ALLEX_STATE_REORDER_INDICES]
        print(f"\n  After ALLEX_STATE_REORDER_INDICES ({len(ALLEX_STATE_REORDER_INDICES)} dims):")
        print_group_summary("ALLEX VITRA", reordered, ALLEX_JOINT_GROUPS,
                            raw_dims_map={"neck": "22-23 (alpha)", "waist": "46-47 (alpha)"})

        results.append({
            "dataset": "VITRA", "robot": "ALLEX", "file": fpath,
            "waist_zero_after_reorder": bool(np.all(np.abs(reordered[:, 46:48]) < 1e-8)),
            "neck_zero_after_reorder": bool(np.all(np.abs(reordered[:, 44:46]) < 1e-8)),
        })
    return results


# ── Check 4: GR1 VITRA — no raw retargeted data available ─────────────────

def check_gr1_vitra():
    print("\n" + "=" * 80)
    print("CHECK 4: GR1 VITRA (raw NPY)")
    print("=" * 80)
    print("  [  SKIP] No raw GR1 VITRA retargeted directory found.")
    print("           Only the converted LeRobot version exists at:")
    print(f"           {VITRA_GR1_LEROBOT}")
    print("           Will check converted LeRobot data in Check 5 instead.")
    return []


# ── Check 5: Converted LeRobot Data ───────────────────────────────────────

def check_converted_lerobot():
    print("\n" + "=" * 80)
    print("CHECK 5: Converted LeRobot Data (parquet)")
    print("=" * 80)

    datasets = [
        ("Egodex", "ALLEX", EGODEX_ALLEX_LEROBOT, ALLEX_JOINT_GROUPS),
        ("Egodex", "GR1",   EGODEX_GR1_LEROBOT,   GR1_JOINT_GROUPS),
        ("VITRA",  "ALLEX", VITRA_ALLEX_LEROBOT,   ALLEX_JOINT_GROUPS),
        ("VITRA",  "GR1",   VITRA_GR1_LEROBOT,     GR1_JOINT_GROUPS),
    ]

    results = []
    for ds_name, robot, base_path, joint_groups in datasets:
        print(f"\n  --- {ds_name} {robot} ---")

        sample_files = sample_parquet_fast(base_path, n_samples=3)
        if not sample_files:
            print(f"  [ERROR] No parquet files found under {base_path}")
            continue

        print(f"  Sampled {len(sample_files)} parquet files")

        for fpath in sample_files:
            print(f"\n  File: .../{'/'.join(fpath.split('/')[-4:])}")
            table = pq.read_table(fpath)
            df = table.to_pandas()

            if "observation.state" not in df.columns:
                print("  [  WARN] No 'observation.state' column!")
                continue

            states = np.array(df["observation.state"].tolist())
            print(f"  observation.state shape: {states.shape}")

            if states.shape[0] == 0:
                print("  [  WARN] Empty episode")
                continue

            print_group_summary(f"{ds_name} {robot} LeRobot", states, joint_groups)

            # Check modality.json
            meta_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(fpath))), "meta")
            modality_path = os.path.join(meta_dir, "modality.json")
            if os.path.exists(modality_path):
                with open(modality_path) as mf:
                    modality = json.load(mf)
                if "state" in modality:
                    for group_name, info in modality["state"].items():
                        start = info.get("start")
                        end = info.get("end")
                        if start is not None and end is not None:
                            group_data = states[:, start:end]
                            n_zero = int(np.sum(is_all_zero(group_data, axis=0)))
                            if n_zero > 0:
                                print(f"  [  WARN] modality.json group '{group_name}' [{start}:{end}]: "
                                      f"{n_zero}/{end-start} dims all-zero")

            if robot == "GR1":
                waist_slice = slice(41, 44)
                neck_slice = slice(19, 22)
            else:
                waist_slice = slice(46, 48)
                neck_slice = slice(44, 46)

            results.append({
                "dataset": ds_name, "robot": robot, "file": fpath,
                "waist_zero": bool(np.all(np.abs(states[:, waist_slice]) < 1e-8)),
                "neck_zero": bool(np.all(np.abs(states[:, neck_slice]) < 1e-8)),
            })
    return results


# ── Summary Table ──────────────────────────────────────────────────────────

def print_summary(all_results):
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)

    header = f"{'Source':<10} {'Dataset':<8} {'Robot':<6} {'Waist Zero?':<13} {'Neck Zero?':<13} {'Status':<10}"
    print(header)
    print("-" * len(header))

    for r in all_results:
        source = "LeRobot" if "lerobot" in r.get("file", "").lower() or r.get("file", "").endswith(".parquet") else "Raw"
        ds = r["dataset"]
        robot = r["robot"]
        waist_key = "waist_zero_after_reorder" if "waist_zero_after_reorder" in r else "waist_zero"
        neck_key = "neck_zero_after_reorder" if "neck_zero_after_reorder" in r else "neck_zero"
        waist_z = "YES" if r[waist_key] else "no"
        neck_z = "YES" if r[neck_key] else "no"
        status = "BUG!" if r[waist_key] or r[neck_key] else "OK"
        print(f"{source:<10} {ds:<8} {robot:<6} {waist_z:<13} {neck_z:<13} {status:<10}")

    bugs = [r for r in all_results
            if r.get("waist_zero_after_reorder", r.get("waist_zero", False))
            or r.get("neck_zero_after_reorder", r.get("neck_zero", False))]
    if bugs:
        print(f"\n  WARNING: {len(bugs)} samples have zero waist or neck after reorder!")
    else:
        print(f"\n  All {len(all_results)} samples have non-zero waist and neck. Reorder looks correct.")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    np.random.seed(42)

    all_results = []
    all_results.extend(check_gr1_egodex(n_samples=5))
    all_results.extend(check_allex_egodex(n_samples=5))
    all_results.extend(check_allex_vitra(n_samples=5))
    all_results.extend(check_gr1_vitra())
    all_results.extend(check_converted_lerobot())

    print_summary(all_results)


if __name__ == "__main__":
    main()
