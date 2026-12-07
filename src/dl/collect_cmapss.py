"""PHASE 2 STEP 2: NASA C-MAPSS FD001 Dataset Collection & Structural Inspection."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any
import zipfile

import pandas as pd
import requests

from src.utils.config import load_config, resolve_path

CMAPSS_COLUMNS: list[str] = [
    "unit_id",
    "cycle",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{i}" for i in range(1, 22)]

FD001_FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")


def download_cmapss_fd001(
    raw_dir: Path,
    primary_zip_url: str,
    fallback_base_url: str,
    force: bool = False,
    timeout: int = 45,
) -> Path:
    """Download and extract NASA C-MAPSS FD001 files with GitHub mirror fallback."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((raw_dir / f).is_file() and (raw_dir / f).stat().st_size > 0 for f in FD001_FILES):
        return raw_dir

    # Attempt primary NASA zip archive first
    try:
        resp = requests.get(primary_zip_url, timeout=timeout)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            members = {Path(name).name: name for name in zf.namelist()}
            if all(fname in members for fname in FD001_FILES):
                for fname in FD001_FILES:
                    data = zf.read(members[fname])
                    tmp_path = raw_dir / f"{fname}.tmp"
                    tmp_path.write_bytes(data)
                    tmp_path.replace(raw_dir / fname)
                return raw_dir
    except Exception:
        pass

    # Fallback to direct raw FD001 files
    base_url = fallback_base_url.rstrip("/")
    for fname in FD001_FILES:
        url = f"{base_url}/{fname}"
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        if not resp.content:
            raise ValueError(f"Empty download from {url}")
        tmp_path = raw_dir / f"{fname}.tmp"
        tmp_path.write_bytes(resp.content)
        tmp_path.replace(raw_dir / fname)

    return raw_dir


def load_cmapss_fd001(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train_FD001.txt, test_FD001.txt, and RUL_FD001.txt with canonical column names."""
    for fname in FD001_FILES:
        fpath = raw_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing C-MAPSS FD001 file: {fpath}")

    train_df = pd.read_csv(
        raw_dir / "train_FD001.txt",
        sep=r"\s+",
        header=None,
        names=CMAPSS_COLUMNS,
    )
    test_df = pd.read_csv(
        raw_dir / "test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=CMAPSS_COLUMNS,
    )
    rul_df = pd.read_csv(
        raw_dir / "RUL_FD001.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"],
    )
    return train_df, test_df, rul_df


def run_cmapss_collection(
    config_path: Path | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Download, load, and summarize the NASA C-MAPSS FD001 dataset."""
    config = load_config(config_path)
    p2_cfg = config["phase2"]
    raw_dir = resolve_path(p2_cfg["raw_dir"])

    download_cmapss_fd001(
        raw_dir=raw_dir,
        primary_zip_url=p2_cfg["primary_zip_url"],
        fallback_base_url=p2_cfg["fallback_base_url"],
        force=force_download,
    )
    train_df, test_df, rul_df = load_cmapss_fd001(raw_dir)

    train_cycles = train_df.groupby("unit_id")["cycle"].max()
    test_cycles = test_df.groupby("unit_id")["cycle"].max()

    summary = {
        "dataset_name": p2_cfg["dataset_name"],
        "subset": p2_cfg["subset"],
        "columns": CMAPSS_COLUMNS,
        "train": {
            "shape": [int(train_df.shape[0]), int(train_df.shape[1])],
            "n_engines": int(train_df["unit_id"].nunique()),
            "missing_values": int(train_df.isna().sum().sum()),
            "min_engine_cycles": int(train_cycles.min()),
            "max_engine_cycles": int(train_cycles.max()),
            "mean_engine_cycles": round(float(train_cycles.mean()), 2),
        },
        "test": {
            "shape": [int(test_df.shape[0]), int(test_df.shape[1])],
            "n_engines": int(test_df["unit_id"].nunique()),
            "missing_values": int(test_df.isna().sum().sum()),
            "min_observed_cycles": int(test_cycles.min()),
            "max_observed_cycles": int(test_cycles.max()),
            "mean_observed_cycles": round(float(test_cycles.mean()), 2),
        },
        "rul_labels": {
            "shape": [int(rul_df.shape[0]), int(rul_df.shape[1])],
            "min_rul": int(rul_df["RUL"].min()),
            "max_rul": int(rul_df["RUL"].max()),
            "mean_rul": round(float(rul_df["RUL"].mean()), 2),
        },
    }

    results_dir = resolve_path(p2_cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "step2_cmapss_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"C-MAPSS FD001 Train Shape: {summary['train']['shape']} | Engines: {summary['train']['n_engines']}")
    print(f"C-MAPSS FD001 Test Shape: {summary['test']['shape']} | Engines: {summary['test']['n_engines']}")
    print(f"RUL Labels: {summary['rul_labels']}")
    print(f"Summary Saved To: {summary_path}")
    return summary


def main() -> None:
    """CLI entrypoint for Phase 2 Step 2."""
    parser = argparse.ArgumentParser(description="Download and inspect NASA C-MAPSS FD001.")
    parser.add_argument("--force", action="store_true", help="Force re-download of FD001 files.")
    args = parser.parse_args()
    run_cmapss_collection(force_download=args.force)


if __name__ == "__main__":
    main()
