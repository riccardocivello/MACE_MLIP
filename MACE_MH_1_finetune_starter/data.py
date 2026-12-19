#!/usr/bin/env python
"""Download the GAP-Si dataset and write train / valid / test .xyz files.

The dataset is fetched from its original source at run time (it is not
redistributed here). Frames are selected by `config_type` and atom count, then
split per config_type so every split sees the same mix of structure types.

Example:
    python data.py --max-total 500 --out-dir data
"""
from __future__ import annotations

import argparse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase.io import read, write

DATA_URL = (
    "https://raw.githubusercontent.com/libAtoms/silicon-testing-framework/"
    "master/models/GAP/gp_iter6_sparse9k.xml.xyz"
)


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        print(f"Using existing {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}\n  -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def split_counts(n: int, f_train: float, f_valid: float):
    """(n_train, n_valid, n_test) for a group of n frames. Tiny groups go to train."""
    if n < 3:
        return n, 0, 0
    n_train = max(1, round(f_train * n))
    n_valid = max(1, round(f_valid * n)) if n - n_train >= 2 else 0
    n_valid = min(n_valid, n - n_train)
    return n_train, n_valid, n - n_train - n_valid


def select_and_split(frames, types, max_atoms, max_total, f_train, f_valid, rng):
    by_type = defaultdict(list)
    for a in frames:
        ctype = a.info.get("config_type")
        if ctype in types and len(a) <= max_atoms:
            by_type[ctype].append(a)

    for t in types:
        if not by_type.get(t):
            print(f"WARNING: no '{t}' frames with <= {max_atoms} atoms; skipping it.")

    available = sum(len(v) for v in by_type.values())
    if available == 0:
        raise SystemExit(
            f"No frames matched config types {types} with <= {max_atoms} atoms."
        )
    # Cap the pool proportionally if it exceeds max_total
    scale = min(1.0, max_total / available)

    train, valid, test = [], [], []
    for ctype in types:
        group = by_type.get(ctype, [])
        if not group:
            continue
        perm = rng.permutation(len(group))
        n_keep = len(group) if scale >= 1.0 else max(1, round(len(group) * scale))
        kept = [group[i] for i in perm[:n_keep]]
        n_tr, n_va, n_te = split_counts(len(kept), f_train, f_valid)
        train += kept[:n_tr]
        valid += kept[n_tr : n_tr + n_va]
        test += kept[n_tr + n_va : n_tr + n_va + n_te]

    for split in (train, valid, test):  # mix config types within each split
        rng.shuffle(split)
    return train, valid, test


def summarize(name, frames):
    counts = Counter(a.info.get("config_type") for a in frames)
    print(f"{name:5s} ({len(frames):4d}): {dict(counts)}")


def check_keys(frames, energy_key, forces_key):
    a = frames[0]
    missing = []
    if energy_key not in a.info:
        missing.append(f"info['{energy_key}'] (have: {sorted(a.info)[:12]}...)")
    if forces_key not in a.arrays:
        missing.append(f"arrays['{forces_key}'] (have: {sorted(a.arrays)})")
    if missing:
        raise SystemExit("Reference keys not found: " + "; ".join(missing))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default=DATA_URL)
    p.add_argument("--out-dir", default="data")
    p.add_argument(
        "--types",
        nargs="+",
        default=["dia", "vacancy", "interstitial", "divacancy", "sp"],
        help="config_type values to keep",
    )
    p.add_argument("--max-atoms", type=int, default=64)
    p.add_argument("--max-total", type=int, default=500, help="cap on frames used")
    p.add_argument("--f-train", type=float, default=0.75)
    p.add_argument("--f-valid", type=float, default=0.125)
    p.add_argument("--energy-key", default="dft_energy")
    p.add_argument("--forces-key", default="dft_force")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = Path(args.out_dir)
    raw = download(args.url, out / "gp_iter6_sparse9k.xml.xyz")

    frames = read(raw, index=":")
    print("config_types in dataset:", Counter(a.info.get("config_type") for a in frames).most_common(15))
    check_keys(frames, args.energy_key, args.forces_key)

    rng = np.random.default_rng(args.seed)
    train, valid, test = select_and_split(
        frames, args.types, args.max_atoms, args.max_total, args.f_train, args.f_valid, rng
    )
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        write(out / f"si_{name}.xyz", split)
        summarize(name, split)
    print(f"Wrote si_train/valid/test.xyz to {out}/")


if __name__ == "__main__":
    main()
