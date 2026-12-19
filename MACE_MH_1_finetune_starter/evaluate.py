#!/usr/bin/env python
"""Energy / force errors of a model on a labelled .xyz file (e.g. the test split).

Works for a pretrained foundation model or a local fine-tuned .model file, so
you can run it before and after fine-tuning on the same data.

    python evaluate.py --test-file data/si_test.xyz                    # pretrained MH-1
    python evaluate.py --test-file data/si_test.xyz --model-path results/si_mh1_ft.model

Note on energies: the reference energies in this dataset are absolute DFT total
energies, while a foundation model's energies are referenced to isolated atoms.
Their raw difference is therefore a large constant per atom. We report the raw
RMSE and also the RMSE after removing that constant offset (the latter is the
meaningful number for a pretrained model; for a model fine-tuned on these
labels the two should be close).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from ase.io import read

from common import load_calculator


def predict(calc, frames, energy_key, forces_key):
    rows = []
    for atoms in frames:
        ref_e = atoms.info[energy_key] / len(atoms)
        ref_f = np.asarray(atoms.arrays[forces_key])
        atoms.calc = calc
        rows.append(
            dict(
                ctype=atoms.info.get("config_type", "unknown"),
                de=atoms.get_potential_energy() / len(atoms) - ref_e,  # eV/atom
                df=(atoms.get_forces() - ref_f).ravel(),
                fref=ref_f.ravel(),
            )
        )
    return rows


def metrics(rows, offset):
    de = np.array([r["de"] for r in rows])
    df = np.concatenate([r["df"] for r in rows])
    fref = np.concatenate([r["fref"] for r in rows])
    return {
        "n_frames": len(rows),
        "rmse_E_raw_meV_atom": float(np.sqrt(np.mean(de**2)) * 1000),
        "rmse_E_offset_removed_meV_atom": float(np.sqrt(np.mean((de - offset) ** 2)) * 1000),
        "rmse_F_meV_A": float(np.sqrt(np.mean(df**2)) * 1000),
        "rel_F_percent": float(100 * np.sqrt(np.sum(df**2) / np.sum(fref**2))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--test-file", default="data/si_test.xyz")
    p.add_argument("--energy-key", default="dft_energy")
    p.add_argument("--forces-key", default="dft_force")
    p.add_argument("--model", default="mh-1", help="foundation model name")
    p.add_argument("--head", default=None, help="head (default omat_pbe for foundation models)")
    p.add_argument("--model-path", default=None, help="local .model file instead of a foundation model")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--out", default=None, help="optional JSON output path")
    args = p.parse_args()

    calc = load_calculator(args.model, args.head, args.model_path, args.device, args.dtype)
    frames = read(args.test_file, index=":")
    rows = predict(calc, frames, args.energy_key, args.forces_key)
    offset = float(np.mean([r["de"] for r in rows]))  # eV/atom

    groups = defaultdict(list)
    for r in rows:
        groups[r["ctype"]].append(r)

    result = {"energy_offset_eV_per_atom": offset, "all": metrics(rows, offset)}
    result["by_config_type"] = {k: metrics(v, offset) for k, v in sorted(groups.items())}

    print(f"Constant energy offset (pred - ref): {offset:.4f} eV/atom\n")
    hdr = f"{'subset':<14}{'N':>5}{'E raw':>12}{'E (no offset)':>15}{'F meV/A':>10}{'F rel %':>9}"
    print(hdr + "\n" + "-" * len(hdr))
    for name, m in [("all", result["all"])] + list(result["by_config_type"].items()):
        print(
            f"{name:<14}{m['n_frames']:>5}{m['rmse_E_raw_meV_atom']:>12.1f}"
            f"{m['rmse_E_offset_removed_meV_atom']:>15.2f}{m['rmse_F_meV_A']:>10.1f}{m['rel_F_percent']:>9.2f}"
        )
    print("\nE columns are RMSE in meV/atom.")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
