#!/usr/bin/env python
"""Physical sanity checks for a model on diamond-Si: lattice constant, bulk
modulus (Birch-Murnaghan fit) and unrelaxed-cell vacancy formation energy.

Run it on the pretrained model and on your fine-tuned model with the same
settings, then compare the two JSON files:

    python properties.py --label pretrained --out props_pretrained.json
    python properties.py --label finetuned --model-path results/si_mh1_ft.model --out props_ft.json

Only energy *differences* are used, so models with different energy references
(e.g. a model fine-tuned on absolute DFT energies) are directly comparable.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from ase.build import bulk
from ase.optimize import FIRE
from ase.units import GPa
from scipy.optimize import curve_fit

from common import load_calculator


def bm_energy(V, E0, V0, B0, B0p):
    """3rd-order Birch-Murnaghan E(V); B0 in eV/A^3."""
    eta = (V0 / V) ** (2.0 / 3.0)
    x = eta - 1.0
    return E0 + 9.0 * V0 * B0 / 16.0 * (x**3 * B0p + x**2 * (6.0 - 4.0 * eta))


def run_eos(calc, a_guess=5.43, window=0.02, npts=9):
    """E(V) on a 8-atom cubic cell scaled linearly by (1 +- window)."""
    base = bulk("Si", "diamond", a=a_guess, cubic=True)
    cell0 = np.array(base.get_cell())
    scales = np.linspace(1 - window, 1 + window, npts)
    V, E = [], []
    for s in scales:
        at = base.copy()
        at.set_cell(cell0 * s, scale_atoms=True)
        at.calc = calc
        V.append(at.get_volume())
        E.append(at.get_potential_energy())
    V, E = np.array(V), np.array(E)

    p0 = [E.min(), V[np.argmin(E)], 0.6, 4.0]
    (E0, V0, B0, B0p), _ = curve_fit(bm_energy, V, E, p0=p0, maxfev=20000)
    resid = (E - bm_energy(V, E0, V0, B0, B0p)) / len(base) * 1000  # meV/atom

    if not V.min() <= V0 <= V.max():
        print("  WARNING: fitted minimum lies outside the scanned volumes; widen --window.")
    if not 2.0 < B0p < 8.0:
        print(f"  WARNING: B0' = {B0p:.1f} is outside the usual 2-8 range; treat B0 with caution.")
    return {
        "a0_A": float(V0 ** (1 / 3)),
        "B0_GPa": float(B0 / GPa),
        "B0_prime": float(B0p),
        "max_fit_residual_meV_atom": float(np.abs(resid).max()),
        "window": window,
        "n_points": npts,
    }


def run_vacancy(calc, a0, n=3, fmax=1e-3, steps=500):
    """E_f = E(N-1 atoms, relaxed positions) - (N-1)/N * E(perfect N atoms), fixed cell."""
    perfect = bulk("Si", "diamond", a=a0, cubic=True) * (n, n, n)
    perfect.calc = calc
    e_bulk, N = perfect.get_potential_energy(), len(perfect)

    vac = perfect.copy()
    del vac[0]
    vac.calc = calc
    converged = FIRE(vac, logfile=None).run(fmax=fmax, steps=steps)
    if converged is False:
        print(f"  WARNING: FIRE did not reach fmax={fmax} in {steps} steps.")
    ef = vac.get_potential_energy() - (N - 1) * e_bulk / N
    return {"E_f_eV": float(ef), "supercell": f"{n}x{n}x{n}", "n_atoms_perfect": N, "fmax": fmax}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--label", default="model")
    p.add_argument("--model", default="mh-1", help="foundation model name")
    p.add_argument("--head", default=None)
    p.add_argument("--model-path", default=None, help="local .model file instead of a foundation model")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--window", type=float, default=0.02, help="EOS linear strain window")
    p.add_argument("--vac-size", type=int, default=3, help="n for the n x n x n conventional supercell")
    p.add_argument("--fmax", type=float, default=1e-3)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    calc = load_calculator(args.model, args.head, args.model_path, args.device, args.dtype)

    print(f"[{args.label}] EOS ...")
    eos = run_eos(calc, window=args.window)
    print(f"  a0 = {eos['a0_A']:.4f} A   B0 = {eos['B0_GPa']:.1f} GPa   B0' = {eos['B0_prime']:.1f}")

    print(f"[{args.label}] vacancy ({args.vac_size}x{args.vac_size}x{args.vac_size}) ...")
    vac = run_vacancy(calc, eos["a0_A"], n=args.vac_size, fmax=args.fmax)
    print(f"  E_f(vacancy) = {vac['E_f_eV']:.3f} eV")

    if args.out:
        out = {"label": args.label, "model": args.model_path or f"{args.model}/{args.head or 'omat_pbe'}",
               "dtype": args.dtype, "eos": eos, "vacancy": vac}
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
