#!/usr/bin/env python
"""Thin wrapper around `mace_run_train` for quick fine-tuning trials.

It builds the command line, streams the output to the terminal and to a log
file, and tells you where the resulting .model file ended up. Any option this
script does not know is passed straight through to mace_run_train, e.g.

    python finetune.py --name si_trial --max-epochs 5 --ema --ema_decay=0.99

Use --dry-run to print the command without running it.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import default_device


def build_command(a: argparse.Namespace, extra: list[str]) -> list[str]:
    cmd = [
        "mace_run_train",
        f"--name={a.name}",
        f"--foundation_model={a.foundation_model}",
        f"--multiheads_finetuning={a.multiheads_finetuning}",
        f"--train_file={a.train_file}",
        f"--valid_file={a.valid_file}",
        f"--energy_key={a.energy_key}",
        f"--forces_key={a.forces_key}",
        f"--E0s={a.e0s}",
        f"--energy_weight={a.energy_weight}",
        f"--forces_weight={a.forces_weight}",
        f"--lr={a.lr}",
        f"--batch_size={a.batch_size}",
        f"--max_num_epochs={a.max_epochs}",
        f"--device={a.device or default_device()}",
        f"--default_dtype={a.dtype}",
        f"--seed={a.seed}",
    ]
    if a.foundation_head:
        cmd.append(f"--foundation_head={a.foundation_head}")
    if a.test_file:
        cmd.append(f"--test_file={a.test_file}")
    if a.save_cpu:
        cmd.append("--save_cpu")
    return cmd + extra


def find_model(name: str):
    for d in ("results", ".", "models", "checkpoints"):
        p = Path(d) / f"{name}.model"
        if p.exists():
            return p
    hits = sorted(Path(".").rglob(f"{name}*.model"))
    return hits[-1] if hits else None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="si_mh1_ft")
    p.add_argument("--foundation-model", default="mh-1")
    p.add_argument("--foundation-head", default="omat_pbe")
    p.add_argument(
        "--multiheads-finetuning",
        action="store_true",
        help="enable multihead (replay) fine-tuning; off by default",
    )
    p.add_argument("--train-file", default="data/si_train.xyz")
    p.add_argument("--valid-file", default="data/si_valid.xyz")
    p.add_argument("--test-file", default="data/si_test.xyz")
    p.add_argument("--energy-key", default="dft_energy")
    p.add_argument("--forces-key", default="dft_force")
    p.add_argument("--e0s", default="average", help="'average' or a dict string")
    p.add_argument("--energy-weight", type=float, default=10.0)
    p.add_argument("--forces-weight", type=float, default=100.0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=30)
    p.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    p.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--save-cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save the final model so it loads on CPU-only machines",
    )
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--dry-run", action="store_true")
    args, extra = p.parse_known_args()

    cmd = build_command(args, extra)
    print("Command:\n  " + " \\\n  ".join(cmd) + "\n")
    if args.dry_run:
        return 0

    Path(args.log_dir).mkdir(exist_ok=True)
    log_path = Path(args.log_dir) / f"{args.name}.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        proc.wait()

    print(f"\nmace_run_train exited with code {proc.returncode}  (log: {log_path})")
    if proc.returncode == 0:
        model = find_model(args.name)
        print(f"Fine-tuned model: {model}" if model else "Could not locate the .model file.")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
