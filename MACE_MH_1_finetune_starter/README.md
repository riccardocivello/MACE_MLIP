# MACE-MH-1 fine-tuning starter (silicon)

A small, hackable routine for **quick fine-tuning trials** of the
[MACE-MH-1](https://github.com/ACEsuit/mace-foundations) foundation model on a
public silicon dataset. It is meant as a starting point to copy and adapt, not
as a recommended or optimised fine-tuning recipe. All hyperparameters are
placeholders chosen to run fast.

The pipeline is four independent scripts:

| Script | What it does |
|---|---|
| `data.py` | Downloads the GAP-Si dataset from its source, selects small cells by `config_type`, writes stratified `train / valid / test` `.xyz` files |
| `finetune.py` | Wraps `mace_run_train` (MH-1, head `omat_pbe`), logs to `logs/`, reports where the fine-tuned `.model` was saved |
| `evaluate.py` | Energy/force errors of any model (pretrained or fine-tuned) on a labelled `.xyz` file, overall and per `config_type` |
| `properties.py` | Lattice constant, bulk modulus (Birch-Murnaghan) and vacancy formation energy for any model, saved as JSON |

`common.py` holds the shared model-loading helper.

## Install

```bash
pip install -r requirements.txt
```

A GPU is optional; scripts auto-select `cuda` if available. For reproducibility,
record your versions (`pip freeze | grep -iE "mace|ase|torch"`) alongside any
results you produce.

## Quick start

```bash
python data.py                                   # -> data/si_{train,valid,test}.xyz
python evaluate.py --out eval_pretrained.json    # baseline: pretrained MH-1 on the test split
python finetune.py --name si_trial               # short fine-tune (see --help)
python evaluate.py --model-path results/si_trial.model --out eval_ft.json
python properties.py --label pretrained --out props_pretrained.json
python properties.py --label finetuned --model-path results/si_trial.model --out props_ft.json
```

Use `python finetune.py --dry-run` to inspect the exact `mace_run_train` command.
Unknown options are passed straight through to `mace_run_train`
(e.g. `python finetune.py --ema --ema_decay=0.99`).

## What to change first

- **Data:** `--types`, `--max-atoms`, `--max-total` in `data.py`; or bypass it and
  point `finetune.py --train-file/--valid-file/--test-file` at your own files
  (set `--energy-key` / `--forces-key` to match your labels).
- **Training:** `--lr`, `--max-epochs`, `--batch-size`, loss weights, `--dtype`,
  and `--multiheads-finetuning` (off by default).
- **Checks:** `properties.py` only knows diamond-Si; adapt `run_eos` / `run_vacancy`
  for other systems.

## Known limitations

- Tiny training sets and short runs: good for checking that a pipeline works,
  not for drawing conclusions about model quality.
- Splits are random per `config_type`; correlated frames (e.g. from the same
  trajectory) can end up in both train and test and make errors look optimistic.
- Reference energies are absolute DFT total energies, so a fine-tuned model
  outputs energies on that scale, which differs from the foundation model's
  isolated-atom reference. Compare energy *differences* (as `properties.py`
  does) or use `evaluate.py`'s offset-removed column.
- Fine-tuning a foundation model on a narrow dataset can degrade properties that
  the data does not cover (e.g. elastic response). Check with `properties.py`
  rather than relying on training-set error alone.

## Data, models and citations

The dataset is downloaded at run time from
[libAtoms/silicon-testing-framework](https://github.com/libAtoms/silicon-testing-framework)
and is not included in this repository. Check its terms before redistributing it.
If you use this, please cite the original works:

- A. P. Bartók, J. Kermode, N. Bernstein, G. Csányi, *Machine learning a
  general-purpose interatomic potential for silicon*, Phys. Rev. X **8**, 041048 (2018).
- MACE and the MACE foundation models: see the
  [MACE](https://github.com/ACEsuit/mace) and
  [mace-foundations](https://github.com/ACEsuit/mace-foundations) repositories
  for the current references, including the one for MH-1, and their license terms.
