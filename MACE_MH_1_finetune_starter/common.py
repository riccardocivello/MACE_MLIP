"""Helpers shared by the scripts in this repo."""
from __future__ import annotations

from typing import Optional


def default_device() -> str:
    """'cuda' if a GPU is visible, otherwise 'cpu'."""
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_calculator(
    model: str = "mh-1",
    head: Optional[str] = None,
    model_path: Optional[str] = None,
    device: Optional[str] = None,
    dtype: str = "float64",
):
    """Return an ASE calculator.

    model_path given -> load that local .model file (e.g. a fine-tuned model).
                        `head` is only passed on if you set it (multihead models).
    otherwise        -> load a pretrained foundation model through mace_mp
                        (head defaults to 'omat_pbe').

    `dtype` should match the precision used for training when loading a local model.
    """
    device = device or default_device()
    if model_path:
        from mace.calculators import MACECalculator

        kwargs = {"head": head} if head else {}
        return MACECalculator(
            model_paths=model_path, device=device, default_dtype=dtype, **kwargs
        )

    from mace.calculators import mace_mp

    return mace_mp(
        model=model, head=head or "omat_pbe", device=device, default_dtype=dtype
    )
