"""Atomic, checksum-verified TiledKNN bank checkpoints for resumable Modal jobs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from inspector.utils.hashing import hash_file


def save_fitted_bank(model, directory: Path, *, provenance: dict) -> None:
    state = model.state_dict()
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {f"{kind}_{i}": array for kind in ("banks", "means", "norms")
              for i, array in enumerate(state[kind])}
    temporary = directory / f"bank.{os.getpid()}.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(directory / "bank.npz")
    meta = {"schema": 1, "hparams": state["hparams"], "transform": state["transform"],
            "stats": state["stats"], "provenance": provenance,
            "bank_sha256": hash_file(directory / "bank.npz")}
    temporary = directory / f"meta.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    temporary.replace(directory / "meta.json")


def restore_fitted_bank(model, directory: Path, *, expected_provenance: dict):
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta.get("schema") != 1 or meta.get("provenance") != expected_provenance:
        raise ValueError("bank checkpoint provenance mismatch")
    if hash_file(directory / "bank.npz") != meta["bank_sha256"]:
        raise ValueError("bank checkpoint checksum mismatch")
    count = len(meta["hparams"]["layers"])
    with np.load(directory / "bank.npz", allow_pickle=False) as bundle:
        state = {kind: [bundle[f"{kind}_{i}"].copy() for i in range(count)]
                 for kind in ("banks", "means", "norms")}
    state.update({key: meta[key] for key in ("hparams", "transform", "stats")})
    return model.load_state_dict(state)
