"""Checks for loading learned models for post-training evaluation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import eval_hyst  # noqa: E402


@pytest.mark.parametrize("saved_dtype", [torch.float32, torch.float64])
def test_load_run_preserves_checkpoint_parameters(tmp_path, monkeypatch, saved_dtype):
    train = {
        "u": np.array([[[0.0], [1.0], [2.0]]]),
        "y": np.array([[[1.0], [2.0], [3.0]]]),
    }
    monkeypatch.setattr(eval_hyst, "load_dataset", lambda *_: ({}, {"train": train}))
    args = {"data": "unused", "model": "phhyst", "model_kw": "{}", "n_x": 2, "n_lag": 3}
    (tmp_path / "result.json").write_text(json.dumps({"args": args}))
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(saved_dtype)
        model = eval_hyst.MODELS["phhyst"](1, 1)
        encoder = eval_hyst.Encoder(1, 1, model.n_x, 3)
        with torch.no_grad():
            next(model.parameters()).fill_(0.12345678901234566)
            next(encoder.parameters()).fill_(0.23456789012345677)
        checkpoint = {"model": model.state_dict(), "enc": encoder.state_dict()}
        torch.save(checkpoint, tmp_path / "best.pt")

        torch.set_default_dtype(torch.float32)
        _, _, _, _, loaded_model, loaded_encoder = eval_hyst.load_run(tmp_path)
        for name, component in (("model", loaded_model), ("enc", loaded_encoder)):
            for key, value in component.state_dict().items():
                assert torch.equal(value, checkpoint[name][key].to(value.dtype)), f"{name}.{key} changed"
    finally:
        torch.set_default_dtype(original_dtype)
