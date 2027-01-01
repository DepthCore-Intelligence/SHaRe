"""Public checkpoint format regressions with tiny synthetic CPU models."""
import json

import pytest
import torch
from safetensors.torch import save_file

from share.checkpoint import load_share_checkpoint, normalize_config, read_share_checkpoint, DEFAULT_HF_FILENAME


class TinySystem(torch.nn.Module):
    def __init__(self, dino=None, quality_gate=None):
        super().__init__()
        self.head = torch.nn.Linear(2, 2)
        self.head.use_right_surface_feat = True
        self.head.mono_depth_override = False
        self.dino = dino if dino is not None else torch.nn.Linear(2, 2)
        self.quality_gate = quality_gate if quality_gate is not None else torch.nn.Linear(2, 2)


def write_checkpoint(path, *, config=None, metadata=True):
    cfg = config or {"model_name": "share", "stereo_backend": "none", "img_h": 48}
    source = TinySystem()
    tensors = {}
    for prefix, module in (("head", source.head), ("dino", source.dino), ("quality_gate", source.quality_gate)):
        tensors.update({f"{prefix}.{key}": value.detach().contiguous() for key, value in module.state_dict().items()})
    save_file(tensors, str(path), metadata={"format": "pt", **({"config": json.dumps(cfg)} if metadata else {})})
    return source, cfg


def test_standalone_and_directory_loading_match_legacy_weights(tmp_path):
    file = tmp_path / "model.safetensors"
    source, cfg = write_checkpoint(file)
    parsed = read_share_checkpoint(file)
    assert parsed["config"]["img_h"] == 48
    assert "version" not in parsed["config"]
    assert DEFAULT_HF_FILENAME == "dense/model.safetensors"
    target = TinySystem()
    info = load_share_checkpoint(target, file)
    assert info["quality_gate_loaded"] and info["dino_loaded_keys"] == 2
    for key, value in source.state_dict().items():
        assert torch.equal(value, target.state_dict()[key])
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert read_share_checkpoint(tmp_path)["config"] == parsed["config"]
    legacy = tmp_path / "legacy.pt"
    torch.save(parsed, legacy)
    legacy_target = TinySystem()
    load_share_checkpoint(legacy_target, legacy)
    for key, value in source.state_dict().items():
        assert torch.equal(value, legacy_target.state_dict()[key])


def test_sibling_config_and_config_errors(tmp_path):
    file = tmp_path / "model.safetensors"
    _, cfg = write_checkpoint(file, metadata=False)
    with pytest.raises(ValueError, match="No SHaRe config"):
        read_share_checkpoint(file)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert read_share_checkpoint(file)["config"]["img_h"] == 48
    write_checkpoint(file)
    (tmp_path / "config.json").write_text(json.dumps({**cfg, "img_h": 49}))
    with pytest.raises(ValueError, match="disagrees"):
        read_share_checkpoint(file)


def test_unknown_tensor_prefix_and_legacy_version(tmp_path):
    file = tmp_path / "model.safetensors"
    save_file({"other.weight": torch.ones(2)}, str(file), metadata={"config": "{}", "format": "pt"})
    with pytest.raises(ValueError, match="Unexpected safetensors tensor key"):
        read_share_checkpoint(file)
    assert "version" not in normalize_config({"version": "old"})


def test_runner_loads_standalone_safetensors(tmp_path, monkeypatch):
    import share.runner as module

    file = tmp_path / "model.safetensors"
    source, _ = write_checkpoint(file)
    monkeypatch.setattr(module, "SharedDINOv3DualView", lambda **kwargs: torch.nn.Linear(2, 2))
    monkeypatch.setattr(module, "ImageQualityGate", lambda: torch.nn.Linear(2, 2))
    monkeypatch.setattr(module, "build_share_from_config", lambda cfg, mano_dir, dino_extractor, quality_gate: TinySystem(dino_extractor, quality_gate))
    runner = module.SHaReRunner(file, device="cpu", stereo_backend="none")
    assert runner.cfg["img_h"] == 48 and "version" not in runner.cfg
    for key, value in source.state_dict().items():
        assert torch.equal(value, runner.system.state_dict()[key])
