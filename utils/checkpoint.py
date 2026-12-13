from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import torch
from loguru import logger


def read_checkpoint(path, map_location="cpu"):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    return torch.load(str(path), map_location=map_location, weights_only=True)


def extract_state_dict(checkpoint):
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a state_dict or checkpoint mapping")
    for name in ("state_dict", "model_state_dict", "model"):
        if name in checkpoint and isinstance(checkpoint[name], Mapping):
            checkpoint = checkpoint[name]
            break
    if not checkpoint or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in checkpoint.items()):
        raise ValueError("Checkpoint does not contain a tensor state_dict")
    result = OrderedDict()
    for key, value in checkpoint.items():
        while key.startswith("module."):
            key = key[len("module."):]
        if key in result:
            raise ValueError(f"Duplicate checkpoint key after prefix normalization: {key}")
        result[key] = value
    metadata = getattr(checkpoint, "_metadata", None)
    if metadata is not None:
        result._metadata = OrderedDict()
        for key, value in metadata.items():
            if key == "module":
                key = ""
            elif key.startswith("module."):
                key = key[len("module."):]
            result._metadata[key] = value
    return result


def load_model_state(model, checkpoint, strict=True):
    target = model.module if isinstance(model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)) else model
    state = extract_state_dict(checkpoint)
    expected = target.state_dict()
    common = expected.keys() & state.keys()
    if not common:
        raise RuntimeError("No checkpoint keys match the model")
    incompatible = [k for k in common if expected[k].shape != state[k].shape]
    if incompatible:
        raise RuntimeError(f"Checkpoint tensor shape mismatch: {incompatible}")
    missing = expected.keys() - state.keys()
    unexpected = state.keys() - expected.keys()
    if strict and (missing or unexpected):
        raise RuntimeError(f"Checkpoint keys mismatch; missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    report = target.load_state_dict(state, strict=strict)
    if report.missing_keys or report.unexpected_keys:
        logger.warning(f"Missing keys: {report.missing_keys}; unexpected keys: {report.unexpected_keys}")
    logger.info(f"Loaded {len(common)}/{len(expected)} model state entries (strict={strict})")
    return report
