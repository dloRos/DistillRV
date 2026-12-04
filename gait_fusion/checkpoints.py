"""Store model parameters and enrolled class centroids in safetensors files."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.torch_version import TorchVersion


_GLOBAL = {"radar", "silhouette"}
_BACKBONES = ("radar", "silhouette", "radar_local", "silhouette_local")
_TRAINING = set(_BACKBONES) | {"radar_attention", "silhouette_attention"}


def _validate_state(state: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
    if state.keys() != expected.keys():
        missing = sorted(expected.keys() - state.keys())
        extra = sorted(state.keys() - expected.keys())
        raise ValueError(
            f"Checkpoint tensor names differ. Missing {missing}. Unexpected {extra}."
        )
    for name, reference in expected.items():
        value = state[name]
        if not isinstance(value, Tensor) or value.layout != torch.strided:
            raise ValueError(f"Expected a dense tensor for {name}.")
        if value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(
                f"Expected {name} to have shape {tuple(reference.shape)} and dtype {reference.dtype}."
            )
        if value.is_floating_point() and not torch.isfinite(value).all().item():
            raise ValueError(f"Checkpoint tensor {name} contains a non-finite value.")


def _legacy_backbone_key(name: str) -> str:
    """Map an encoder tensor name to the older checkpoint layout."""
    if name.startswith("stem."):
        return "trunk." + name.removeprefix("stem.")
    _, stage, rest = name.split(".", 2)
    layer, parameter = rest.rsplit(".", 1)
    layers = {
        "conv1": "C1",
        "conv2": "C2",
        "norm1": "BN1",
        "norm2": "BN2",
        "shortcut.0": "shortcut",
        "shortcut.1": "BNshortcut",
    }
    return f"trunk.{4 + int(stage)}.{layers[layer]}.{parameter}"


def load_backbone(encoders: nn.ModuleDict, path: Path) -> None:
    """Initialize all four convolutional backbones from the Mini-ImageNet weights."""
    suffix = path.suffix.lower()
    if suffix == ".safetensors":
        state = load_file(str(path))
    elif suffix == ".tar":
        if TorchVersion(torch.__version__) < (2, 6, 0):
            raise RuntimeError(
                "Loading a .tar backbone checkpoint requires PyTorch 2.6 or newer. "
                "A .safetensors backbone also works with older versions."
            )
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("state") if isinstance(checkpoint, dict) else None
    else:
        raise ValueError("Use a .safetensors backbone or a PyTorch .tar backbone checkpoint.")
    if not isinstance(state, dict) or not all(isinstance(name, str) for name in state):
        raise ValueError("Expected a backbone state dictionary with tensor names as keys.")

    expected = encoders["radar"].state_dict()
    if any(name.startswith("trunk.") for name in state):
        aliases = {_legacy_backbone_key(name): name for name in expected}
        _validate_state(state, {old: expected[new] for old, new in aliases.items()})
        state = {new: state[old] for old, new in aliases.items()}
    else:
        _validate_state(state, expected)
    for name in _BACKBONES:
        encoders[name].load_state_dict(state)


def _validate_centroids(centroids: dict[str, Tensor], dtype: torch.dtype) -> None:
    if not centroids or any(not isinstance(name, str) or not name for name in centroids):
        raise ValueError("An enrolled checkpoint needs a centroid for each named identity.")
    reference = torch.empty(512, dtype=dtype)
    _validate_state(centroids, dict.fromkeys(centroids, reference))


def load_encoders(encoders: nn.ModuleDict, path: Path) -> dict[str, Tensor]:
    """Load the requested modules and return any saved identity centroids on the CPU."""
    requested = set(encoders)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        kind = (handle.metadata() or {}).get("distillrv")
        if kind == "source-v1":
            groups = _TRAINING
            if requested not in (_GLOBAL, _TRAINING):
                raise ValueError("Load the two global encoders or all six source modules.")
        elif kind in ("enrolled-v1", "enrolled-v2"):
            groups = (_GLOBAL if kind == "enrolled-v1" else _TRAINING) | {"centroid"}
            if requested != _GLOBAL:
                raise ValueError("Target training requires a source pretraining checkpoint.")
        else:
            raise ValueError("Expected a checkpoint from this DistillRV release.")

        state, centroids, found = {}, {}, set()
        for key in handle.keys():
            group, _, name = key.partition(".")
            if not name:
                raise ValueError(f"Invalid checkpoint tensor name {key!r}.")
            found.add(group)
            if group == "centroid":
                centroids[name] = handle.get_tensor(key)
            elif group in requested:
                state[key] = handle.get_tensor(key)
        if found != groups:
            raise ValueError(f"Expected checkpoint groups {sorted(groups)}, found {sorted(found)}.")
    if kind != "source-v1":
        _validate_centroids(centroids, next(encoders["radar"].parameters()).dtype)
    _validate_state(state, encoders.state_dict())
    encoders.load_state_dict(state)
    return centroids


def save_encoders(
    encoders: nn.ModuleDict, path: Path, centroids: Optional[dict[str, Tensor]] = None
) -> None:
    """Atomically save a source initialization or an enrolled inference model."""
    if centroids is None:
        if set(encoders) != _TRAINING:
            raise ValueError("Source checkpoints require all six training modules.")
        kind = "source-v1"
    else:
        if set(encoders) not in (_GLOBAL, _TRAINING):
            raise ValueError("An enrolled checkpoint needs the two global encoders or all six modules.")
        _validate_centroids(centroids, next(encoders["radar"].parameters()).dtype)
        kind = "enrolled-v2" if set(encoders) == _TRAINING else "enrolled-v1"
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: value.detach().cpu().contiguous() for name, value in encoders.state_dict().items()
    }
    for identity, center in (centroids or {}).items():
        state[f"centroid.{identity}"] = center.detach().cpu().contiguous().clone()
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        save_file(state, str(temporary_path), metadata={"distillrv": kind})
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
