from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
from torchvision import models

from .config import (
    CHECKPOINT_FORMAT_VERSION,
    CHECKPOINT_PATH,
    CIFAR10_CLASSES,
    MODEL_ARCHITECTURE,
    NUM_CLASSES,
)


def _adapt_resnet_for_cifar(model: nn.Module, pretrained: bool) -> None:
    """Preserve more spatial detail from 32x32 CIFAR images."""
    original_weights = model.conv1.weight.detach().clone() if pretrained else None
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    if original_weights is not None:
        with torch.no_grad():
            model.conv1.weight.copy_(original_weights[:, :, 2:5, 2:5])
    model.maxpool = nn.Identity()


def build_model(num_classes=NUM_CLASSES, pretrained=True, freeze_backbone=True):
    weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet50(weights=weights)
    _adapt_resnet_for_cifar(model, pretrained=pretrained)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if freeze_backbone:
        trainable_prefixes = ("conv1", "bn1", "layer3", "layer4", "fc")
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(trainable_prefixes)

    return model


def save_checkpoint(
    model,
    checkpoint_path=CHECKPOINT_PATH,
    *,
    epoch: int,
    best_validation_accuracy: float,
    training_config: Mapping[str, Any],
    class_names=None,
):
    """Save model weights with enough metadata to reproduce and validate them."""
    checkpoint = Path(checkpoint_path)
    if class_names is None:
        class_names = CIFAR10_CLASSES
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": MODEL_ARCHITECTURE,
        "epoch": int(epoch),
        "best_validation_accuracy": float(best_validation_accuracy),
        "class_names": list(class_names),
        "training_config": dict(training_config),
        "state_dict": model.state_dict(),
    }
    torch.save(payload, str(checkpoint))
    return checkpoint


def _load_payload(checkpoint: Path, map_location):
    try:
        return torch.load(str(checkpoint), map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(str(checkpoint), map_location=map_location)


def checkpoint_metadata(checkpoint_path=CHECKPOINT_PATH, map_location="cpu") -> dict[str, Any]:
    """Read checkpoint metadata without returning its state dictionary."""
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint}.")
    payload = _load_payload(checkpoint, map_location=map_location)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        return {"format_version": 1, "architecture": "legacy-resnet50-cifar10"}
    return {key: value for key, value in payload.items() if key != "state_dict"}


def load_checkpoint(model, checkpoint_path=CHECKPOINT_PATH, map_location="cpu"):
    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint}. Train the model first with `python -m src.train` "
            "or place a compatible checkpoint in the models/ directory."
        )

    payload = _load_payload(checkpoint, map_location=map_location)
    if isinstance(payload, dict) and "state_dict" in payload:
        architecture = payload.get("architecture")
        if architecture != MODEL_ARCHITECTURE:
            raise RuntimeError(
                f"Checkpoint architecture '{architecture}' is incompatible with '{MODEL_ARCHITECTURE}'. "
                "Train a new checkpoint with the current pipeline."
            )
        state_dict = payload["state_dict"]
    else:
        state_dict = payload

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as error:
        raise RuntimeError(
            f"Checkpoint at {checkpoint} is incompatible with {MODEL_ARCHITECTURE}. "
            "Train a new checkpoint with the current pipeline."
        ) from error
    return model


def build_inference_model(checkpoint_path=CHECKPOINT_PATH, device="cpu"):
    model = build_model(pretrained=False, freeze_backbone=False)
    model = load_checkpoint(model, checkpoint_path=checkpoint_path, map_location=device)
    model.to(device)
    model.eval()
    return model
