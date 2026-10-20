"""Validate checkpoint provenance before interpreting its model outputs."""

from collections.abc import Mapping

from .config import CHECKPOINT_FORMAT_VERSION, CIFAR10_CLASSES, MODEL_ARCHITECTURE


def validate_checkpoint_payload(payload):
    """Reject weights whose architecture or output labels cannot be verified."""
    if not isinstance(payload, Mapping) or "state_dict" not in payload:
        raise RuntimeError("Checkpoint metadata is missing. Train a checkpoint with the current pipeline.")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError("Unsupported checkpoint format. Train a checkpoint with the current pipeline.")
    if payload.get("architecture") != MODEL_ARCHITECTURE:
        raise RuntimeError(f"Checkpoint architecture is incompatible with {MODEL_ARCHITECTURE}.")
    if payload.get("class_names") != CIFAR10_CLASSES:
        raise RuntimeError("Checkpoint class order does not match CIFAR-10. Predictions would be mislabeled.")
    if not isinstance(payload["state_dict"], Mapping):
        raise RuntimeError("Checkpoint state_dict must be a mapping of model weights.")
    return payload
