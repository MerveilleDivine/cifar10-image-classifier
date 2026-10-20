import pytest

from src.checkpoints import validate_checkpoint_payload
from src.config import CHECKPOINT_FORMAT_VERSION, CIFAR10_CLASSES, MODEL_ARCHITECTURE


@pytest.fixture
def payload():
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "architecture": MODEL_ARCHITECTURE,
        "class_names": list(CIFAR10_CLASSES),
        "state_dict": {},
    }


def test_current_checkpoint_metadata_is_accepted(payload):
    assert validate_checkpoint_payload(payload) is payload


@pytest.mark.parametrize("invalid", [None, {}, {"weight": [1, 2]}])
def test_unversioned_weights_are_rejected(invalid):
    with pytest.raises(RuntimeError, match="metadata"):
        validate_checkpoint_payload(invalid)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("format_version", 999, "format"),
        ("architecture", "resnet50", "architecture"),
        ("class_names", list(reversed(CIFAR10_CLASSES)), "class order"),
        ("state_dict", [], "mapping"),
    ],
)
def test_incompatible_checkpoint_metadata_is_rejected(payload, key, value, message):
    payload[key] = value
    with pytest.raises(RuntimeError, match=message):
        validate_checkpoint_payload(payload)
