from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    CIFAR10_CLASSES,
    OUTPUT_DIR,
    RANDOM_SEED,
    VALIDATION_SIZE,
)
from .data_loaders import get_cifar10_loaders
from .model import build_model, checkpoint_metadata, load_checkpoint
from .reproducibility import set_random_seed


@dataclass
class EvaluationResult:
    dataset: str
    sample_count: int
    accuracy: float
    weighted_f1: float
    class_names: list[str]
    classification_report: dict
    confusion_matrix: list[list[int]]


def evaluate_model(model, loader, class_names, device, dataset_name="dataset", print_details=True):
    model.eval()
    predictions, labels = [], []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            predictions.extend(outputs.argmax(1).cpu().tolist())
            labels.extend(targets.cpu().tolist())

    if not labels:
        raise ValueError("Evaluation loader did not provide any samples.")

    label_ids = list(range(len(class_names)))
    accuracy = accuracy_score(labels, predictions)
    weighted_f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
    report = classification_report(
        labels,
        predictions,
        labels=label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=label_ids)

    if print_details:
        print(f"Accuracy: {accuracy * 100:.2f}% | Weighted F1: {weighted_f1 * 100:.2f}%")
        print(
            classification_report(
                labels,
                predictions,
                labels=label_ids,
                target_names=class_names,
                zero_division=0,
            )
        )

    return EvaluationResult(
        dataset=dataset_name,
        sample_count=len(labels),
        accuracy=float(accuracy),
        weighted_f1=float(weighted_f1),
        class_names=list(class_names),
        classification_report=report,
        confusion_matrix=matrix.tolist(),
    )


def save_evaluation_artifacts(result: EvaluationResult, output_dir, stem: str):
    """Save metrics JSON, confusion matrix CSV, and a rendered matrix image."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    metrics_path = destination / f"{stem}_metrics.json"
    metrics_path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")

    csv_path = destination / f"{stem}_confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual / predicted", *result.class_names])
        for class_name, row in zip(result.class_names, result.confusion_matrix):
            writer.writerow([class_name, *row])

    image_path = destination / f"{stem}_confusion_matrix.png"
    figure, axis = plt.subplots(figsize=(9, 9))
    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(result.confusion_matrix),
        display_labels=result.class_names,
    )
    display.plot(ax=axis, cmap="Greys", colorbar=False, xticks_rotation=45)
    axis.set_title(f"{result.dataset} confusion matrix")
    figure.tight_layout()
    figure.savefig(image_path, dpi=160)
    plt.close(figure)
    return metrics_path, csv_path, image_path


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be greater than 0.")
    return number


def main():
    parser = argparse.ArgumentParser(description="Evaluate the CIFAR-10 image classifier.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH), help="Path to trained model checkpoint.")
    parser.add_argument("--batch-size", type=_positive_int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--validation-size", type=_positive_int, default=VALIDATION_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR / "evaluation"))
    args = parser.parse_args()

    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if args.seed < 0:
        parser.error("--seed cannot be negative.")

    set_random_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, dip_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        validation_size=args.validation_size,
        seed=args.seed,
    )

    model = build_model(pretrained=False, freeze_backbone=False)
    model = load_checkpoint(model, checkpoint_path=args.checkpoint, map_location=device)
    model.to(device)

    print("\n===== Evaluation on Original Test Set =====")
    original_result = evaluate_model(
        model,
        test_loader,
        CIFAR10_CLASSES,
        device,
        dataset_name="CIFAR-10 original test set",
    )

    print("\n===== Evaluation on DIP Test Set =====")
    dip_result = evaluate_model(
        model,
        dip_loader,
        CIFAR10_CLASSES,
        device,
        dataset_name="CIFAR-10 DIP test set",
    )

    output_dir = Path(args.output_dir)
    save_evaluation_artifacts(original_result, output_dir, "original")
    save_evaluation_artifacts(dip_result, output_dir, "dip")
    metadata_path = output_dir / "checkpoint_metadata.json"
    metadata_path.write_text(
        json.dumps(checkpoint_metadata(args.checkpoint), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Saved evaluation artifacts to {output_dir}")


if __name__ == "__main__":
    main()
