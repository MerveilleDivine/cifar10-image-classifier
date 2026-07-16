from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from .config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    CIFAR10_CLASSES,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    NUM_EPOCHS,
    OUTPUT_DIR,
    RANDOM_SEED,
    VALIDATION_SIZE,
    WEIGHT_DECAY,
)
from .data_loaders import get_cifar10_loaders
from .evaluate import evaluate_model, save_evaluation_artifacts
from .model import build_model, load_checkpoint, save_checkpoint
from .reproducibility import set_random_seed


def plot_metrics(history, output_dir):
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["validation_loss"], label="Validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(history["train_accuracy"], label="Train")
    axes[1].plot(history["validation_accuracy"], label="Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    figure.tight_layout()
    output_path = destination / "training_curves.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def train(args):
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed, deterministic=args.deterministic)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, validation_loader, test_loader, dip_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        validation_size=args.validation_size,
        seed=args.seed,
    )

    model = build_model(pretrained=True, freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    training_config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "validation_size": args.validation_size,
        "seed": args.seed,
        "deterministic": args.deterministic,
    }

    best_accuracy = -1.0
    history = {
        "train_loss": [],
        "validation_loss": [],
        "train_accuracy": [],
        "validation_accuracy": [],
    }

    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        model.train()
        running_loss, running_correct = 0.0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()

        scheduler.step()
        train_loss = running_loss / len(train_loader.dataset)
        train_accuracy = running_correct / len(train_loader.dataset)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy * 100:.2f}%")

        model.eval()
        validation_loss, validation_correct = 0.0, 0
        with torch.inference_mode():
            for images, labels in validation_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                validation_loss += loss.item() * images.size(0)
                validation_correct += (outputs.argmax(1) == labels).sum().item()

        validation_loss /= len(validation_loader.dataset)
        validation_accuracy = validation_correct / len(validation_loader.dataset)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)
        print(
            f"Validation Loss: {validation_loss:.4f}, "
            f"Validation Accuracy: {validation_accuracy * 100:.2f}%"
        )

        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            save_checkpoint(
                model,
                checkpoint_path,
                epoch=epoch,
                best_validation_accuracy=best_accuracy,
                training_config=training_config,
            )
            print(f"Saved best model with validation accuracy {best_accuracy * 100:.2f}%")

    history_path = output_dir / "training_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    if args.plot:
        plot_metrics(history, output_dir)

    print("\nLoading best checkpoint for final evaluation...")
    model = load_checkpoint(model, checkpoint_path=checkpoint_path, map_location=device)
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

    evaluation_dir = output_dir / "evaluation"
    save_evaluation_artifacts(original_result, evaluation_dir, "original")
    save_evaluation_artifacts(dip_result, evaluation_dir, "dip")
    print(f"Saved training and evaluation artifacts to {output_dir}")


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be greater than 0.")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be greater than 0.")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train a ResNet-50 CIFAR-10 classifier.")
    parser.add_argument("--epochs", type=_positive_int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=_positive_int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=_positive_float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTHING)
    parser.add_argument("--validation-size", type=_positive_int, default=VALIDATION_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR / "training"))
    parser.add_argument("--plot", action="store_true", help="Save training curves as a PNG artifact.")
    args = parser.parse_args()

    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if args.weight_decay < 0:
        parser.error("--weight-decay cannot be negative.")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing must be in the range [0, 1).")
    if args.seed < 0:
        parser.error("--seed cannot be negative.")
    train(args)


if __name__ == "__main__":
    main()
