from __future__ import annotations

import argparse

import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms

from .config import CHECKPOINT_PATH, CIFAR10_CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from .model import build_inference_model, checkpoint_metadata
from .preprocessing import prepare_image


def build_infer_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _classify(model, image, infer_transform, device):
    tensor = infer_transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = F.softmax(model(tensor)[0], dim=0)
    top_probabilities, top_indices = torch.topk(probabilities, 3)
    return {
        CIFAR10_CLASSES[index]: float(top_probabilities[position].cpu())
        for position, index in enumerate(top_indices.cpu().tolist())
    }


def create_predict_fn(checkpoint_path=CHECKPOINT_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_inference_model(checkpoint_path=checkpoint_path, device=device)
    infer_transform = build_infer_transform()

    def predict(image):
        if image is None:
            raise gr.Error("Please upload an image first.")

        raw_predictions = _classify(model, prepare_image(image), infer_transform, device)
        dip_predictions = _classify(model, prepare_image(image, apply_dip=True), infer_transform, device)
        return raw_predictions, dip_predictions

    return predict


def build_interface(checkpoint_path=CHECKPOINT_PATH):
    description = (
        "Compare the same ResNet-50 checkpoint on the uploaded image and on the optional "
        "digital image-processing path. CIFAR-10 contains only ten 32x32 classes."
    )
    try:
        predict = create_predict_fn(checkpoint_path=checkpoint_path)
        metadata = checkpoint_metadata(checkpoint_path)
        best_accuracy = metadata.get("best_validation_accuracy")
        if best_accuracy is not None:
            description += f" Checkpoint validation accuracy: {best_accuracy * 100:.2f}%."
    except (FileNotFoundError, RuntimeError) as error:
        message = str(error)

        def predict_missing_checkpoint(image):
            del image
            raise gr.Error(message)

        predict = predict_missing_checkpoint

    return gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil", label="Upload an image"),
        outputs=[
            gr.Label(num_top_classes=3, label="Original image predictions"),
            gr.Label(num_top_classes=3, label="DIP image predictions"),
        ],
        title="CIFAR-10 Classifier: Original vs DIP",
        description=description,
    )


def launch_app(checkpoint_path=CHECKPOINT_PATH, share=False):
    build_interface(checkpoint_path=checkpoint_path).launch(share=share)


def main():
    parser = argparse.ArgumentParser(description="Launch the Gradio inference app.")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--share", action="store_true", help="Create a public Gradio sharing link.")
    args = parser.parse_args()
    launch_app(checkpoint_path=args.checkpoint, share=args.share)


if __name__ == "__main__":
    main()
