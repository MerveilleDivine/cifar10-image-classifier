<p align="center">
  <img src="./assets/readme-banner.svg" width="100%" alt="CIFAR-10 Image Classifier" />
</p>

<p align="center">
  <a href="https://github.com/MerveilleDivine/cifar10-image-classifier/actions/workflows/python-ci.yml">
    <img src="https://github.com/MerveilleDivine/cifar10-image-classifier/actions/workflows/python-ci.yml/badge.svg" alt="Python CI" />
  </a>
</p>

# CIFAR-10 Image Classifier

A modular computer-vision project that fine-tunes ResNet-50 on CIFAR-10 and compares ordinary test images with inputs transformed through a digital image-processing pipeline.

The project began as a Computer Vision course experiment. I later separated the original script into distinct modules for configuration, data loading, image processing, model construction, training, evaluation, and Gradio inference.

## Project status

| Item | Current state |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-50 with ImageNet initialization |
| Best recorded validation accuracy | **84.27% after 39 epochs** |
| Evaluation | Accuracy, weighted F1, and per-class report |
| Interactive inference | Gradio, with optional DIP preprocessing |
| Checkpoint | Not committed; train locally or provide a compatible checkpoint |
| Verification | Python compilation check through pytest and GitHub Actions |

The 84.27% figure belongs to the original recorded experiment. The refactored pipeline is ready to rerun, but final raw-versus-DIP metrics have not yet been published from that rerun.

## What the pipeline does

- downloads and prepares CIFAR-10;
- augments training images with crop, flip, colour, rotation, affine, AutoAugment, and random erasing transforms;
- applies ImageNet normalization;
- fine-tunes the later ResNet-50 layers and classification head;
- saves the best checkpoint by validation accuracy;
- evaluates the best checkpoint on ordinary and DIP-transformed test sets;
- reports accuracy, weighted F1, and per-class metrics;
- serves top-three predictions through a Gradio interface.

## Architecture

```mermaid
flowchart LR
    A[CIFAR-10] --> B[Data loaders]
    B --> C[ResNet-50 training]
    C --> D[Best checkpoint]
    D --> E[Evaluation]
    D --> F[Gradio inference]
    B --> G[DIP transform]
    G --> E
    G --> F
```

Responsibilities are kept separate so training does not depend on the UI and image-processing experiments do not become hidden inside the model code.

| Module | Responsibility |
|---|---|
| `src/config.py` | Shared paths, class names, and training defaults |
| `src/data_loaders.py` | CIFAR-10 datasets, augmentation, normalization, and loaders |
| `src/dip.py` | Enhancement, segmentation, edge detection, and morphology helpers |
| `src/model.py` | ResNet-50 construction and checkpoint loading |
| `src/train.py` | Training loop, scheduling, checkpoint selection, and final evaluation |
| `src/evaluate.py` | Accuracy, weighted F1, and classification reports |
| `src/app.py` | Gradio prediction interface |
| `ImageEnhancement.py` | Compatibility entrypoint for the earlier project layout |

## Digital image-processing path

The optional DIP transform applies:

1. Gaussian blur;
2. histogram equalization in YUV colour space;
3. Otsu threshold-based segmentation;
4. morphological cleanup;
5. masking of the enhanced image.

The module also exposes Canny and Sobel edge-detection helpers for further experiments. The transformed image can be used during evaluation or toggled in the Gradio interface.

## Quick start

```bash
git clone https://github.com/MerveilleDivine/cifar10-image-classifier.git
cd cifar10-image-classifier

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

For GPU training, install the PyTorch build that matches your CUDA environment before running the project.

## Train

Run the configured training pipeline:

```bash
python -m src.train
```

Run a short verification experiment:

```bash
python -m src.train --epochs 1 --batch-size 64 --num-workers 0
```

Useful options include:

```text
--epochs
--batch-size
--num-workers
--learning-rate
--weight-decay
--label-smoothing
--checkpoint
--plot
```

The best state dictionary is written to:

```text
models/best_resnet50_cifar10.pth
```

## Evaluate

```bash
python -m src.evaluate --checkpoint models/best_resnet50_cifar10.pth
```

The command evaluates the same checkpoint twice:

- the ordinary CIFAR-10 test set;
- the test set passed through the DIP transform.

Each evaluation prints accuracy, weighted F1, and a per-class classification report.

## Run the interface

```bash
python -m src.app --checkpoint models/best_resnet50_cifar10.pth
```

The interface accepts an image, optionally applies DIP preprocessing, and returns the three most likely CIFAR-10 classes.

If the checkpoint is missing, the app surfaces a clear error instead of failing silently.

## Verification

Run the repository check locally:

```bash
pytest tests/syntax_check.py
```

This check compiles the Python modules and compatibility entrypoint. It is intentionally a syntax and import-structure safeguard, not a full model-training test suite.

The GitHub Actions workflow runs the same check with Python 3.11 on pushes and pull requests to `main`.

## Repository map

```text
cifar10-image-classifier/
├── .github/workflows/python-ci.yml
├── assets/readme-banner.svg
├── models/.gitkeep
├── results/.gitkeep
├── src/
│   ├── app.py
│   ├── config.py
│   ├── data_loaders.py
│   ├── datasets.py
│   ├── dip.py
│   ├── evaluate.py
│   ├── model.py
│   └── train.py
├── tests/syntax_check.py
├── ImageEnhancement.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Limitations and next work

- CIFAR-10 images are only 32 × 32 pixels, so the result should not be treated as evidence of real-world image performance.
- The trained checkpoint is excluded from Git because model artifacts can be large.
- Final raw-versus-DIP metrics need to be reproduced and published from the refactored pipeline.
- Functional tests for preprocessing and inference still need to be added.

The next meaningful improvements are a reproducible evaluation report, confusion matrix, prediction examples, focused unit tests, and an exported ONNX model.

## License

Licensed under the [MIT License](LICENSE).

## Technology

`Python` · `PyTorch` · `torchvision` · `OpenCV` · `scikit-learn` · `Gradio`
