<p align="center">
  <img src="./assets/readme-banner.svg" width="100%" alt="CIFAR-10 Image Classifier" />
</p>

<p align="center">
  <a href="https://github.com/MerveilleDivine/cifar10-image-classifier/actions/workflows/python-ci.yml">
    <img src="https://github.com/MerveilleDivine/cifar10-image-classifier/actions/workflows/python-ci.yml/badge.svg" alt="Python CI" />
  </a>
</p>

# CIFAR-10 Image Classifier

I built this experiment to compare ResNet-50 predictions on CIFAR-10 images before and after digital image processing (DIP). The code covers data splitting, fine-tuning, checkpoint loading, evaluation, and a Gradio interface.

The project began as a Computer Vision course experiment. I later separated the original script into distinct modules for configuration, data loading, image processing, model construction, training, evaluation, and Gradio inference.

## Project status

| Item | Current state |
|---|---|
| Dataset | CIFAR-10 |
| Model | ResNet-50 with ImageNet initialization and a CIFAR-adapted input stem |
| Historical result | 84.27% validation accuracy after 39 epochs in the original experiment |
| Data protocol | Deterministic 45,000 / 5,000 train-validation split; official test set reserved for final reporting |
| Evaluation | Accuracy, weighted F1, per-class report, metrics JSON, and confusion matrices |
| Interactive inference | Side-by-side original and DIP predictions in Gradio |
| Checkpoint | Versioned format with architecture, class order, epoch, accuracy, and training configuration; no trained v2 weights included |
| Verification | 25 lightweight tests; GitHub Actions runs on Python 3.10 and 3.12 |

The 84.27% figure comes from the original experiment. It is not a reproduced result for the current code. The current `resnet50-cifar10-v2` architecture and train-validation split need a fresh training run before I can report new original-versus-DIP metrics. The interface requires that trained checkpoint; the lightweight tests run without it.

## What the pipeline does

- downloads CIFAR-10 and creates a seeded train-validation split without using the official test set for checkpoint selection;
- augments training images with crop, flip, colour, rotation, affine, AutoAugment, and random erasing transforms;
- keeps validation and test transforms free of random augmentation;
- applies ImageNet normalization;
- adapts ResNet-50's first convolution and removes the ImageNet max-pool for 32x32 inputs;
- fine-tunes the input stem, later ResNet layers, and classification head;
- seeds Python, NumPy, PyTorch, and DataLoader workers;
- saves the best versioned checkpoint by validation accuracy;
- evaluates the best checkpoint on ordinary and DIP-transformed test sets;
- exports accuracy, weighted F1, per-class metrics, checkpoint metadata, and confusion matrices;
- compares top-three original and DIP predictions through a Gradio interface.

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
| `src/data_loaders.py` | Disjoint datasets, augmentation, normalization, seeded loaders, and the reserved test sets |
| `src/splits.py` | Pure deterministic train-validation index splitting |
| `src/reproducibility.py` | Python, NumPy, PyTorch, CUDA, and DataLoader worker seeding |
| `src/dip.py` | Validated enhancement, segmentation, edge detection, morphology, and PIL conversion |
| `src/model.py` | CIFAR-adapted ResNet-50 and checkpoint save/load |
| `src/checkpoints.py` | Format, architecture, and class-order validation before loading weights |
| `src/preprocessing.py` | Uploaded-image resizing before the optional DIP path |
| `src/train.py` | Training, validation, checkpoint selection, history, plots, and final test evaluation |
| `src/evaluate.py` | Metrics, per-class reports, checkpoint metadata, and confusion-matrix artifacts |
| `src/app.py` | Side-by-side original-versus-DIP Gradio inference |
| `ImageEnhancement.py` | Compatibility entrypoint for the earlier project layout |

## Digital image-processing path

The optional DIP transform applies:

1. Gaussian blur;
2. histogram equalization in YUV colour space;
3. Otsu threshold-based segmentation;
4. morphological cleanup;
5. masking of the enhanced image.

The module also exposes Canny and Sobel edge-detection helpers for further experiments. Image shapes, edge methods, morphology kernels, iterations, masks, and PIL inputs are validated before OpenCV operations run.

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
--validation-size
--seed
--deterministic
--checkpoint
--output-dir
--plot
```

The best state dictionary is written to:

```text
models/best_resnet50_cifar10.pth
```

The checkpoint contains the architecture identifier, format version, class order, best epoch, best validation accuracy, training configuration, and state dictionary. Training history is saved as JSON, and `--plot` saves a PNG instead of opening an interactive window.

## Evaluate

```bash
python -m src.evaluate \
  --checkpoint models/best_resnet50_cifar10.pth \
  --output-dir outputs/evaluation
```

The command evaluates the same checkpoint twice:

- the ordinary CIFAR-10 test set;
- the test set passed through the DIP transform.

Each evaluation prints accuracy, weighted F1, and a per-class classification report. It also saves:

- `original_metrics.json` and `dip_metrics.json`;
- original and DIP confusion matrices as CSV;
- rendered confusion matrices as PNG;
- `checkpoint_metadata.json` for provenance.

## Run the interface

```bash
python -m src.app --checkpoint models/best_resnet50_cifar10.pth
```

The interface accepts one image and returns two top-three prediction sets side by side: the original input and the same input after DIP preprocessing.

The app resizes uploaded images to 32 × 32 before DIP, matching the scale used in test-set evaluation. It rejects missing, unversioned, or incompatible checkpoints, including a changed class order that would produce incorrect labels. Compatible checkpoint validation accuracy appears in the interface description. Checkpoints are loaded with PyTorch’s restricted `weights_only` loader.

## Verification

Run the repository check locally:

```bash
python -m pip install -r requirements-ci.txt
python -m pytest -q
```

The lightweight suite tests deterministic splitting, split isolation, image processing, upload preprocessing, and checkpoint metadata rejection. It does not download CIFAR-10, initialize ResNet-50, or require a GPU. CI also compiles every Python file with `python -m compileall -q src tests ImageEnhancement.py`.

GitHub Actions runs the same 25 tests with Python 3.10 and 3.12 on pushes and pull requests to `main`.

## Repository map

```text
cifar10-image-classifier/
├── .github/workflows/python-ci.yml
├── assets/readme-banner.svg
├── models/.gitkeep
├── outputs/.gitkeep
├── src/
│   ├── app.py
│   ├── config.py
│   ├── checkpoints.py
│   ├── data_loaders.py
│   ├── datasets.py
│   ├── dip.py
│   ├── evaluate.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── reproducibility.py
│   ├── splits.py
│   └── train.py
├── tests/
│   ├── syntax_check.py
│   ├── test_checkpoint_metadata.py
│   ├── test_dip.py
│   ├── test_preprocessing.py
│   └── test_splits.py
├── ImageEnhancement.py
├── LICENSE
├── README.md
├── requirements-ci.txt
└── requirements.txt
```

## Limitations and next work

- CIFAR-10 images are only 32 × 32 pixels, so the result should not be treated as evidence of real-world image performance.
- The trained checkpoint is excluded from Git because model artifacts can be large.
- Legacy state-dictionary checkpoints from the original ImageNet-shaped stem are not compatible with the current CIFAR-adapted architecture.
- Final raw-versus-DIP metrics need to be reproduced and published from the current split and checkpoint format.
- Lightweight CI validates preprocessing and deterministic data logic, but full model tests still require a PyTorch environment.

The next meaningful improvements are publishing a complete v2 evaluation run, adding prediction examples, testing checkpoint round trips in a CPU PyTorch job, calibrating confidence, and exporting an ONNX model.

## License

Licensed under the [MIT License](LICENSE).

## Technology

`Python` · `PyTorch` · `torchvision` · `OpenCV` · `scikit-learn` · `Gradio`

## About me

[Mervine Muganguzi](https://www.mervine.dev) · [More projects](https://github.com/MerveilleDivine)
