# Malaria Detection — AI-Powered Cell Classification

![Malaria Detection banner](assets/banner.png)

[![Python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Malaria kills hundreds of thousands of people every year, and diagnosis still
relies on a lab technician manually examining blood smears under a microscope.
This project fine-tunes a ResNet-18 image classifier to automatically tell
**parasitized** cells from **uninfected** ones — a step toward faster,
cheaper, more consistent malaria screening.

## How it works

```
NIH Malaria Cell Images dataset → ResNet-18 (transfer learning) → parasitized / uninfected
```

The model starts from ImageNet-pretrained weights and is fine-tuned on the
[NIH Malaria Cell Images dataset](https://lhncbc.nlm.nih.gov/LHC-research/LHC-projects/image-processing/malaria-datasheet.html)
(~27,000 labeled cell images, two classes).

## Results

Trained for 10 epochs on the NIH Malaria Cell Images dataset (ResNet-18, transfer learning):

| Metric | Value |
|---|---|
| Best validation accuracy | **96.88%** |
| Final train accuracy | 99.78% |
| Final val loss | 0.171 |

Full per-epoch history in [`outputs/metrics.json`](outputs/metrics.json). Trained
checkpoint: [`outputs/model.pt`](outputs/model.pt). See
[`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) for the executed
run with EDA charts and training curves, or run it yourself to reproduce these
numbers from scratch.

## Quickstart

```bash
git clone https://github.com/mauryasameer/Malaria_detection.git
cd Malaria_detection
pip install -r requirements.txt
```

**Run inference on a single image:**

```bash
python -m malaria_detection.infer outputs/model.pt path/to/cell.png
```

**Run the Gradio demo locally:**

```bash
python app.py
```

**Train from scratch:**

The full NIH dataset is too large to ship in the repo. Use the included Colab
notebook to train on a free GPU:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mauryasameer/Malaria_detection/blob/master/notebooks/train_colab.ipynb)

Click the badge above (or open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb)
directly), run all cells — it clones the repo, downloads the dataset, runs a
quick exploratory data analysis (class balance, sample images, image-size
stats), trains the model, and lets you download the resulting `model.pt` +
`metrics.json`.

To train locally, download the dataset first.

```bash
python -m malaria_detection.download --data-dir data/cell_images
python -m malaria_detection.train --data-dir data/cell_images --output-dir outputs --epochs 10
```

With [phantomgpu](https://github.com/mauryasameer/phantomgpu) (v0.2, in development),
a Colab GPU runtime downloads the dataset, trains, and returns the checkpoint and
metrics to your machine:

```bash
phantomgpu run --gpu t4 -m --requirements requirements-colab.txt --exclude 'data/**' \
  --fetch outputs malaria_detection.train -- \
  --data-dir data/cell_images --output-dir outputs --epochs 10 --download
```

The Colab requirements use the runtime's preinstalled CUDA builds of PyTorch
and torchvision.

## Project structure

```
malaria_detection/   # dataset, model, training, inference
notebooks/           # Colab GPU training notebook
app.py               # Gradio demo (deployed to HF Spaces)
tests/               # pytest suite (synthetic data, no dataset download needed)
```

## Tech stack

Python · PyTorch · torchvision · Gradio · pytest

## License

[MIT](LICENSE)
