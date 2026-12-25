# Multilingual LLM-generated text detection

Our system for AIGCTrustDetect@COLING 2027, Shared Task 1. It labels a text as human-written (0), LLM-generated (1) or LLM-refined (2).

We fine-tune Qwen3.5-4B and mix its output with a small classifier on surface features like punctuation and spacing. The details and results are in [technical_report.pdf](technical_report.pdf).

## Setup

You need Linux, Python 3.11 and an NVIDIA GPU with 16 GB.

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Download these two files and put them in `data/`:

- [train.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-training-v1/train.json)
- [testp2.json](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/download/task1-phase2-v1/testp2.json)

## Reproduce our predictions

```bash
bash reproduce.sh
```

The script downloads the model, cleans the data, trains and predicts. Training takes about 20 hours on an RTX 5060 Ti. At the end it prints the path of a zip with `prediction.json`. A retrained model can differ on a few labels, because GPU training is not fully deterministic.

## Check the surface features

This counts every feature in the training set, per language and class. It does not need a GPU.

```bash
python src/prepare_data.py
python src/exp_surface.py --stats --out results/surface_stats
```
