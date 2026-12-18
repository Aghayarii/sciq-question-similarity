# SciQ: Semantic Similarity Between Science Questions

**NLP course project — Alireza Aghayari, Hunter College (Fall 2026)**

This project investigates whether two scientific questions request the same underlying information, even when they use different wording. It uses questions from [SciQ](https://huggingface.co/datasets/allenai/sciq) and task-specific question-pair annotations. The labels are `SIMILAR` (same scientific intent) and `NOT_SIMILAR` (different requested scientific information, even if the answer or topic overlaps).

## Methods

The exploratory comparisons included:

| Approach | Earlier exploratory accuracy (97 pairs) |
| --- | ---: |
| Jaccard word overlap | 60.8% |
| Word TF-IDF | 61.9% |
| Character TF-IDF + Logistic Regression | 77.3% |
| Pretrained Nomic embeddings + Logistic Regression | 82.5% |

The subsequent **300-pair exploratory Nomic evaluation** reported accuracy **84.3%** (253/300), precision **0.720**, recall **0.675**, F1 **0.697**, and ROC-AUC **0.879**; confusion matrix TN=199, FP=21, FN=26, TP=54. The test set included 80 `SIMILAR` and 220 `NOT_SIMILAR` pairs. The 97-pair and 300-pair measurements are from **different evaluation stages**; do not interpret them as identical experimental setups.

## Annotation methodology

The SciQ source did not have pairwise similarity labels. Candidate pairs were generated from questions with common answers, paraphrases, and hard negatives, then labeled with LLM assistance and manual review. The author reports personally reviewing all 1,000 GPT-proposed training labels and agreeing with 867/1,000 (86.7%). The individual final human-vs-GPT review decisions were not separately preserved in the supplied project files, so this agreement figure is self-reported and cannot be independently recomputed from this archive. Scripts and available CSVs preserve auxiliary Qwen/ChatGPT labeling experiments.

## Repository layout

- `code/` — training, candidate construction, comparison, annotation and earlier evaluation scripts.
- `evaluation_300/` — 300-pair exploratory test set, evaluation script, and construction details.
- `data/` — available candidate lists, working labels, audit files, and preliminary evaluations.
- `requirements.txt` — Python dependencies.

## Requirements

Python 3.9+ recommended. Install packages:

```bash
python -m pip install -r requirements.txt
```

Nomic embeddings and Qwen comparisons require a running [Ollama](https://ollama.com/) service. The scripts used the local models `nomic-embed-text` and `qwen2.5:3b` (some exploratory scripts mention other models). Obtain the SciQ source from Hugging Face separately when required.

## Important reproducibility limitation

**This repository is a collection of the available project files, not a fully reproducible final release yet.** In particular, the exact merged `training_pairs_1000.csv` required for `retrain_compare_1000.py` and `evaluation_300/evaluate_sciq_300.py` is **not included** among the supplied project files, and local embeddings caches are not available. Some exploratory scripts refer to intermediate CSVs or local directory arrangements absent from this export. To reproduce final scores, add the actual final 1,000-pair training file and verify the full pipeline. Do **not** replace it with the 1,000 unused or candidate examples, as that would change the experiment.

The 300-pair evaluation is *exploratory*: it incorporates some earlier reviewed/evaluated questions and constructed negatives. The author reports manual label verification, but the evaluation should not be described as a completely fresh held-out test. The provided script includes checks for exact duplicate and train/test question overlap once the full training CSV is supplied.

## Research report

The four-page ACL-style report was prepared separately in Overleaf. Cite this repository in the report once published.

## Acknowledgments

Source data: [SciQ: Crowdsourced Science Question Answering](https://huggingface.co/datasets/allenai/sciq). The pretrained Nomic embedder was used without updating its weights; Logistic Regression classifiers were trained for the similarity task.
