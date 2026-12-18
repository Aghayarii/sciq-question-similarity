# SciQ science-question similarity

**Alireza Aghayari — NLP course, Hunter College (Fall 2026)**

I studied whether two science questions ask for the same scientific information even when the wording differs. My source was the [SciQ dataset](https://huggingface.co/datasets/allenai/sciq). A pair is `SIMILAR` when the questions ask essentially the same thing and `NOT_SIMILAR` when they ask for different facts or properties. Sharing a topic or a short answer is not enough to make two questions similar.

My four-page research report is in [`paper/SciQ_NLP_Report_Alireza_Aghayari.pdf`](paper/SciQ_NLP_Report_Alireza_Aghayari.pdf).

## Data and labels

I initially developed 37,432 same-answer candidate pairs, then selected and labeled a smaller set for model training. The reported training progression is **758 -> 1,000** pairs (adding 242 pairs). The final `data/training_pairs_1000.csv` contains **430 SIMILAR** and **570 NOT_SIMILAR** labels.

I used ChatGPT and a locally run Qwen model as labeling aids. I report manually checking the 1,000 GPT suggestions and agreeing with 867 (86.7%). The stored CSVs do **not** preserve a separate before/after decision for every pair, so this agreement count cannot be independently reconstructed from the repository. Some retained status fields still describe the original AI-assisted labels; they were not rewritten to imply independent verification.

## Models and reported results

I compared Jaccard word overlap, word TF-IDF, character TF-IDF with Logistic Regression, and pretrained Nomic embeddings with Logistic Regression. The classifier learns from cosine-similarity features, rather than relying on a hand-chosen cosine cutoff. I kept the Nomic embedding model frozen.

| Method | Earlier 97-pair exploratory accuracy |
| --- | ---: |
| Jaccard | 60.8% |
| Word TF-IDF | 61.9% |
| Character TF-IDF + Logistic Regression | 77.3% |
| Nomic embeddings + Logistic Regression | 82.5% |

A **separate exploratory evaluation of 300 pairs** (80 SIMILAR, 220 NOT_SIMILAR) reported **84.3% accuracy** (253/300) for Nomic + Logistic Regression, with precision **0.720**, recall **0.675**, F1 **0.697**, and ROC-AUC **0.879**. Confusion matrix: TN=199, FP=21, FN=26, TP=54. These figures are the results reported in the paper; the embedding evaluation was not rerun during GitHub packaging. The test set reuses earlier AI-assisted evaluation material and includes 37 constructed negatives. It is **not** a completely fresh, independently human-labeled test set.

## Repository contents

- `code/`: model training, candidate-generation, labeling, and earlier exploratory scripts.
- `data/`: all uploaded CSVs, including `training_pairs_1000.csv` and `sciq_test_300_provisional.csv`.
- `evaluation_300/`: 300-pair evaluation and test-set construction scripts.
- `results/`: destination for generated predictions and summary tables.
- `paper/`: the same PDF report linked in this repository.
- `requirements.txt`: Python dependencies for the primary evaluation.

## Run the final 300-pair model comparison

From the repository root:

```bash
python -m pip install -r requirements.txt
```

Install [Ollama](https://ollama.com/) separately and download the local embedding model:

```bash
ollama pull nomic-embed-text
```

With Ollama running, run:

```bash
python evaluation_300/evaluate_sciq_300.py
```

This loads the 1,000-pair training set and the 300-pair evaluation set from `data/`, checks for duplicate pairs and exact train/test question overlap, then evaluates Character TF-IDF + Logistic Regression and Nomic embeddings + Logistic Regression. Predictions and the resulting comparison table are written to `results/`. The Nomic stage requires Ollama on the same computer. The script's Character TF-IDF portion was checked independently; the Nomic result requires running that local model.

The scripts used to *construct* the 300-pair evaluation set are historical: do not overwrite the supplied `data/sciq_test_300_provisional.csv` when checking the results.

## Limits to reproduction

The final training and 300-pair evaluation datasets **are included**. However, several earlier scripts depend on historical intermediate CSVs such as `training_pairs_ready.csv`, `training_pairs_expanded.csv`, or `candidate_pairs.csv`, which are not all in this upload. Therefore the repository does not reproduce every step from the original raw SciQ corpus. The 97-pair scores and the reported Nomic scores also do not have a complete saved prediction log in this release. For details about model selection, evaluation metrics, and these limitations, see the paper.

## References

- [SciQ — Welbl, Liu, and Gardner (2017)](https://aclanthology.org/W17-4413/)
- [Nomic Embed — Nussbaum et al. (2024)](https://arxiv.org/abs/2402.01613)
- [Scikit-learn](https://scikit-learn.org/)
