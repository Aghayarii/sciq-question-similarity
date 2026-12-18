import csv
import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

TRAIN_FILE = "training_pairs_ready.csv"
TEST_FILE = "new_test_review.csv"
OUTPUT_FILE = "from_scratch_evaluation.csv"


def normalized(text):
    return " ".join(text.lower().split())


def load_pairs(filename):
    with open(filename, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    usable = []
    for row in rows:
        if row["human_label"] not in ("SIMILAR", "NOT_SIMILAR"):
            continue
        if normalized(row["question1"]) == normalized(row["question2"]):
            continue
        usable.append(row)
    return usable


def jaccard(q1, q2):
    a = set(re.findall(r"\w+", q1.lower()))
    b = set(re.findall(r"\w+", q2.lower()))
    return len(a & b) / len(a | b) if a | b else 0.0


train = load_pairs(TRAIN_FILE)
test = load_pairs(TEST_FILE)

if not train or not test:
    raise ValueError("One dataset has no usable labeled pairs.")

print(f"Training pairs: {len(train)}")
print(f"Test pairs: {len(test)}")

# Check that the same question does not occur in training and evaluation.
train_q_set = {
    normalized(q)
    for pair in train
    for q in (pair["question1"], pair["question2"])
}
test_q_set = {
    normalized(q)
    for pair in test
    for q in (pair["question1"], pair["question2"])
}
shared = train_q_set & test_q_set
if shared:
    raise ValueError(f"Found {len(shared)} overlapping questions!")
print("Exact train/test question overlap: 0")

# Learn the vocabulary and latent word-use patterns from training questions only.
train_questions = list(dict.fromkeys(
    q for pair in train for q in (pair["question1"], pair["question2"])
))
all_questions = list(dict.fromkeys(
    train_questions + [
        q for pair in test for q in (pair["question1"], pair["question2"])
    ]
))

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True,
)
train_matrix = vectorizer.fit_transform(train_questions)
n_components = min(50, train_matrix.shape[0] - 1, train_matrix.shape[1] - 1)
if n_components < 2:
    raise ValueError("Too few training examples or vocabulary terms for SVD.")

svd = TruncatedSVD(n_components=n_components, random_state=42)
svd.fit(train_matrix)

# Transform evaluation text using ONLY the already fitted training transformers.
tfidf_matrix = vectorizer.transform(all_questions)
svd_vectors = Normalizer().fit_transform(svd.transform(tfidf_matrix))
question_index = {q: i for i, q in enumerate(all_questions)}

print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}")
print(f"SVD components learned: {n_components}")


def feature_rows(pairs):
    features = []
    for pair in pairs:
        q1, q2 = pair["question1"], pair["question2"]
        i, j = question_index[q1], question_index[q2]
        tfidf_cosine = float(tfidf_matrix[i].multiply(tfidf_matrix[j]).sum())
        svd_cosine = float(np.dot(svd_vectors[i], svd_vectors[j]))
        features.append([jaccard(q1, q2), tfidf_cosine, svd_cosine])
    return np.array(features)


X_train = feature_rows(train)
X_test = feature_rows(test)
y_train = np.array([int(row["human_label"] == "SIMILAR") for row in train])
y_test = np.array([int(row["human_label"] == "SIMILAR") for row in test])

if len(set(y_train)) < 2 or len(set(y_test)) < 2:
    raise ValueError("Both datasets must contain similar and not-similar examples.")

models = {
    "Jaccard": [0],
    "TF-IDF": [1],
    "TF-IDF + SVD": [2],
    "Combined (all three)": [0, 1, 2],
}
predictions = {}

for name, columns in models.items():
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
    )
    model.fit(X_train[:, columns], y_train)
    pred = model.predict(X_test[:, columns])
    probabilities = model.predict_proba(X_test[:, columns])[:, 1]
    predictions[name] = pred

    print(f"\nMODEL: {name}")
    print("Accuracy:", round(accuracy_score(y_test, pred), 3))
    print("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
    print("Recall:", round(recall_score(y_test, pred, zero_division=0), 3))
    print("F1:", round(f1_score(y_test, pred, zero_division=0), 3))
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 3))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    fields = ["question1", "question2", "actual_label", "jaccard_score",
              "tfidf_score", "svd_score", "jaccard_prediction",
              "tfidf_prediction", "svd_prediction", "combined_prediction"]
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    for i, pair in enumerate(test):
        writer.writerow({
            "question1": pair["question1"],
            "question2": pair["question2"],
            "actual_label": pair["human_label"],
            "jaccard_score": round(X_test[i, 0], 3),
            "tfidf_score": round(X_test[i, 1], 3),
            "svd_score": round(X_test[i, 2], 3),
            "jaccard_prediction": int(predictions["Jaccard"][i]),
            "tfidf_prediction": int(predictions["TF-IDF"][i]),
            "svd_prediction": int(predictions["TF-IDF + SVD"][i]),
            "combined_prediction": int(predictions["Combined (all three)"][i]),
        })

print(f"\nSaved predictions to {OUTPUT_FILE}")
