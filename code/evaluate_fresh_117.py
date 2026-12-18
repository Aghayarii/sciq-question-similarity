import csv
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_FILE = 'training_pairs_expanded.csv'
TEST_FILE = 'fresh_test_evaluation_117.csv'
OUTPUT_FILE = 'fresh_117_predictions.csv'
RANDOM_SEED = 42


def norm(s):
    return ' '.join(s.lower().split())


def load_pairs(filename):
    with open(filename, newline='', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
    if not records:
        raise ValueError(f'{filename} contains no rows')
    rows = []
    for row in records:
        label = row.get('human_label', '')
        if label not in ('SIMILAR', 'NOT_SIMILAR'):
            continue
        if norm(row['question1']) == norm(row['question2']):
            continue
        rows.append(row)
    return rows


def labels(rows):
    return np.array([int(r['human_label'] == 'SIMILAR') for r in rows])


def questions_in(rows):
    return {norm(q) for r in rows for q in (r['question1'], r['question2'])}


def word_jaccard(a, b):
    x = set(re.findall(r'\w+', a.lower()))
    y = set(re.findall(r'\w+', b.lower()))
    return len(x & y) / len(x | y) if (x | y) else 0.0


def feature_matrices(fit_rows, other_rows):
    """Fit BOTH vectorizers only on fit_rows, then transform other_rows."""
    fit_questions = list(dict.fromkeys(
        q for r in fit_rows for q in (r['question1'], r['question2'])
    ))
    all_questions = list(dict.fromkeys(
        fit_questions + [q for r in other_rows
                         for q in (r['question1'], r['question2'])]
    ))
    idx = {q: i for i, q in enumerate(all_questions)}

    word = TfidfVectorizer(
        ngram_range=(1, 2), max_features=15000,
        sublinear_tf=True, strip_accents='unicode',
    )
    char = TfidfVectorizer(
        analyzer='char_wb', ngram_range=(3, 5),
        max_features=25000, sublinear_tf=True,
    )
    #fit on train text only, including no validation or test questions.
    word.fit(fit_questions)
    char.fit(fit_questions)
    print('Word vocabulary:', len(word.vocabulary_),
          '| Character vocabulary:', len(char.vocabulary_))
    W = word.transform(all_questions)
    C = char.transform(all_questions)

    def make(rows):
        out = np.zeros((len(rows), 3))
        for k, r in enumerate(rows):
            a, b = r['question1'], r['question2']
            i, j = idx[a], idx[b]
            out[k, 0] = word_jaccard(a, b)
            out[k, 1] = float(W[i].multiply(W[j]).sum())
            out[k, 2] = float(C[i].multiply(C[j]).sum())
        return out

    return make(fit_rows), make(other_rows)


def fit_model(x, y, cols, c):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c, class_weight='balanced',
            max_iter=1000, random_state=RANDOM_SEED,
        ),
    )
    model.fit(x[:, cols], y)
    return model


def score(y, probability, threshold):
    pred = (probability >= threshold).astype(int)
    return {
        'accuracy': accuracy_score(y, pred),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0),
        'f1': f1_score(y, pred, zero_division=0),
        'auc': roc_auc_score(y, probability),
        'confusion': confusion_matrix(y, pred, labels=[0, 1]),
        'pred': pred,
    }


train = load_pairs(TRAIN_FILE)
test = load_pairs(TEST_FILE)
if len(train) < 30 or len(test) < 10:
    raise ValueError('Too few labeled rows. Check your input files.')
if questions_in(train) & questions_in(test):
    raise ValueError('Exact question overlap between training and test!')
if len(set(labels(train))) < 2 or len(set(labels(test))) < 2:
    raise ValueError('Both classes must be present in both files.')
print('Full training pairs:', len(train), '| Test pairs:', len(test))
print('Training labels:', dict(Counter(r['human_label'] for r in train)))

anchors = sorted(set(norm(r['question1']) for r in train))
rng = np.random.default_rng(RANDOM_SEED)
rng.shuffle(anchors)
val_anchors = set(anchors[:max(1, round(len(anchors) * .2))])
val = [r for r in train if norm(r['question1']) in val_anchors]
val_texts = questions_in(val)
dev_train = [r for r in train
             if norm(r['question1']) not in val_texts
             and norm(r['question2']) not in val_texts]
if len(dev_train) < 25 or len(set(labels(dev_train))) < 2 or len(set(labels(val))) < 2:
    raise ValueError('Insufficient training or validation data after leakage checks.')
assert not (questions_in(dev_train) & questions_in(val))
print('Leakage-controlled selection:', len(dev_train), 'training and',
      len(val), 'validation pairs')

print('\nBuilding word and character TF-IDF features for validation...')
X_dev, X_val = feature_matrices(dev_train, val)
y_dev, y_val = labels(dev_train), labels(val)

configs = {
    'Jaccard': [0],
    'Word TF-IDF': [1],
    'Character TF-IDF': [2],
    'Word + Character': [1, 2],
    'All three': [0, 1, 2],
}
#tune on validation only
choices = {}
print('\nVALIDATION RESULTS (used for model selection)')
for name, cols in configs.items():
    best = None
    for c in (0.1, 1.0, 10.0):
        clf = fit_model(X_dev, y_dev, cols, c)
        proba = clf.predict_proba(X_val[:, cols])[:, 1]
        for threshold in np.arange(0.30, 0.71, 0.05):
            metrics = score(y_val, proba, threshold)
            rank = (metrics['f1'], metrics['accuracy'], metrics['auc'])
            if best is None or rank > best[0]:
                best = (rank, c, float(threshold), metrics)
    _, c, threshold, metrics = best
    choices[name] = (cols, c, threshold, metrics['f1'])
    print(f'{name}: val F1={metrics["f1"]:.3f}, '
          f'accuracy={metrics["accuracy"]:.3f}, C={c}, '
          f'threshold={threshold:.2f}')

winner = max(choices, key=lambda n: choices[n][3])
print('\nValidation-selected model:', winner)

print('\nRefitting vectorizers on full training data...')
X_train, X_test = feature_matrices(train, test)
y_train, y_test = labels(train), labels(test)
predictions = {}
print('\nNEW HELD-OUT TEST RESULTS (AI-assisted labels; do not tune on these results)')
for name, (cols, c, threshold, _) in choices.items():
    clf = fit_model(X_train, y_train, cols, c)
    probs = clf.predict_proba(X_test[:, cols])[:, 1]
    m = score(y_test, probs, threshold)
    predictions[name] = m['pred']
    print(f'\nMODEL: {name}' + ('  [validation winner]' if name == winner else ''))
    print('Accuracy:', round(m['accuracy'], 3))
    print('Precision:', round(m['precision'], 3))
    print('Recall:', round(m['recall'], 3))
    print('F1:', round(m['f1'], 3))
    print('ROC-AUC:', round(m['auc'], 3))
    print('Confusion matrix:\n', m['confusion'])

with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['question1', 'question2', 'actual_label',
                  'jaccard_score', 'word_tfidf_score', 'char_tfidf_score']
    fieldnames += [name.lower().replace(' ', '_').replace('+', 'plus') + '_prediction'
                   for name in configs]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for i, row in enumerate(test):
        record = {'question1': row['question1'], 'question2': row['question2'],
                  'actual_label': row['human_label'],
                  'jaccard_score': round(X_test[i, 0], 3),
                  'word_tfidf_score': round(X_test[i, 1], 3),
                  'char_tfidf_score': round(X_test[i, 2], 3)}
        for name, pred in predictions.items():
            record[name.lower().replace(' ', '_').replace('+', 'plus') + '_prediction'] = int(pred[i])
        writer.writerow(record)
print('\nSaved:', OUTPUT_FILE)
