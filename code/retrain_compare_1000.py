import csv
import json
import math
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / 'data'
ROOT = PROJECT_ROOT / 'results'  # model predictions and metrics
TRAIN_FILE = DATA_DIR / 'training_pairs_1000.csv'
TEST_FILE = DATA_DIR / 'fresh_test_evaluation_117.csv'
CACHE_FILE = DATA_DIR / 'nomic_fresh117_embedding_cache.jsonl'  # local cache, gitignored
OLLAMA_URL = 'http://127.0.0.1:11434'
OLLAMA_MODEL = 'nomic-embed-text'
VALID_LABELS = {'SIMILAR', 'NOT_SIMILAR'}
RANDOM_SEED = 42


def norm(s):
    return ' '.join(str(s).casefold().split())


def load_pairs(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path.name}. Put it beside this script.')
    with path.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    accepted = []
    for row in rows:
        q1, q2 = row.get('question1', '').strip(), row.get('question2', '').strip()
        label = (row.get('human_label') or row.get('label') or '').strip().upper()
        if q1 and q2 and norm(q1) != norm(q2) and label in VALID_LABELS:
            accepted.append({'question1': q1, 'question2': q2, 'label': label})
    if not accepted or len({r['label'] for r in accepted}) != 2:
        raise ValueError(f'{path.name}: need both classes with valid questions/labels')
    if len(accepted) != len(rows):
        raise ValueError(f'{path.name}: {len(rows)-len(accepted)} rows were invalid or UNSURE; stop and inspect')
    return accepted


def questions(rows):
    return {norm(q) for r in rows for q in (r['question1'], r['question2'])}


def y_labels(rows):
    return np.array([int(r['label'] == 'SIMILAR') for r in rows], dtype=int)


def fit_classifier(features, labels, C=1.0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight='balanced', max_iter=1000, random_state=RANDOM_SEED))
    clf.fit(features, labels)
    return clf


def show_results(model_name, test_rows, probabilities, threshold, filename):
    actual = y_labels(test_rows)
    predicted = (probabilities >= threshold).astype(int)
    result = {
        'model': model_name,
        'training_pairs': 1000,
        'test_pairs': len(test_rows),
        'threshold': round(threshold, 3),
        'accuracy': round(accuracy_score(actual, predicted), 3),
        'precision': round(precision_score(actual, predicted, zero_division=0), 3),
        'recall': round(recall_score(actual, predicted, zero_division=0), 3),
        'f1': round(f1_score(actual, predicted, zero_division=0), 3),
        'roc_auc': round(roc_auc_score(actual, probabilities), 3),
    }
    print(f'\nMODEL: {model_name}')
    for key in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc'):
        print(f'{key.upper()}: {result[key]:.3f}')
    print('Confusion matrix [TN FP / FN TP]:\n', confusion_matrix(actual, predicted, labels=[0, 1]))
    with (Path(__file__).resolve().parent.parent / 'results' / filename).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'question1', 'question2', 'actual_label', 'probability_similar',
            'predicted_label', 'correct'])
        writer.writeheader()
        for r, p, pred, truth in zip(test_rows, probabilities, predicted, actual):
            writer.writerow({
                'question1': r['question1'], 'question2': r['question2'],
                'actual_label': r['label'], 'probability_similar': f'{p:.6f}',
                'predicted_label': 'SIMILAR' if pred else 'NOT_SIMILAR',
                'correct': bool(pred == truth)})
    print('Saved:', filename)
    return result


def char_cosines(train_rows, other_rows):
    train_q = list(dict.fromkeys(q for r in train_rows for q in (r['question1'], r['question2'])))
    all_q = list(dict.fromkeys(train_q + [q for r in other_rows for q in (r['question1'], r['question2'])]))
    lookup = {q: i for i, q in enumerate(all_q)}
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5),
                                 max_features=25000, sublinear_tf=True)
    vectorizer.fit(train_q)  # never fit on validation or test questions
    vectors = vectorizer.transform(all_q)
    def features(rows):
        return np.array([
            [float(vectors[lookup[r['question1']]].multiply(vectors[lookup[r['question2']]]).sum())]
            for r in rows], dtype=float)
    return features(train_rows), features(other_rows)


def train_character(train_rows, test_rows):
    # Same development-only selection idea as evaluate_fresh_117.py.
    anchors = sorted({norm(r['question1']) for r in train_rows})
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(anchors)
    val_anchor = set(anchors[:max(1, round(len(anchors) * 0.2))])
    val = [r for r in train_rows if norm(r['question1']) in val_anchor]
    val_questions = questions(val)
    dev = [r for r in train_rows if norm(r['question1']) not in val_questions
           and norm(r['question2']) not in val_questions]
    if questions(dev) & questions(val):
        raise RuntimeError('Development/validation question leakage')
    if len(dev) < 50 or len(val) < 10 or len(set(y_labels(dev))) != 2 or len(set(y_labels(val))) != 2:
        raise ValueError('Training-only validation split is too small or contains only one class')
    print(f'\nCharacter TF-IDF validation: {len(dev)} dev and {len(val)} validation pairs')
    x_dev, x_val = char_cosines(dev, val)
    yd, yv = y_labels(dev), y_labels(val)
    best = None
    for c in (0.1, 1.0, 10.0):
        model = fit_classifier(x_dev, yd, C=c)
        probabilities = model.predict_proba(x_val)[:, 1]
        for threshold in np.arange(0.30, 0.71, 0.05):
            pred = (probabilities >= threshold).astype(int)
            rank = (f1_score(yv, pred, zero_division=0),
                    accuracy_score(yv, pred), roc_auc_score(yv, probabilities))
            if best is None or rank > best[0]:
                best = (rank, c, float(threshold))
    _, c, threshold = best
    print(f'Validation-selected Character TF-IDF: C={c}; threshold={threshold:.2f}; validation F1={best[0][0]:.3f}')
    print('Refitting Character TF-IDF on all 1,000 training pairs...')
    x_train, x_test = char_cosines(train_rows, test_rows)
    model = fit_classifier(x_train, y_labels(train_rows), C=c)
    probabilities = model.predict_proba(x_test)[:, 1]
    return show_results('Character TF-IDF + Logistic Regression', test_rows, probabilities,
                        threshold, 'character_1000_fresh117_predictions.csv')


def read_cache():
    cached = {}
    if CACHE_FILE.exists():
        with CACHE_FILE.open(encoding='utf-8') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    if record.get('model') == OLLAMA_MODEL and isinstance(record.get('vector'), list):
                        cached[record['text']] = np.array(record['vector'], dtype=float)
                except (ValueError, KeyError, TypeError):
                    continue
    return cached


def ollama_embeddings(texts):
    try:
        with urllib.request.urlopen(OLLAMA_URL + '/api/tags', timeout=5) as f:
            models = json.load(f).get('models', [])
    except (OSError, urllib.error.URLError) as exc:
        raise RuntimeError('Ollama is not running. Open another Terminal and run: ollama serve') from exc
    if not any(m.get('name', '').split(':')[0] == OLLAMA_MODEL for m in models):
        raise RuntimeError('nomic-embed-text is missing. Run: ollama pull nomic-embed-text')

    cached = read_cache()
    missing = [q for q in texts if q not in cached]
    print(f'\nNomic embeddings: {len(texts)} unique questions; {len(texts)-len(missing)} cached; {len(missing)} new')
    if missing:
        with CACHE_FILE.open('a', encoding='utf-8') as file:
            for start in range(0, len(missing), 16):
                chunk = missing[start:start+16]
                request = urllib.request.Request(
                    OLLAMA_URL + '/api/embed',
                    data=json.dumps({'model': OLLAMA_MODEL, 'input': chunk, 'truncate': True}).encode('utf-8'),
                    headers={'Content-Type': 'application/json'}, method='POST')
                with urllib.request.urlopen(request, timeout=180) as response:
                    vectors = json.load(response).get('embeddings')
                if not isinstance(vectors, list) or len(vectors) != len(chunk):
                    raise RuntimeError('Ollama returned invalid embedding response')
                for q, v in zip(chunk, vectors):
                    arr = np.asarray(v, dtype=float)
                    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
                        raise ValueError('Ollama returned an invalid vector')
                    magnitude = np.linalg.norm(arr)
                    if not math.isfinite(magnitude) or magnitude == 0:
                        raise ValueError('Ollama returned a zero vector')
                    cached[q] = arr / magnitude
                    file.write(json.dumps({'model': OLLAMA_MODEL, 'text': q, 'vector': cached[q].tolist()}) + '\n')
                file.flush()
                print(f'Embedded {min(start+16, len(missing))}/{len(missing)} new questions', flush=True)
    for q in texts:
        v = cached[q]
        magnitude = np.linalg.norm(v)
        if magnitude == 0:
            raise ValueError('Bad cached zero vector')
        cached[q] = v / magnitude
    return cached


def nomic_cosines(rows, cached):
    return np.array([[float(np.clip(np.dot(cached[r['question1']], cached[r['question2']]), -1, 1))]
                     for r in rows], dtype=float)


def train_nomic(train_rows, test_rows):
    text = list(dict.fromkeys(q for r in (train_rows + test_rows)
                              for q in (r['question1'], r['question2'])))
    cached = ollama_embeddings(text)
    x_train = nomic_cosines(train_rows, cached)
    x_test = nomic_cosines(test_rows, cached)
    model = fit_classifier(x_train, y_labels(train_rows), C=1.0)
    probabilities = model.predict_proba(x_test)[:, 1]
    print('Nomic: fixed C=1.0 and threshold=0.50 (no test-set tuning).')
    return show_results('Nomic embeddings + Logistic Regression', test_rows, probabilities,
                        0.5, 'nomic_1000_fresh117_predictions.csv')


def main():
    train = load_pairs(TRAIN_FILE)
    test = load_pairs(TEST_FILE)
    if len(train) != 1000 or len(test) != 117:
        raise ValueError(f'Expected 1,000 train and 117 test pairs; got {len(train)} train and {len(test)} test')
    overlap = questions(train) & questions(test)
    if overlap:
        raise ValueError(f'Found {len(overlap)} identical question strings between train and test; stopping')
    pair_keys = [tuple(sorted((norm(r['question1']), norm(r['question2'])))) for r in train]
    if len(set(pair_keys)) != len(pair_keys):
        raise ValueError('Duplicate unordered question pairs in training data')
    print('Training:', len(train), '| label balance:', dict(Counter(r['label'] for r in train)))
    print('Test:', len(test), '| label balance:', dict(Counter(r['label'] for r in test)))
    print('Exact train/test question overlap: 0')
    print('IMPORTANT: Test labels are AI-assisted; test set was already examined in earlier runs.')

    results = [train_character(train, test)]
    results.append(train_nomic(train, test))
    ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = ROOT / 'sciq_1000_comparison.csv'
    with summary_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('\nSaved combined summary:', summary_path.name)
    print('Do not tune further on the 117-pair test set. These scores are exploratory.')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, urllib.error.HTTPError) as error:
        print('ERROR:', error, file=sys.stderr)
        sys.exit(1)
