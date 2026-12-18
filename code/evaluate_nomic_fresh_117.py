import csv
import json
import math
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
TEST_FILE = ROOT / 'fresh_test_evaluation_117.csv'
TRAINING_FILES = [
    ROOT / 'training_pairs_ready.csv',      # earlier Nomic training set (480)
    ROOT / 'training_pairs_expanded.csv',   # same expanded training as improved char TF-IDF
]
MODEL = 'nomic-embed-text'
OLLAMA_BASE = 'http://127.0.0.1:11434'
BATCH_SIZE = 16
CACHE_FILE = ROOT / 'nomic_fresh117_embedding_cache.jsonl'
VALID = {'SIMILAR', 'NOT_SIMILAR'}


def norm(text):
    return ' '.join(str(text).casefold().split())


def load_pairs(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing file: {path.name}')
    with path.open(newline='', encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f'{path.name} is empty')
    good = []
    for row in rows:
        q1 = row.get('question1', '').strip()
        q2 = row.get('question2', '').strip()
        label = row.get('human_label', '').strip().upper()
        if q1 and q2 and norm(q1) != norm(q2) and label in VALID:
            good.append({'question1': q1, 'question2': q2, 'label': label})
    if not good or len(set(row['label'] for row in good)) < 2:
        raise ValueError(f'{path.name}: insufficient examples of both classes')
    return good


def question_set(rows):
    return {norm(q) for row in rows for q in (row['question1'], row['question2'])}


def post_json(route, payload, timeout=180):
    request = urllib.request.Request(
        OLLAMA_BASE + route,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_ollama():
    try:
        with urllib.request.urlopen(OLLAMA_BASE + '/api/tags', timeout=5) as response:
            data = json.load(response)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            'Ollama is not reachable at 127.0.0.1:11434. '
            'Open another Terminal and run: ollama serve'
        ) from exc
    names = [item.get('name', '') for item in data.get('models', [])]
    if MODEL not in names and not any(s.split(':')[0] == MODEL for s in names):
        raise RuntimeError(
            f'Ollama model {MODEL!r} not found. Run: ollama pull {MODEL}. '
            f'Installed: {names}'
        )


def load_cache():
    out = {}
    if CACHE_FILE.exists():
        with CACHE_FILE.open(encoding='utf-8') as file:
            for line in file:
                try:
                    record = json.loads(line)
                    if record.get('model') == MODEL and isinstance(record.get('vector'), list):
                        out[record['text']] = np.array(record['vector'], dtype=np.float64)
                except (ValueError, KeyError, TypeError):
                    pass 
    return out


def embed_all(questions):
    cache = load_cache()
    missing = [q for q in questions if q not in cache]
    print(f'Unique questions: {len(questions)}; cached: {len(questions)-len(missing)}; '
          f'to embed: {len(missing)}', flush=True)
    if missing:
        with CACHE_FILE.open('a', encoding='utf-8') as file:
            for start in range(0, len(missing), BATCH_SIZE):
                batch = missing[start:start + BATCH_SIZE]
                try:
                    response = post_json('/api/embed', {
                        'model': MODEL,
                        'input': batch,
                        'truncate': True,
                    })
                except urllib.error.HTTPError as exc:
                    detail = exc.read().decode('utf-8', errors='replace')
                    raise RuntimeError(f'Ollama returned HTTP {exc.code}: {detail}') from exc
                vectors = response.get('embeddings')
                if not isinstance(vectors, list) or len(vectors) != len(batch):
                    raise RuntimeError('Unexpected /api/embed response; no matching embeddings')
                for text, values in zip(batch, vectors):
                    v = np.asarray(values, dtype=np.float64)
                    length = np.linalg.norm(v)
                    if v.ndim != 1 or not math.isfinite(length) or length == 0:
                        raise RuntimeError('Received an invalid embedding vector')
                    cache[text] = v / length 
                    file.write(json.dumps({'model': MODEL, 'text': text,
                                           'vector': cache[text].tolist()}) + '\n')
                file.flush()
                print(f'Embedded {min(start+BATCH_SIZE,len(missing))}/{len(missing)} '
                      f'new questions', flush=True)
    for q in questions:
        v = cache[q]
        size = np.linalg.norm(v)
        if size == 0:
            raise RuntimeError('Zero embedding vector')
        cache[q] = v / size
    return cache


def score_features(rows, vectors):
    return np.array([
        [float(np.clip(np.dot(vectors[a['question1']], vectors[a['question2']]), -1, 1))]
        for a in rows
    ], dtype=np.float64)


def evaluate(name, train, test, vector_map):
    x_train = score_features(train, vector_map)
    x_test = score_features(test, vector_map)
    y_train = np.array([int(r['label'] == 'SIMILAR') for r in train])
    y_test = np.array([int(r['label'] == 'SIMILAR') for r in test])

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, class_weight='balanced',
                           max_iter=1000, random_state=42),
    )
    model.fit(x_train, y_train)
    probs = model.predict_proba(x_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    print(f'\nMODEL: Nomic embeddings + Logistic Regression [{name}]')
    print('Training pairs:', len(train),
          '| Training label balance:', dict(Counter(r['label'] for r in train)))
    print('Accuracy:', round(accuracy_score(y_test, preds), 3))
    print('Precision:', round(precision_score(y_test, preds, zero_division=0), 3))
    print('Recall:', round(recall_score(y_test, preds, zero_division=0), 3))
    print('F1:', round(f1_score(y_test, preds, zero_division=0), 3))
    print('ROC-AUC:', round(roc_auc_score(y_test, probs), 3))
    print('Confusion matrix [TN FP / FN TP]:\n',
          confusion_matrix(y_test, preds, labels=[0, 1]))

    filename = ROOT / f'nomic_fresh117_predictions_{name}.csv'
    with filename.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'question1', 'question2', 'actual_label', 'cosine_similarity',
            'predicted_probability', 'predicted_label', 'correct',
        ])
        writer.writeheader()
        for row, feature, prob, pred, actual in zip(test, x_test, probs, preds, y_test):
            writer.writerow({
                'question1': row['question1'], 'question2': row['question2'],
                'actual_label': row['label'],
                'cosine_similarity': f'{feature[0]:.6f}',
                'predicted_probability': f'{prob:.6f}',
                'predicted_label': 'SIMILAR' if pred else 'NOT_SIMILAR',
                'correct': bool(pred == actual),
            })
    print('Saved predictions:', filename.name)


def main():
    test = load_pairs(TEST_FILE)
    trainings = {}
    for path in TRAINING_FILES:
        if not path.exists():
            if path.name == 'training_pairs_ready.csv':
                print('Optional original 480-pair file not found; skipping original comparison.')
                continue
            raise FileNotFoundError(f'Missing required expanded training file: {path.name}')
        trainings['original' if 'ready' in path.name else 'expanded'] = load_pairs(path)
    print('Fresh test pairs:', len(test),
          '| test labels:', dict(Counter(r['label'] for r in test)))
    if len(test) != 117:
        print('WARNING: expected 117 usable test pairs; please check your CSV.')
    for name, train in trainings.items():
        overlap = question_set(train) & question_set(test)
        if overlap:
            raise ValueError(f'{len(overlap)} exact question strings shared by '
                             f'{name} training and fresh test; evaluation stopped')
        print(f'{name.title()} training: {len(train)} pairs; exact test overlap: 0')

    check_ollama()
    unique_texts = list(dict.fromkeys(
        question for rows in list(trainings.values()) + [test]
        for row in rows for question in (row['question1'], row['question2'])
    ))
    vectors = embed_all(unique_texts)
    print('\nFinal evaluation: fixed C=1.0, fixed threshold=0.50; no test-set tuning.')
    for name, train in trainings.items():
        evaluate(name, train, test, vectors)
    print('\nNOTE: These 117 labels are AI-assisted, not independent human ground truth.')
    print('NOTE: Models are evaluated without changing settings based on these results.')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, urllib.error.URLError) as exc:
        raise SystemExit(f'ERROR: {exc}')
