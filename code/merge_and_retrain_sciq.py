
import csv
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_FILE = ROOT / 'training_pairs_ready.csv'
NEW_FILE = ROOT / 'sciq_278_training_candidates.csv'
TEST_FILE = ROOT / 'new_test_review.csv'
MODEL_FILE = ROOT / 'improve_from_scratch.py'
MERGED_FILE = ROOT / 'training_pairs_expanded.csv'
EXPANDED_MODEL_FILE = ROOT / 'improve_with_expanded_training.py'
VALID_LABELS = {'SIMILAR', 'NOT_SIMILAR'}


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path.name}. Put it beside this script.')
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f'{path.name} is empty or has no header.')
        return list(reader), reader.fieldnames


def norm(text):
    return ' '.join((text or '').casefold().split())


def pair_key(row):
    return tuple(sorted((norm(row['question1']), norm(row['question2']))))


def questions(row):
    return {norm(row['question1']), norm(row['question2'])}


def main():
    old, old_cols = read_csv(BASE_FILE)
    new, new_cols = read_csv(NEW_FILE)
    test, _ = read_csv(TEST_FILE)
    test_questions = {q for r in test for q in questions(r) if q}
    all_cols = list(dict.fromkeys(list(old_cols) + list(new_cols)))
    for required in ('question1', 'question2', 'human_label', 'label', 'label_source'):
        if required not in all_cols:
            all_cols.append(required)

    merged = []
    seen = {}
    stats = Counter()

    def add_row(row, origin):
        label = (row.get('human_label') or row.get('assistant_label') or row.get('label') or '').strip().upper()
        if label not in VALID_LABELS:
            stats[f'{origin}_unlabeled_skipped'] += 1
            return
        q1, q2 = norm(row['question1']), norm(row['question2'])
        if not q1 or not q2 or q1 == q2:
            stats[f'{origin}_empty_or_identical_skipped'] += 1
            return
        if q1 in test_questions or q2 in test_questions:
            stats[f'{origin}_test_question_overlap_skipped'] += 1
            return
        key = pair_key(row)
        if key in seen:
            stats[f'{origin}_duplicate_skipped'] += 1
            if seen[key] != label:
                stats[f'{origin}_conflicting_duplicate_skipped'] += 1
            return
        rec = {col: row.get(col, '') for col in all_cols}
        rec['human_label'] = label  #required by the existing training script; NOT necessarily human-verified.
        rec['label'] = label
        if origin == 'new':
            rec['label_source'] = row.get('label_source') or 'chatgpt_ai_assisted_not_human_verified'
        merged.append(rec)
        seen[key] = label
        stats[f'{origin}_included'] += 1

    for row in old:
        add_row(row, 'old')
    for row in new:
        add_row(row, 'new')

    if stats['old_test_question_overlap_skipped']:
        raise ValueError('Original training data overlaps test questions; inspect before proceeding.')
    if stats['new_included'] == 0:
        raise ValueError('No additional pairs were usable. Check labels, duplicates, and test overlap.')

    counts = Counter(r['human_label'] for r in merged)
    if len(counts) != 2:
        raise ValueError('Merged training data must contain both labels.')

    with MERGED_FILE.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=all_cols)
        writer.writeheader()
        writer.writerows(merged)

    print('\nMERGE RESULTS')
    print('Original training rows included:', stats['old_included'])
    print('Additional reviewed rows included:', stats['new_included'])
    print('Total training pairs:', len(merged))
    print('Label counts:', dict(counts))
    for name, count in sorted(stats.items()):
        if 'skipped' in name and count:
            print(f'{name}: {count}')
    print('Exact train/test question overlap: 0')
    print('Created:', MERGED_FILE.name)

    if not MODEL_FILE.is_file():
        print('\nModel script not found. You can still use the merged CSV.')
        print('Set TRAIN_FILE = "training_pairs_expanded.csv" in improve_from_scratch.py when available.')
        return

    source = MODEL_FILE.read_text(encoding='utf-8')
    train_regex = r'(?m)^TRAIN_FILE\s*=\s*[\'\"]training_pairs_ready\.csv[\'\"]\s*$'
    output_regex = r'(?m)^OUTPUT_FILE\s*=\s*[\'\"][^\'\"]+[\'\"]\s*$'
    source, n_train = re.subn(train_regex, "TRAIN_FILE = 'training_pairs_expanded.csv'", source, count=1)
    source, n_output = re.subn(output_regex, "OUTPUT_FILE = 'expanded_from_scratch_evaluation.csv'", source, count=1)
    if n_train != 1 or n_output != 1:
        raise RuntimeError('Could not adapt improve_from_scratch.py safely. The merged CSV is ready; manually change TRAIN_FILE in your model script.')

    EXPANDED_MODEL_FILE.write_text(source, encoding='utf-8')
    print('\nRunning the SAME model comparison on the expanded dataset...')
    print('New model script:', EXPANDED_MODEL_FILE.name)
    print('(Original improve_from_scratch.py is unchanged.)\n')
    subprocess.run([sys.executable, str(EXPANDED_MODEL_FILE)], cwd=str(ROOT), check=True)
    print('\nRemember: these test results are exploratory, and all new labels are AI-assisted.')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'\nERROR: {exc}', file=sys.stderr)
        sys.exit(1)
