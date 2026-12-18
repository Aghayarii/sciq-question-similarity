"""Create unseen SciQ question-pair CANDIDATES for ChatGPT to review."""

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'candidate_pairs.csv'
OUTPUT = ROOT / 'fresh_test_candidates.csv'
SEED = 20261208
RNG = random.Random(SEED)
TARGETS = {
    'shared_answer_candidate': 80,
    'hard_different_answer_candidate': 30,
    'easy_different_answer_candidate': 10,
}
REQUIRED_EXCLUSION_FILES = (
    'training_pairs_expanded.csv',
    'new_test_review.csv',
    'sciq_278_training_candidates.csv',
)
STOP = set(('a an the and or of in on at to for from by with what which who whose '
            'where when why how is are was were be been being do does did can could '
            'would should may might will have has had it its this that these those '
            'as into through over under after before than then both also all any '
            'some about based called known name type types kind kinds one two '
            'three first second following refers refer occur occurs formed form '
            'happens happen mean means between they them we our many much such '
            'during across due according give identify describe explain').split())


def norm(text):
    return re.sub(r'\s+', ' ', (text or '').strip().casefold())


def terms(text):
    return {w for w in re.findall(r'[a-z0-9]+', text.casefold())
            if len(w) >= 2 and w not in STOP}


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fail(message):
    raise SystemExit('ERROR: ' + message)


for path in [SOURCE] + [ROOT / p for p in REQUIRED_EXCLUSION_FILES]:
    if not path.is_file():
        fail(f'Missing {path.name}. Run this inside your project folder and '
             'confirm the improved training dataset exists.')
if OUTPUT.exists():
    fail(f'{OUTPUT.name} already exists. Will not overwrite it.')

#exclude EVERY question that appears in ANY other pair-containing CSV in this
#folder.
blocked = set()
blocked_files = []
for path in sorted(ROOT.glob('*.csv')):
    if path.name in {SOURCE.name, OUTPUT.name}:
        continue
    try:
        with path.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {'question1', 'question2'}.issubset(reader.fieldnames):
                continue
            n = 0
            for row in reader:
                for col in ('question1', 'question2'):
                    key = norm(row.get(col))
                    if key:
                        blocked.add(key)
                        n += 1
            blocked_files.append((path.name, n))
    except (OSError, UnicodeError, csv.Error) as exc:
        fail(f'Could not inspect {path.name}: {exc}')

questions = {}
answer_votes = defaultdict(Counter)
source_pairs = []
for row in read_rows(SOURCE):
    try:
        q1, q2 = row['question1'].strip(), row['question2'].strip()
        ans = norm(row['shared_answer'])
    except (KeyError, AttributeError):
        fail('candidate_pairs.csv needs question1, question2, shared_answer columns.')
    a, b = norm(q1), norm(q2)
    if not a or not b or not ans or a == b:
        continue
    if a not in blocked:
        questions.setdefault(a, q1)
        answer_votes[a][ans] += 1
    if b not in blocked:
        questions.setdefault(b, q2)
        answer_votes[b][ans] += 1
    if a not in blocked and b not in blocked:
        source_pairs.append((a, b, ans))

#Exclude ambiguous answer mappings.
answers = {q: next(iter(v)) for q, v in answer_votes.items() if len(v) == 1}
questions = {q: text for q, text in questions.items() if q in answers}
source_pairs = [(a, b, ans) for a, b, ans in source_pairs
                if a in questions and b in questions and answers[a] == answers[b] == ans]
tokens = {q: terms(text) for q, text in questions.items()}


def overlap(a, b):
    x, y = tokens[a], tokens[b]
    return len(x & y) / max(1, len(x | y))


selected = []
used = set()
counts = Counter()
used_answers = set()


def add(a, b, kind, score):
    if a == b or a in used or b in used or a not in questions or b not in questions:
        return False
    selected.append({
        'question1': questions[a], 'question2': questions[b],
        'answer1': answers[a], 'answer2': answers[b],
        'candidate_type': kind, 'word_overlap': f'{score:.3f}',
        'human_label': '', 'assistant_reason': '',
        'label_source': '',
    })
    used.update((a, b))
    counts[kind] += 1
    return True


seen_pairs = set()
natural = []
for a, b, ans in source_pairs:
    key = tuple(sorted((a, b)))
    if key in seen_pairs:
        continue
    seen_pairs.add(key)
    sim = overlap(a, b)
    if 0.04 <= sim < 0.92:
        natural.append((a, b, ans, sim))
RNG.shuffle(natural)
for lower, upper, budget in [(0.25, 0.92, 38), (0.11, 0.25, 28), (0.04, 0.11, 14)]:
    pool = [r for r in natural if lower <= r[3] < upper]
    group_count = 0
    for require_new_answer in (True, False):
        for a, b, ans, sim in pool:
            if group_count >= budget:
                break
            if require_new_answer and ans in used_answers:
                continue
            if add(a, b, 'shared_answer_candidate', sim):
                group_count += 1
                used_answers.add(ans)
        if group_count >= budget:
            break
for a, b, ans, sim in sorted(natural, key=lambda r: (-r[3], r[2])):
    if counts['shared_answer_candidate'] >= TARGETS['shared_answer_candidate']:
        break
    if add(a, b, 'shared_answer_candidate', sim):
        used_answers.add(ans)

#uncommon science words in common.
inverted = defaultdict(list)
for q, ts in tokens.items():
    if q not in used:
        for t in ts:
            inverted[t].append(q)
keys = list(questions)
RNG.shuffle(keys)
for min_score in (0.22, 0.14, 0.08):
    for a in keys:
        if counts['hard_different_answer_candidate'] >= TARGETS['hard_different_answer_candidate']:
            break
        if a in used:
            continue
        candidates = set()
        ts = sorted((t for t in tokens[a] if 2 <= len(inverted[t]) <= 300),
                    key=lambda t: len(inverted[t]))[:8]
        for t in ts:
            items = inverted[t]
            candidates.update(RNG.sample(items, min(120, len(items))))
        best = None
        for b in candidates:
            if a == b or b in used or answers[a] == answers[b]:
                continue
            score = overlap(a, b)
            if min_score <= score < 0.88 and (best is None or score > best[0]):
                best = (score, b)
        if best:
            add(a, best[1], 'hard_different_answer_candidate', best[0])

remaining = [q for q in keys if q not in used]
for threshold in (0.02, 0.10):
    for a in remaining:
        if counts['easy_different_answer_candidate'] >= TARGETS['easy_different_answer_candidate']:
            break
        if a in used:
            continue
        for _ in range(100):
            b = RNG.choice(remaining)
            if b == a or b in used or answers[a] == answers[b]:
                continue
            score = overlap(a, b)
            if score <= threshold and add(a, b, 'easy_different_answer_candidate', score):
                break

RNG.shuffle(selected)
with OUTPUT.open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'question1', 'question2', 'answer1', 'answer2', 'candidate_type',
        'word_overlap', 'human_label', 'assistant_reason', 'label_source'])
    writer.writeheader()
    writer.writerows(selected)

print('Excluded question strings:', len(blocked))
print('Checked existing pair files:', len(blocked_files))
print('Eligible unused SciQ question strings:', len(questions))
for category, target in TARGETS.items():
    print(f'{category}: {counts[category]}/{target}')
print('Total candidates:', len(selected))
print('Saved:', OUTPUT.name)
print('IMPORTANT: no labels have been assigned. Candidate categories are not ground truth.')
print('Send fresh_test_candidates.csv to ChatGPT for individual AI-assisted review.')
if len(selected) < sum(TARGETS.values()):
    print('WARNING: Fewer than 120 suitable pairs were available. Do not pad with duplicates.')
