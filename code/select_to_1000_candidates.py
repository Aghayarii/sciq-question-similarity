import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'candidate_pairs.csv'
BASE = ROOT / 'training_pairs_expanded.csv'
OUTPUT = ROOT / 'to_1000_candidates.csv'
SEED = 20261207 + 1000
RNG = random.Random(SEED)
TARGETS = {
    'shared_answer_candidate': 180,
    'hard_different_answer_candidate': 95,
    'easy_different_answer_candidate': 25,
}
STOP = set(('a an the and or of in on at to for from by with what which who whose '
            'where when why how is are was were be been being do does did can could '
            'would should may might will have has had it its this that these those '
            'as into through over under after before than then both also all any '
            'some about based called known name type types kind kinds one two '
            'three first second following refers refer occur occurs formed form '
            'happens happen mean means between they them we our many much such '
            'during across due according give identify describe explain').split())


def norm(s):
    return re.sub(r'\s+', ' ', (s or '').strip().casefold())


def terms(s):
    return {w for w in re.findall(r'[a-z0-9]+', (s or '').casefold())
            if len(w) >= 2 and w not in STOP}


def rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f'No CSV header in {path.name}')
        yield from reader


def fail(s):
    raise SystemExit('ERROR: ' + s)


for path in (SOURCE, BASE, ROOT / 'new_test_review.csv',
             ROOT / 'fresh_test_candidates.csv'):
    if not path.is_file():
        fail(f'Missing {path.name}. Put this script inside your sciq_simmilarity project folder.')
if OUTPUT.exists():
    fail(f'{OUTPUT.name} already exists. This script will not overwrite your earlier selection.')

base_rows = list(rows(BASE))
if len(base_rows) != 758:
    fail(f'{BASE.name} contains {len(base_rows)} rows, not the expected 758. '
         'Check which training dataset you are using before adding data.')

# Block question strings from ALL existing pair CSVs in the project folder,
# especially original training, reviewed candidates, pilot and test sets.
blocked = set()
blocked_sources = []
for path in sorted(ROOT.glob('*.csv')):
    if path.name in {SOURCE.name, OUTPUT.name}:
        continue
    try:
        with path.open('r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not {'question1', 'question2'}.issubset(reader.fieldnames):
                continue
            count = 0
            for row in reader:
                for col in ('question1', 'question2'):
                    q = norm(row.get(col))
                    if q:
                        blocked.add(q)
                        count += 1
            blocked_sources.append((path.name, count))
    except (OSError, UnicodeError, csv.Error) as e:
        fail(f'Unable to read {path.name}: {e}')

questions = {}
answer_votes = defaultdict(Counter)
source_pairs = []
for row in rows(SOURCE):
    q1, q2 = (row.get('question1') or '').strip(), (row.get('question2') or '').strip()
    ans = norm(row.get('shared_answer'))
    a, b = norm(q1), norm(q2)
    if not a or not b or a == b or not ans:
        continue
    if a not in blocked:
        questions.setdefault(a, q1)
        answer_votes[a][ans] += 1
    if b not in blocked:
        questions.setdefault(b, q2)
        answer_votes[b][ans] += 1
    if a not in blocked and b not in blocked:
        source_pairs.append((a, b, ans))

# Accept only questions with an unambiguous correct-answer mapping.
answers = {q: next(iter(c)) for q, c in answer_votes.items() if len(c) == 1}
questions = {q: text for q, text in questions.items() if q in answers}
source_pairs = [(a, b, ans) for a, b, ans in source_pairs
                if a in questions and b in questions and answers[a] == answers[b] == ans]
tokens = {q: terms(text) for q, text in questions.items()}


def overlap(a, b):
    x, y = tokens[a], tokens[b]
    return len(x & y) / max(1, len(x | y))


selected = []
used_questions = set()
used_answers = set()
counts = Counter()


def add(a, b, kind, score):
    if a == b or a in used_questions or b in used_questions:
        return False
    if a not in questions or b not in questions:
        return False
    selected.append({
        'pair_id': f'T1000_{len(selected)+1:04d}',
        'question1': questions[a], 'question2': questions[b],
        'answer1': answers[a], 'answer2': answers[b],
        'candidate_type': kind, 'word_overlap': f'{score:.3f}',
        'assistant_label': '', 'assistant_reason': '',
        'label_source': '',
    })
    counts[kind] += 1
    used_questions.update((a, b))
    return True


# Shared-answer questions are candidates for SIMILAR, never automatic labels.
natural = []
seen = set()
for a, b, ans in source_pairs:
    key = tuple(sorted((a, b)))
    if key in seen:
        continue
    seen.add(key)
    score = overlap(a, b)
    if 0.03 <= score < 0.96:
        natural.append((a, b, ans, score))
RNG.shuffle(natural)
# Emphasize reasonably worded similar questions without selecting only easy duplicates.
for lo, hi, budget in [(0.24, 0.96, 110), (0.10, 0.24, 55), (0.03, 0.10, 15)]:
    group = 0
    pool = [x for x in natural if lo <= x[3] < hi]
    for diversity_first in (True, False):
        for a, b, ans, score in pool:
            if group >= budget:
                break
            if diversity_first and ans in used_answers:
                continue
            if add(a, b, 'shared_answer_candidate', score):
                group += 1
                used_answers.add(ans)
        if group >= budget:
            break
# Backfill if a lexical bin did not have enough items.
for a, b, ans, score in sorted(natural, key=lambda x: (-x[3], x[2])):
    if counts['shared_answer_candidate'] >= TARGETS['shared_answer_candidate']:
        break
    if add(a, b, 'shared_answer_candidate', score):
        used_answers.add(ans)

# Hard candidates: high topic word overlap but different known correct answers.
inverted = defaultdict(list)
for key, ts in tokens.items():
    if key not in used_questions:
        for word in ts:
            inverted[word].append(key)
keys = list(questions)
RNG.shuffle(keys)
for minimum in (0.22, 0.13, 0.06):
    if counts['hard_different_answer_candidate'] >= TARGETS['hard_different_answer_candidate']:
        break
    for a in keys:
        if counts['hard_different_answer_candidate'] >= TARGETS['hard_different_answer_candidate']:
            break
        if a in used_questions:
            continue
        interesting = sorted((t for t in tokens[a] if 2 <= len(inverted[t]) <= 350),
                             key=lambda t: len(inverted[t]))[:8]
        candidates = set()
        for t in interesting:
            pool = inverted[t]
            candidates.update(RNG.sample(pool, min(len(pool), 120)))
        best = None
        for b in sorted(candidates):
            if a == b or b in used_questions or answers[a] == answers[b]:
                continue
            score = overlap(a, b)
            if minimum <= score < 0.90 and (best is None or score > best[0]):
                best = (score, b)
        if best:
            add(a, best[1], 'hard_different_answer_candidate', best[0])

# Easy candidates: unrelated wording and distinct known answers.
remaining = [k for k in keys if k not in used_questions]
for maximum in (0.02, 0.10):
    for a in remaining:
        if counts['easy_different_answer_candidate'] >= TARGETS['easy_different_answer_candidate']:
            break
        if a in used_questions:
            continue
        for _ in range(120):
            b = RNG.choice(remaining)
            if b == a or b in used_questions or answers[a] == answers[b]:
                continue
            score = overlap(a, b)
            if score <= maximum and add(a, b, 'easy_different_answer_candidate', score):
                break

RNG.shuffle(selected)
# Re-number after shuffling to make IDs stable and sequential in the review file.
for i, r in enumerate(selected, 1):
    r['pair_id'] = f'T1000_{i:04d}'

columns = ['pair_id', 'question1', 'question2', 'answer1', 'answer2',
           'candidate_type', 'word_overlap', 'assistant_label', 'assistant_reason',
           'label_source']
with OUTPUT.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(selected)

print('Current training pairs:', len(base_rows))
print('Extra usable labeled pairs needed to reach 1000:', 1000-len(base_rows))
print('Blocked exact question strings:', len(blocked))
print('Available eligible SciQ questions:', len(questions))
for k, target in TARGETS.items():
    print(f'{k}: {counts[k]}/{target}')
print('Total NEW unlabeled candidates:', len(selected))
print('Saved:', OUTPUT.name)
print('Label columns are blank: same/different answers do NOT determine similarity.')
print('Upload this CSV to ChatGPT for review BEFORE adding any pair to training.')
if len(selected) < 242:
    print('WARNING: Fewer than 242 candidates available. We need a different source or more examples.')
elif len(selected) < sum(TARGETS.values()):
    print('NOTE: Some category targets were short; review the actual mix.')
