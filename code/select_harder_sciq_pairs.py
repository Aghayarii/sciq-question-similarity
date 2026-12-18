import csv
import os
import random
import re
from collections import Counter, defaultdict

SEED = 20261207
INPUT = 'candidate_pairs.csv'
OUTPUT = 'new_training_candidates.csv'
TARGET_NATURAL = 100
TARGET_HARD = 120
TARGET_EASY = 60
rng = random.Random(SEED)
if os.path.exists(OUTPUT):
    raise SystemExit(f'{OUTPUT} already exists. Rename it before creating a new selection.')

STOPWORDS = set('''a an the and or of in on at to for from by with what which who whom whose where when why how is are was were be been being do does did can could should would may might will have has had you your their its it this that these those as into through over under after before than then both also all any some about based called known name type types kind kinds one two three first second following refers refer occur occurs formed form happens happen mean means between they them we our many much such during across due according give identify describe explain does not'''.split())


def norm(text):
    return ' '.join(text.lower().split())


def terms(text):
    return {w for w in re.findall(r'[a-z0-9]+', text.lower())
            if w not in STOPWORDS and len(w) >= 2}


def overlap(a, b):
    x, y = term_cache[a], term_cache[b]
    return len(x & y) / max(1, len(x | y))


blocked = set()
for file in ('training_pairs_ready.csv', 'training_pairs_draft.csv',
             'pilot_review.csv', 'new_test_review.csv', 'small_test_review.csv'):
    if not os.path.isfile(file):
        continue
    with open(file, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            for col in ('question1', 'question2'):
                if row.get(col):
                    blocked.add(norm(row[col]))

questions = {}
answer_counts = defaultdict(Counter)
source_pairs = []
with open(INPUT, newline='', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        q1, q2 = row['question1'].strip(), row['question2'].strip()
        answer = row['shared_answer'].strip()
        a, b = norm(q1), norm(q2)
        if not answer or a == b:
            continue
        for key, text in ((a, q1), (b, q2)):
            if key not in blocked:
                questions.setdefault(key, text)
                answer_counts[key][norm(answer)] += 1
        if a not in blocked and b not in blocked:
            source_pairs.append((a, b, norm(answer)))

# Every question must have a single unambiguous known correct answer.
answers = {key: next(iter(c)) for key, c in answer_counts.items()
           if len(c) == 1}
questions = {key: text for key, text in questions.items() if key in answers}
term_cache = {q: terms(text) for q, text in questions.items()}
source_pairs = [(a, b, ans) for a, b, ans in source_pairs
                if a in questions and b in questions and answers[a] == answers[b] == ans]

selected = []
used = set()
used_answers = set()


def add(a, b, kind, score):
    if a == b or a in used or b in used or a not in questions or b not in questions:
        return False
    selected.append({'question1': questions[a], 'question2': questions[b],
                     'answer1': answers[a], 'answer2': answers[b],
                     'candidate_type': kind, 'word_overlap': f'{score:.3f}',
                     'label': '', 'human_label': ''})
    used.update((a, b))
    return True


# Natural potentially similar questions (different SciQ originals, shared answer).
# Mix moderate and lower lexical overlap, with diverse shared-answer groups.
natural = []
seen = set()
for a, b, ans in source_pairs:
    key = tuple(sorted((a, b)))
    if key in seen:
        continue
    seen.add(key)
    score = overlap(a, b)
    if score < 0.04 or score >= 0.92:
        continue
    natural.append((a, b, ans, score))
rng.shuffle(natural)
priority = [x for x in natural if 0.12 <= x[3] < 0.75]
remaining = [x for x in natural if not (0.12 <= x[3] < 0.75)]
for require_new_answer in (True, False):
    for a, b, ans, score in priority + remaining:
        if len(selected) >= TARGET_NATURAL:
            break
        if require_new_answer and ans in used_answers:
            continue
        if add(a, b, 'shared_answer_candidate', score):
            used_answers.add(ans)
    if len(selected) >= TARGET_NATURAL:
        break
natural_count = len(selected)

# Search hard different-answer candidates by shared rare scientific vocabulary.
inverted = defaultdict(list)
for key, ts in term_cache.items():
    if key not in used:
        for token in ts:
            inverted[token].append(key)

keys = list(questions)
rng.shuffle(keys)
hard_count = 0
for minimum in (0.18, 0.10):
    if hard_count >= TARGET_HARD:
        break
    for a in keys:
        if hard_count >= TARGET_HARD:
            break
        if a in used:
            continue
        # Rare overlapping terms make useful hard-negative candidates.
        rare_terms = sorted((t for t in term_cache[a]
                             if 2 <= len(inverted[t]) <= 250),
                            key=lambda t: len(inverted[t]))[:7]
        candidates = set()
        for token in rare_terms:
            pool = inverted[token]
            if len(pool) > 100:
                candidates.update(rng.sample(pool, 100))
            else:
                candidates.update(pool)
        best = None
        for b in sorted(candidates):
            if b == a or b in used or answers[a] == answers[b]:
                continue
            score = overlap(a, b)
            if minimum <= score < 0.88 and (best is None or score > best[0]):
                best = (score, b)
        if best and add(a, best[1], 'hard_different_answer_candidate', best[0]):
            hard_count += 1

# Easy negatives: different answers, very little scientific word overlap.
remaining_keys = [key for key in questions if key not in used]
rng.shuffle(remaining_keys)
easy_count = 0
for max_overlap in (0.05, 0.12):
    if easy_count >= TARGET_EASY:
        break
    for a in remaining_keys:
        if easy_count >= TARGET_EASY:
            break
        if a in used:
            continue
        # Random unrelated-topic question candidates.
        for _ in range(200):
            b = rng.choice(remaining_keys)
            if b in used or a == b or answers[a] == answers[b]:
                continue
            score = overlap(a, b)
            if score <= max_overlap:
                if add(a, b, 'easy_different_answer_candidate', score):
                    easy_count += 1
                break

rng.shuffle(selected)
fields = ['question1', 'question2', 'answer1', 'answer2',
          'candidate_type', 'word_overlap', 'label', 'human_label']
with open(OUTPUT, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(selected)

print('Eligible unique SciQ questions:', len(questions))
print('Excluded questions from existing datasets:', len(blocked))
print('Natural shared-answer candidates:', natural_count, '/', TARGET_NATURAL)
print('Hard different-answer candidates:', hard_count, '/', TARGET_HARD)
print('Easy different-answer candidates:', easy_count, '/', TARGET_EASY)
print('Total new candidates:', len(selected))
print('Saved:', OUTPUT)
if len(selected) < TARGET_NATURAL + TARGET_HARD + TARGET_EASY:
    print('NOTE: Some category targets could not be filled; review available candidates.')
print('IMPORTANT: candidate_type is not a confirmed label. Label columns intentionally blank.')
