from pathlib import Path
from collections import Counter
import csv,random,re
ROOT = Path(__file__).resolve().parent.parent / 'data'
SEED=20261208
OUT=ROOT/'sciq_test_300_provisional.csv'
# Preserve the existing, reported evaluation dataset.
if OUT.exists():
    raise SystemExit(f'{OUT.name} already exists. Move it aside only if intentionally rebuilding the test set.')

def rows(name):
    with (ROOT/name).open(newline='',encoding='utf-8-sig') as f: return list(csv.DictReader(f))
def norm(s):return ' '.join(str(s).strip().casefold().split())
def key(a,b):return tuple(sorted((norm(a),norm(b))))

def candidate(q1,q2,label,origin,annotation):
    return {'question1':q1.strip(),'question2':q2.strip(),'human_label':label,'label_source':annotation,'origin':origin,'review_status':'AI_assisted_not_human_verified'}

first=rows('fresh_test_evaluation_117.csv')
second=rows('new_test_answer_key.csv')
third=rows('sciq_1000_unused_labeled.csv')
base=[]
for r in first:
    base.append(candidate(r['question1'],r['question2'],r['human_label'],'previous_fresh_117','previous_AI_assisted_test'))
for r in second:
    label=r['suggested_label'].strip().upper()
    if label in {'SIMILAR','NOT_SIMILAR'}:
        base.append(candidate(r['question1'],r['question2'],label,'previous_test_100','previous_AI_suggested_label'))
for r in third:
    label=r['assistant_label'].strip().upper()
    if label in {'SIMILAR','NOT_SIMILAR'}:
        base.append(candidate(r['question1'],r['question2'],label,'unused_training_candidate','previous_AI_assisted_not_selected_for_training'))
assert len(base)==263, f'Expected 263 already-labeled pairs, got {len(base)}'
seen={key(r['question1'],r['question2']) for r in base}
assert len(seen)==263

#########

stop=set('the a an of to in on by for that which what where who how does do is are was were from and or can as one two with it this its at into called a these those'.split())
def words(s):return {w for w in re.findall(r'[a-z]+',norm(s)) if w not in stop and len(w)>2}
random.seed(SEED)
pool=list(range(len(first)))
random.shuffle(pool)
paired=[];used=set()
for i in pool:
    if i in used:continue
    q1=first[i]['question1']; ans1=norm(first[i]['answer1']); w1=words(q1)
    options=[]
    for j in pool:
        if j==i or j in used:continue
        q2=first[j]['question1']; ans2=norm(first[j]['answer1']);w2=words(q2)
        if not ans1 or not ans2 or ans1==ans2:continue
        sim=len(w1&w2)/max(1,len(w1|w2))
        if sim!=0:continue
        if key(q1,q2) in seen:continue
        options.append((j,q2,ans2))
    if not options:continue
    j,q2,ans2=options[0]
    paired.append(candidate(q1,q2,'NOT_SIMILAR','new_cross_question_candidate','heuristic_different_answers_needs_manual_review'))
    paired[-1]['review_status']='REQUIRES_MANUAL_REVIEW_before_final_submission'
    used.update((i,j));seen.add(key(q1,q2))
    if len(paired)>=37:break
assert len(paired)==37, f'Need 37 cross pairs, got {len(paired)}'
output=base+paired
random.Random(SEED).shuffle(output)
assert len(output)==300
known_train=[]
for name in ('sciq_242_to_reach_1000.csv','sciq_278_training_candidates.csv'):
    known_train.extend(rows(name))
known_questions={norm(r[c]) for r in known_train for c in ('question1','question2')}
qtest={norm(r[c]) for r in output for c in ('question1','question2')}
intersection=known_questions & qtest
if intersection:raise RuntimeError(f'Found {len(intersection)} test questions present in known training subset!')
with OUT.open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=['test_id','question1','question2','human_label','label_source','origin','review_status'])
    writer.writeheader()
    for n,r in enumerate(output,1):writer.writerow(dict(test_id=f'T300_{n:03}',**r))
print('Wrote',OUT)
print('Counts',dict(Counter(r['human_label'] for r in output)))
print('Sources',dict(Counter(r['origin'] for r in output)))
print('Known 520 training subset question overlap:',len(intersection))
print('WARNING: 37 cross-pair labels are provisional. Other existing labels AI-assisted.')
print('WARNING: Actual complete 1000-pair training overlap check MUST be performed on Mac.')
