import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'training_pairs_expanded.csv'
NEW = ROOT / 'sciq_242_to_reach_1000.csv'
TESTS = [ROOT / 'new_test_review.csv', ROOT / 'fresh_test_candidates.csv']
OUTPUT = ROOT / 'training_pairs_1000.csv'
VALID = {'SIMILAR', 'NOT_SIMILAR'}


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path.name} in {ROOT}')
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or not {'question1','question2'} <= set(reader.fieldnames):
            raise ValueError(f'{path.name} must contain question1 and question2 columns')
        return list(reader), list(reader.fieldnames)


def norm(s):
    return ' '.join((s or '').casefold().strip().split())


def key(row):
    return tuple(sorted((norm(row['question1']), norm(row['question2']))))


def get_label(row):
    labels = [str(row.get(k, '')).strip().upper() for k in ('assistant_label','human_label','label') if row.get(k, '').strip()]
    labels = [lab for lab in labels if lab != 'UNSURE']
    if not labels or len(set(labels)) != 1 or labels[0] not in VALID:
        raise ValueError(f"Missing or conflicting labels for pair {row.get('pair_id','(unknown)')}")
    return labels[0]


def main():
    if OUTPUT.exists():
        raise FileExistsError(f'{OUTPUT.name} already exists. Check it before overwriting.')
    old, old_cols=read_csv(BASE)
    added, new_cols=read_csv(NEW)
    if len(old)!=758 or len(added)!=242:
        raise ValueError(f'Expected 758 old + 242 new pairs, got {len(old)} + {len(added)}')

    protected=set()
    for testfile in TESTS:
        testrows, _=read_csv(testfile)
        for r in testrows:
            protected.add(norm(r['question1']))
            protected.add(norm(r['question2']))

    all_cols=list(dict.fromkeys(old_cols + new_cols + ['human_label','label','label_source']))
    seen_pairs=set()
    old_q=set()
    result=[]

    for source, rows in [('original',old),('new',added)]:
        for r in rows:
            a,b=norm(r['question1']),norm(r['question2'])
            if not a or not b or a==b:
                raise ValueError(f'Invalid or identical questions in {source} pair: {r.get("pair_id","")}')
            if a in protected or b in protected:
                raise ValueError(f'Test-set question leakage in {source} pair: {r.get("pair_id","")}')
            p=key(r)
            if p in seen_pairs:
                raise ValueError(f'Duplicate unordered training pair in {source}: {r.get("pair_id","")}')
            if source=='new' and (a in old_q or b in old_q):
                raise ValueError(f'Question overlap with previous training data: {r.get("pair_id","")}')
            label=get_label(r)
            data={col:r.get(col,'') for col in all_cols}
            data['label']=data['human_label']=label
            if source=='new':
                data['label_source']='chatgpt_ai_assisted_not_human_verified'
            result.append(data)
            seen_pairs.add(p)
            if source=='original': old_q.update((a,b))

    if len(result)!=1000:
        raise ValueError(f'Expected exactly 1000 final rows, got {len(result)}')

    with OUTPUT.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=all_cols)
        writer.writeheader();writer.writerows(result)
    print('SUCCESS: 1,000 unique training pairs')
    print('Old:',len(old),'New:',len(added))
    print('Label balance:',dict(Counter(r['label'] for r in result)))
    print('Exact train/test question overlap: 0 (against both existing test files)')
    print('Saved:',OUTPUT.name)
    print('IMPORTANT: AI-assisted labels are not independently human verified.')

if __name__=='__main__':
    try: main()
    except (FileNotFoundError,FileExistsError,ValueError,csv.Error) as e:
        print('ERROR:',e,file=sys.stderr)
        sys.exit(1)
