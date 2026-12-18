from pathlib import Path
from collections import Counter
import csv
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'code'))
import retrain_compare_1000 as original

ROOT = PROJECT_ROOT / 'data'
RESULTS_DIR = PROJECT_ROOT / 'results'
TRAIN=ROOT/'training_pairs_1000.csv'
TEST=ROOT/'sciq_test_300_provisional.csv'
SUMMARY=RESULTS_DIR/'sciq_1000_test300_comparison.csv'

def fail(message):
    raise RuntimeError(message)

def key(r):
    return tuple(sorted((original.norm(r['question1']), original.norm(r['question2']))))

def validate():
    for f in (TRAIN,TEST):
        if not f.exists():
            fail(f"Missing {f.name} in {ROOT}. Put this script beside your original Mac project's data files.")
    train=original.load_pairs(TRAIN)
    test=original.load_pairs(TEST)
    if len(train)!=1000 or len(test)!=300:
        fail(f'Expected 1,000 training and 300 test pairs; got {len(train)} and {len(test)}')
    train_questions=original.questions(train)
    test_questions=original.questions(test)
    collision=train_questions & test_questions
    if collision:
        fail(f'LEAKAGE: {len(collision)} test questions occur in training. Example: {next(iter(collision))!r}. STOP; rebuild test set.')
    train_keys=[key(r) for r in train]
    test_keys=[key(r) for r in test]
    if len(set(train_keys))!=1000:
        fail('Duplicate unordered pairs found within training set')
    if len(set(test_keys))!=300:
        fail('Duplicate unordered pairs found within 300-pair evaluation')
    if set(train_keys)&set(test_keys):
        fail('Duplicate pairs occur between training and test')
    print('Training 1000:',dict(Counter(r['label'] for r in train)))
    print('Test 300:',dict(Counter(r['label'] for r in test)))
    print('Exact train/test question overlap:',len(collision))
    print('TEST PROVENANCE: reused AI-assisted pairs plus 37 generated easy negatives.')
    print('IMPORTANT: Evaluate only as exploratory until labels are reviewed independently.')
    return train,test

def main():
    train,test=validate()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if SUMMARY.exists():
        fail(f'Will not overwrite existing {SUMMARY.name}; save or rename it first')
    base_show=original.show_results
    def save_300(name,rows,probabilities,threshold,filename):
        mapped=('character_1000_test300_predictions.csv' if 'Character' in name
                else 'nomic_1000_test300_predictions.csv')
        return base_show(name,rows,probabilities,threshold,mapped)
    original.show_results=save_300
    results=[original.train_character(train,test)]
    print('\nCharacter model completed. Evaluating Nomic via locally running Ollama ...')
    results.append(original.train_nomic(train,test))
    with SUMMARY.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['model','training_pairs','test_pairs','threshold','accuracy','precision','recall','f1','roc_auc'])
        writer.writeheader();writer.writerows(results)
    print('\nSaved:',SUMMARY)
    print('NOTE: Scores are for THIS exploratory 300-pair test; update slides with measured figures if used.')

if __name__=='__main__':
    try: main()
    except (FileNotFoundError,ValueError,RuntimeError,KeyError,csv.Error) as err:
        print('ERROR:',err,file=sys.stderr)
        sys.exit(1)
