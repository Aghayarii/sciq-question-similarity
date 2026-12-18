import csv
import json
import os
import random
import urllib.error
import urllib.request
from collections import Counter

INPUT_CSV = "new_training_labeled.csv"
OUTPUT_CSV = "gemma_comparison_20.csv"
MODEL = "gemma3:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
VALID_LABELS = {"SIMILAR", "NOT_SIMILAR", "UNSURE"}


def key(row):
    return (row["question1"].strip(), row["question2"].strip())


def pick_samples(rows):
    rng = random.Random(42)
    groups = [
        ("shared_answer_candidate", "NOT_SIMILAR", 14),
        ("shared_answer_candidate", "SIMILAR", 2),
        ("hard_different_answer_candidate", "NOT_SIMILAR", 4),
    ]
    selected, selected_keys = [], set()
    for kind, qwen_label, count in groups:
        pool = [r for r in rows if r.get("candidate_type") == kind
                and r.get("qwen_label") == qwen_label]
        rng.shuffle(pool)
        for row in pool[:count]:
            if key(row) not in selected_keys:
                selected.append(row)
                selected_keys.add(key(row))

    remaining = [r for r in rows if key(r) not in selected_keys]
    rng.shuffle(remaining)
    selected.extend(remaining[:max(0, 20 - len(selected))])
    return selected[:20]


def gemma_label(question1, question2):
    prompt = f"""Evaluate whether two SCIENCE QUESTIONS are semantically equivalent.

SIMILAR = both questions essentially ask for the same scientific fact or concept.
Minor changes in wording, examples, or context are acceptable if the answer
and what is being asked are essentially the same.
NOT_SIMILAR = the questions ask for different facts, relationships, mechanisms,
or properties, even when a short answer or important scientific words overlap.
UNSURE = meaningful ambiguity prevents a confident decision.

Examples:
Q1: What force attracts falling objects to the Earth?
Q2: Which force causes a ball to fall toward the ground?
Label: SIMILAR

Q1: What gas is taken in by plants during photosynthesis?
Q2: What gas is released from the blood into the lungs?
Label: NOT_SIMILAR

Judge only the wording and meaning of the two questions. Do not guess their
source or whether they were deliberately chosen to be positive or negative.

Q1: {question1}
Q2: {question2}

Return a JSON object: {{"label":"SIMILAR or NOT_SIMILAR or UNSURE", "reason":"one brief sentence"}}"""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": sorted(VALID_LABELS)},
                "reason": {"type": "string"},
            },
            "required": ["label", "reason"],
        },
        "options": {"temperature": 0, "num_predict": 140},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.load(response)
    parsed = json.loads(result["response"])
    label = str(parsed["label"]).strip().upper()
    if label not in VALID_LABELS:
        raise ValueError(f"Unexpected model label: {label!r}")
    return label, str(parsed.get("reason", "")).strip()


def main():
    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {INPUT_CSV}")
    required = {"question1", "question2", "candidate_type", "qwen_label"}
    if not required.issubset(rows[0]):
        raise ValueError(f"Missing input columns: {required - set(rows[0])}")

    sample = pick_samples(rows)
    fields = list(rows[0].keys())
    for field in ("gemma_label", "gemma_reason", "reviewed_label"):
        if field not in fields:
            fields.append(field)

    done = {}
    if os.path.exists(OUTPUT_CSV):
        with open(OUTPUT_CSV, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise ValueError("The existing comparison CSV has a different column layout")
            done = {key(r): r for r in reader}

    print(f"Already saved: {len(done)}; sample size: {len(sample)}", flush=True)
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0:
            writer.writeheader()
        for i, row in enumerate(sample, 1):
            if key(row) in done:
                continue
            print(f"Gemma labeling {i}/{len(sample)}...", flush=True)
            try:
                label, reason = gemma_label(row["question1"], row["question2"])
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError,
                    json.JSONDecodeError, KeyboardInterrupt) as exc:
                print(f"Stopped; previous comparisons are saved. Reason: {exc}", flush=True)
                break
            output = {**row, "gemma_label": label,
                      "gemma_reason": reason, "reviewed_label": ""}
            writer.writerow(output)
            f.flush()
            done[key(row)] = output
            print(f"Qwen: {row['qwen_label']} | Gemma: {label}", flush=True)

    chosen_done = [done[key(r)] for r in sample if key(r) in done]
    print(f"\nCompleted: {len(chosen_done)}/{len(sample)}", flush=True)
    print("Qwen:", dict(Counter(r["qwen_label"] for r in chosen_done)))
    print("Gemma:", dict(Counter(r["gemma_label"] for r in chosen_done)))
    print("Disagreements:", sum(r["qwen_label"] != r["gemma_label"] for r in chosen_done))
    print("Saved:", OUTPUT_CSV)
    print("NOTE: Model agreement alone does not establish correct labels.")


if __name__ == "__main__":
    main()
