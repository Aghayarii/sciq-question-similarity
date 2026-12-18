import csv
import json
import os
import urllib.request
from collections import Counter

INPUT_FILE = "new_training_candidates.csv"
OUTPUT_FILE = "new_training_labeled.csv"
MODEL = "qwen2.5:3b"
TARGET_TOTAL = None 
VALID_LABELS = ("SIMILAR", "NOT_SIMILAR", "UNSURE")


def label_pair(question1, question2):
    prompt = f"""You are assessing semantic equivalence of two science questions.

SIMILAR: The questions request essentially the SAME scientific information,
so a correct response to one would also answer the other. Different wording
or phrasing is fine.
NOT_SIMILAR: They request different information, even if they concern the
same topic, have similar vocabulary, or happen to share a short answer.
UNSURE: The wording is too ambiguous to judge reliably.

Examples:
Q1: What type of blood vessels carry blood away from the heart?
Q2: Which vessels transport blood from the heart to the body?
Label: SIMILAR

Q1: What is DNA made of?
Q2: Where is DNA located?
Label: NOT_SIMILAR

Q1: What is DNA's structure?
Q2: What wraps around histone proteins to form nucleosomes?
Label: NOT_SIMILAR

Q1: {question1}
Q2: {question2}

Return a JSON object with a label and a brief reason."""

    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": {
            "type": "object",
            "properties": {
                "label": {"type": "string", "enum": list(VALID_LABELS)},
                "reason": {"type": "string"},
            },
            "required": ["label", "reason"],
        },
        "options": {"temperature": 0, "num_predict": 120},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.load(response)
    parsed = json.loads(data["response"])
    label = str(parsed["label"]).strip().upper()
    if label not in VALID_LABELS:
        raise ValueError(f"Unexpected label: {label!r}")
    return label, str(parsed.get("reason", "")).strip()


def pair_key(row):
    return row["question1"].strip(), row["question2"].strip()


def main():
    with open(INPUT_FILE, newline="", encoding="utf-8") as f:
        candidates = list(csv.DictReader(f))
    if not candidates:
        raise ValueError("No candidates found")

    fieldnames = list(candidates[0])
    for extra in ("qwen_label", "qwen_reason"):
        if extra not in fieldnames:
            fieldnames.append(extra)

    processed = set()
    counts = Counter()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fieldnames:
                raise ValueError("Existing output columns differ; do not overwrite the output")
            for row in reader:
                processed.add(pair_key(row))
                counts[row["qwen_label"]] += 1

    target = len(candidates) if TARGET_TOTAL is None else min(TARGET_TOTAL, len(candidates))
    print(f"Saved already: {len(processed)}; target: {target}", flush=True)

    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if f.tell() == 0:
            writer.writeheader()

        for row in candidates:
            if len(processed) >= target:
                break
            key = pair_key(row)
            if key in processed:
                continue
            print(f"Labeling {len(processed) + 1}/{target}...", flush=True)
            try:
                label, reason = label_pair(*key)
            except (Exception, KeyboardInterrupt) as error:
                print(f"Stopped at current pair: {error}", flush=True)
                break
            output = {**row, "qwen_label": label, "qwen_reason": reason}
            writer.writerow(output)
            f.flush()
            processed.add(key)
            counts[label] += 1
            print(f"Saved: {label}", flush=True)

    print(f"Total saved: {len(processed)}", flush=True)
    print("Qwen label counts:", dict(counts), flush=True)
    print("File:", OUTPUT_FILE, flush=True)


if __name__ == "__main__":
    main()
