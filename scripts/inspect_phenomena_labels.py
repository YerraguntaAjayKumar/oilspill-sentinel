import json
import glob
import collections
import os

counter = collections.Counter()
examples = {}

files = glob.glob(r"data\raw\lookalike_phenomena\json\*.json")

for f in files:
    with open(f, encoding="utf-8") as file:
        data = json.load(file)

    for shape in data.get("shapes", []):
        label = shape.get("label", "UNKNOWN")
        counter[label] += 1
        examples.setdefault(label, os.path.basename(f))

print("JSON files:", len(files))
print()
print("Class | Count | Example JSON")
print("-" * 70)

for label, count in counter.most_common():
    print(f"{label:5} | {count:5} | {examples[label]}")
