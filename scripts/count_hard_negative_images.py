import json
import glob
import collections
import os

wanted = {"BS", "LWA", "WS", "POW", "IW"}

files = glob.glob(r"data\raw\lookalike_phenomena\json\*.json")

images = set()
counts = collections.Counter()

for f in files:
    with open(f, encoding="utf-8") as file:
        data = json.load(file)

    labels_in_file = set()

    for shape in data.get("shapes", []):
        label = shape.get("label")

        if label in wanted:
            counts[label] += 1
            labels_in_file.add(label)

    if labels_in_file:
        images.add(os.path.splitext(os.path.basename(f))[0])

print("Selected annotations:", sum(counts.values()))
print("Unique images:", len(images))
print()
print("By class:")

for label, count in counts.most_common():
    print(f"{label}: {count}")
