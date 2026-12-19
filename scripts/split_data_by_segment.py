import csv
import random
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old = root / "outputs/split"
new = root / "outputs/split_segmented"
new.mkdir(parents=True, exist_ok=True)

def read(name):
    with open(old / f"{name}.csv", encoding = "utf-8-sig") as f:
        return list(csv.DictReader(f))

def group(angle):
    angle = abs(float(angle))

    if angle < 2:
        return 0

    if angle < 10:
        return 1

    if angle < 30:
        return 2

    return 3

def count(rows):
    res = [0] * 4

    for row in rows:
        res[group(row["angle"])] += 1

    return res

#group consecutive frames into segments of 500
blocks = []

for source in ["train", "val"]:
    rows = read(source)
    rows.sort(key = lambda r : (
        r["timestamp"].rsplit(":", 1)[0],
        int(r["timestamp"].rsplit(":", 1)[1])
    ))

    for i in range(0, len(rows), 500):
        part = rows[i : i + 500]
        blocks.append((
            source, part,
            count(part),
            count(part[:50]),
            count(part[-50:])
        ))

# Search for a balanced segment assigment
rng = random.Random(42)
n_val = round(len(blocks) * 0.175)
best_score = float("inf")
best_ids = set()

for _ in range(10000):
    val_ids = set(rng.sample(range(len(blocks)), n_val))
    counts = [[0] * 4 for _ in range(2)]

    for i, block in enumerate(blocks):
        side = int(i in val_ids)

        for k in range(4):
            counts[side][k] += block[2][k]

        if i > 0:
            changed = (i in val_ids) != (i - 1 in val_ids)
            adjacent = block[0] == blocks[i - 1][0]

            if changed and adjacent:
                for k in range(4):
                    counts[side][k] -= block[3][k]
                    counts[1 - side][k] -= blocks[i - 1][4][k]
            
    train_n = sum(counts[0])
    val_n = sum(counts[1])

    diff = [
        abs(counts[0][k] / train_n - counts[1][k] / val_n)
        for k in range(4)
    ]

    removed = 1 - (train_n + val_n) / 54151
    score = (
        max(diff)
        + 0.3 * sum(diff)
        + 0.5 * abs(val_n / (train_n + val_n) - 0.175)
        + 0.1 * removed
    )

    if score < best_score:
        best_score = score
        best_ids = val_ids.copy()

#remove nearby frames at Train/val boundaries
res = {"train" : [], "val" : []}

for i, block in enumerate(blocks):
    source, rows = block[:2]
    is_val = i in best_ids

    left = (
        i > 0
        and blocks[i - 1][0] == source
        and ((i - 1 in best_ids) != is_val)
    )

    right = (
        i + 1 < len(blocks)
        and blocks[i + 1][0] == source
        and ((i + 1 in best_ids) != is_val)
    )

    start = 50 if left else 0
    end = len(rows) - (50 if right else 0)

    name = "val" if is_val else "train"
    res[name].extend(rows[start:end])

#Save new splits and print angle distribution
for name, rows in res.items():
    with open(new / f"{name}.csv", "w", newline = "", encoding = "utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames = ["filename", "angle", "timestamp"])
        writer.writeheader()
        writer.writerows(rows)

    percentages = [100 * x / len(rows) for x in count(rows)]
    print(f"{name}: {len(rows)} images")
    print("Angle groups : ", [round(x, 2) for x in percentages])

#Keep the original test split unchanged
shutil.copy2(old / "test.csv", new / "test.csv")

print("Done") # (0 - 2, 2 - 10, 10 - 30, 30+)
