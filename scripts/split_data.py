import csv
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "DataSet/07012018/data.txt"
output = root / "outputs/split"
output.mkdir(parents = True, exist_ok = True)

rows = []

for line in source.read_text(encoding = "utf-8-sig").splitlines():
    if line.strip():
        filename, rest = line.strip().split(maxsplit = 1)
        angle, timestamp = rest.split(",", 1)
        rows.append([filename, float(angle), timestamp.strip()])

rows.sort(key = lambda x: x[2])

n = len(rows)
a, b = int(n * 0.70), int(n * 0.85)
gap = 100

splits = {
    "train" : rows[:a],
    "val" : rows[a + gap : b],
    "test" : rows[b + gap :]
}

for name, data in splits.items():
    with (output / f"{name}.csv").open("w", newline = "", encoding = "utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "angle", "timestamp"])
        writer.writerows(data)

    print(name, len(data))

#70, 15, 15, train, val, test