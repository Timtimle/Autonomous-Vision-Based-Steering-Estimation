import matplotlib.pyplot as plt
from pathlib import Path
import sys
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "DataSet" / "07012018"

labels = DATASET / "data.txt"
images = DATASET / "data"

print("Python:", sys.version.split()[0])
print("Dataset:", DATASET)

if not labels.is_file() or not images.is_dir():
    raise FileNotFoundError("Dataset path is incorrect")

with labels.open("r", encoding="utf-8-sig") as f:
    label_count = sum(1 for line in f if line.strip())

image_count = sum(
    1 for file in images.iterdir()
    if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

print("Labels:", label_count)
print("Images:", image_count)
print("Count match:", label_count == image_count)

# Read steering labels
angles = []
invalid = []
filenames = set()
duplicates = 0

with labels.open("r", encoding="utf-8-sig") as f:
    for line_no, line in enumerate(f, start=1):
        try:
            name, rest = line.strip().split(maxsplit=1)
            angle_text, timestamp = rest.split(",", 1)
            angle = float(angle_text)

            if not timestamp.strip():
                raise ValueError("Missing timestamp")

            if name in filenames:
                duplicates += 1

            filenames.add(name)
            angles.append(angle)

        except ValueError:
            invalid.append(line_no)

print("\n--- Steering labels ---")
print("Valid records:", len(angles))
print("Invalid records:", len(invalid))
print("Duplicate filenames:", duplicates)

if angles:
    print("Min:", min(angles))
    print("Max:", max(angles))
    print("Mean:", sum(angles) / len(angles))
    print("Zero:", angles.count(0.0))
    print("Large values (>360):", sum(abs(a) > 360 for a in angles))

# plt.figure(figsize=(10, 5))

# plt.hist(angles, bins=100, edgecolor="black")

# plt.axvline(0, color="red", linestyle="--", label="Zero")

# plt.title("Steering Angle Distribution")
# plt.xlabel("Steering Value")
# plt.ylabel("Number of Images")

# plt.legend()
# plt.grid(alpha=0.3)
# plt.tight_layout()
# plt.show()

dataset = Path(__file__).resolve().parent.parent / "DataSet" / "07012018"

with open(dataset / "data.txt", encoding="utf-8-sig") as f:
    rows = [line.strip() for line in f if line.strip()]

# Pick 6 samples evenly across the dataset
indices = [i * (len(rows) - 1) // 5 for i in range(6)]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for ax, idx in zip(axes.flat, indices):
    filename, info = rows[idx].split(maxsplit=1)
    angle = float(info.split(",", 1)[0])

    path = dataset / "data" / filename

    try:
        with Image.open(path) as img:
            img.load()
            width, height = img.size
            ax.imshow(img.convert("RGB"))

        ax.set_title(f"{filename} | Angle: {angle:.2f}")
        print(f"{filename}: {width} x {height}")

    except OSError as e:
        ax.set_title(f"Cannot read {filename}")
        print(f"Error reading {filename}: {e}")

    ax.axis("off")

plt.tight_layout()
plt.show()

#https://github.com/Rakshith-Ram/Steering_Angle_Prediction