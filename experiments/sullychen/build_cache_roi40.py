import sys
import csv
import cv2
import torch
import numpy as np

from pathlib import Path
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor

root = Path("/kaggle/working/steering-project")
base = Path("/kaggle/input/datasets/timtimle")

sys.path.insert(0, str(root))

from src.dip.roi import crop_road

image_dir = base / "steering-angle-estimation-sullychen-dataset/DataSet/07012018/data"
split_dir = base / "steering-balanced-split"
cache_dir = root / "cache_roi40"

cache_dir.mkdir(parents=True, exist_ok=True)
cv2.setNumThreads(1)

assert image_dir.is_dir(), image_dir

# Load and preprocess an image
def load_image(row):
    img = cv2.imread(str(image_dir / row["filename"]))

    if img is None:
        raise FileNotFoundError(row["filename"])

    img, _ = crop_road(img, top=0.4)
    img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img.transpose(2, 0, 1)

# Build uint8 tensor cache
def build_cache(split, expected):
    with open(split_dir / f"{split}.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == expected, len(rows)

    images = np.empty(
        (len(rows), 3, 66, 200),
        dtype=np.uint8
    )

    angles = torch.tensor(
        [float(row["angle"]) for row in rows],
        dtype=torch.float32
    )

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, img in enumerate(tqdm(
            pool.map(load_image, rows),
            total=len(rows),
            desc=split
        )):
            images[i] = img

    path = cache_dir / f"{split}.pt"

    torch.save({
        "images": torch.from_numpy(images),
        "angles": angles
    }, path)

    print(f"Saved: {path}")
    print(f"Shape: {images.shape}")
    print(f"Size: {path.stat().st_size / 1024**3:.2f} GiB")

build_cache("train", 43301)
build_cache("val", 8150)

print("\nCache completed!")
