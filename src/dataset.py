import csv
import cv2
import torch

from pathlib import Path
from torch.utils.data import Dataset
from src.dip.preprocess import preprocess_image

class SteeringDataset(Dataset):
    def __init__(self, split = "train"):
        root = Path(__file__).resolve().parents[1]
        self.images = root / "DataSet/07012018/data"

        with (root / f"outputs/split_segmented/{split}.csv").open(encoding = 'utf-8-sig') as f:
            self.rows = list(csv.DictReader(f))


    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        img = cv2.imread(str(self.images / row["filename"]))
        if img is None:
            raise FileNotFoundError(row["filename"])

        image = preprocess_image(img)
        img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        img = torch.from_numpy(img.transpose((2, 0, 1))).float() / 255.0
        angle = torch.tensor(float(row["angle"]), dtype = torch.float32)

        return img, angle