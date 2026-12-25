"""Read only the reviewed model, notebook definitions and recorded measurements."""
import ast
import base64
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from src.dip.preprocess import preprocess_image
from src.dip.roi import crop_road
from src.model import NvidiaSobelCNN

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures_pub"
SAMPLES = ROOT / "docs/figures/samples"
PUBLIC = ("public_3cam_scratch", "public_3cam_sobel", "sobel_recovery", "nvidia_sobel_recovery")
PAIRS = ("control", "unsharp", "roi40", "roi40_leaky")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def reviewed(path, digest):
    text = (ROOT / path).read_text(encoding="utf8")
    require(hashlib.sha256(text.encode()).hexdigest() == digest,
            f"{path} changed. Review scientific annotations and extracted code before rebuilding.")
    return text


# Only audited definitions are executed. Never start the server or run training cells.
DRIVE = ast.parse(reviewed("drive.py", "c6444461bd31c8536ec367a5117fb344874ceed952f9a2772f8b2eaa6174745d"))
BOOK = json.loads(reviewed("experiments/steer-train.ipynb",
                           "e38693070947862af194e8714a43b3a68ab7387b932a02db5f15a6a6dbb0a18b"))
CELLS = {c["id"]: "".join(c["source"]) for c in BOOK["cells"] if c["cell_type"] == "code"}


def definition(tree, name):
    return next(n for n in tree.body if getattr(n, "name", None) == name)


def run_nodes(nodes, env):
    exec(compile(ast.Module(nodes, type_ignores=[]), "<reviewed definitions>", "exec"), env)


def control():
    fn = definition(DRIVE, "telemetry")
    interp, = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "np.interp"]
    x, y = [ast.literal_eval(z) for z in interp.args[1:]]
    require(all(a < b for a, b in zip(x, x[1:])) and len(x) == len(y), "speed map")
    return x, y


def split():
    tree = ast.parse(CELLS["split"])
    blocks, = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "np.array_split"]
    loop, = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and ast.unparse(n.target) == "(i, indices)"]
    roles = []
    for i in range(ast.literal_eval(blocks.args[1])):
        env = {"i": i}
        run_nodes([loop.body[0]], env)
        roles.append(env["split"])
    require([roles.count(s) for s in ("train", "val", "test")] == [14, 3, 3], roles)
    return roles


def read_image(name):
    path = SAMPLES / name
    image = cv2.imread(str(path))
    require(image is not None and image.shape == (160, 320, 3), str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def trace():
    model = NvidiaSobelCNN().eval()
    path = ROOT / "simulator_experiments" / PUBLIC[-1] / "best_model.pth"
    require(hashlib.sha256(path.read_bytes()).hexdigest() ==
            "88d64738e209e229ba798838e7502209dc0586ba02cfabc9353821d2fb4f4c24", "checkpoint")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    stages = [*model.features, *model.regressor]
    require(list(map(type, stages)) == [nn.Conv2d, nn.ELU]*5 + [nn.Flatten] +
            [nn.Linear, nn.ELU]*3 + [nn.Linear], "network order")
    layers, inputs = [], []

    def record(layer, args, output):
        if not inputs:
            inputs.append(args[0])
        if not isinstance(layer, nn.ELU):
            layers.append((layer, tuple(output.shape[1:]), sum(p.numel() for p in layer.parameters())))

    for layer in stages:
        layer.register_forward_hook(record)
    env = dict(torch=torch, cv2=cv2, np=np, model=model, crop_road=crop_road, base64=base64)
    run_nodes([definition(DRIVE, "predict")], env)
    name = "011290.jpg"
    angle = env["predict"](base64.b64encode((SAMPLES / name).read_bytes()))
    require(abs(angle + 0.101942) < 1e-5, angle)
    original = read_image(name)
    roi, row = crop_road(original)
    rgb = preprocess_image(original)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float()/255
    require(row == 40 and torch.equal(x, inputs[0][:, :3]), "RGB preprocessing")
    gray = .299*x[:, :1] + .587*x[:, 1:2] + .114*x[:, 2:3]
    k = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4
    require(torch.equal(torch.stack((k, k.T))[:, None], model.sobel), "Sobel kernels")
    g = F.conv2d(F.pad(gray, (1,)*4, mode="replicate"), model.sobel)
    edge = g.square().sum(1, keepdim=True).sqrt().clamp(0, 1)
    require(torch.equal(inputs[0][:, 3:], edge), "Conv1 edge plane differs")
    require([v for _, v, _ in layers] == [(24, 31, 98), (36, 14, 47), (48, 5, 22),
            (64, 3, 20), (64, 1, 18), (1152,), (100,), (50,), (10,), (1,)], "shapes")
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(total == sum(n for _, _, n in layers) == 252819, "parameters")
    require([(m.kernel_size, m.stride, m.padding) for m, _, _ in layers[:5]] ==
            [((5, 5), (2, 2), (0, 0))]*3 + [((3, 3), (1, 1), (0, 0))]*2, "encoder")
    print(type(model).__name__, total, angle, "RGB and Conv1 edge identical")
    return SimpleNamespace(planes=[original, roi, rgb, *g[0].abs().numpy(), edge[0, 0].numpy()],
                           row=row, layers=layers, total=total, shape=tuple(inputs[0].shape[1:]))


def recovery():
    with (SAMPLES / "recording.csv").open(encoding="utf-8-sig") as file:
        row, = csv.DictReader(file)
    y = float(row["steering"])
    cameras = ("left", "center", "right")
    require(len({row[c].split("_", 1)[1] for c in cameras}) == 1, "camera timestamps")
    views = [preprocess_image(read_image(row[c])) for c in cameras]
    offset = ast.literal_eval(ast.parse(CELLS["cameras"]).body[0].value)
    labels = np.clip([y + offset, y, y - offset], -1, 1)
    env = dict(np=np, cv2=cv2, torch=torch, Dataset=Dataset)
    run_nodes([definition(ast.parse(CELLS[c]), name) for c, name in
               [("dataset", "CachedDataset"), ("recovery", "RecoveryDataset")]], env)
    cls = env["RecoveryDataset"]
    dataset = cls.__new__(cls)  # Bypass the Kaggle cache, call the original __getitem__.
    dataset.images, dataset.labels = views, labels.astype("float32")
    dataset.center, dataset.recovery = [False, True, False], True
    dx = -14

    def example(flip):
        draws = iter([0., 0. if flip else .99])
        env["random"] = SimpleNamespace(randint=lambda a, b: dx, random=draws.__next__)
        img, label = dataset[1]
        return (img.permute(1, 2, 0)*255).round().byte().numpy(), label.item()

    translated, a = example(False)
    reflected, b = example(True)
    expected = np.pad(views[1][:, -dx:], ((0, 0), (0, -dx), (0, 0)), mode="edge")
    require(np.array_equal(expected, translated) and np.array_equal(expected[:, ::-1], reflected)
            and np.allclose([a, b], [y + dx*.01, -(y + dx*.01)]), "augmentation")
    return views + [views[1], translated, reflected], [*labels, y, a, b], offset, dx


def records():
    sim, paired = {}, {k: {} for k in PAIRS}
    for folder in ("simulator_experiments", "steering-dip"):
        paths = sorted((ROOT / folder).glob("*/history.csv"))
        require(len(paths) == (8 if folder == "simulator_experiments" else 20), folder)
        for path in paths:
            name = path.parent.name
            with path.open() as f:
                data = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]
            require(data and all(r["epoch"] == i and np.isfinite(list(r.values())).all()
                                 for i, r in enumerate(data, 1)), path)
            if folder == "simulator_experiments":
                for r in data:
                    require(abs((r["straight_mae"]+r["turn_mae"])/2-r["balanced_mae"]) < 1e-7, path)
                sim[name] = data
            else:
                condition, seed = name.rsplit("_seed", 1)
                if condition in paired:
                    paired[condition][int(seed)] = min(r["val_mae"] for r in data)
    require(all(set(d) == {42, 123, 2026, 3407} for d in paired.values()), "paired histories")
    selected = [min(sim[k], key=lambda r: r["balanced_mae"]) for k in PUBLIC]
    require([r["epoch"] for r in selected] == [15, 19, 7, 17], "selection")
    hist = sim[PUBLIC[-1]]
    require(len(hist) == selected[-1]["epoch"] + 7 and all(
        min(t["balanced_mae"] for t in hist[i-7:i]) < min(t["balanced_mae"] for t in hist[:i-7])
        for i in range(8, len(hist))), "stopping rule")
    for folder, expected in [("split", [44677, 9474, 9474]), ("split_segmented", [43301, 8150, 9474])]:
        counts = []
        for part in ("train", "val", "test"):
            with (ROOT / "outputs" / folder / f"{part}.csv").open() as f:
                counts.append(sum(1 for _ in csv.DictReader(f)))
        require(counts == expected, folder)
    print("Public simulator row counts NOT VERIFIED (track logs absent). SullyChen counts verified.")
    return hist, selected, paired
