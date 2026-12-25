"""Verification and extraction only. Run from anywhere: python -I -B verify.py

Independent of PyTorch: the state dict is read with a restricted unpickler and the
forward pass of src/model.py is re-executed in NumPy, then compared with the
PyTorch forward trace already committed under docs/figures_pub_v3/evidence.
Nothing here draws or lays out a figure.
"""
import ast, collections, csv, hashlib, json, pickle, random, re, zipfile
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "evidence"
OUT.mkdir(exist_ok=True)
V3 = ROOT / "docs/figures_pub_v3/evidence"
SAMPLES = ROOT / "docs/figures/samples"
LOG = []


def ok(cond, text):
    if not cond:
        raise SystemExit("FAILED: " + text)
    LOG.append("ok    " + text)


def note(text):
    LOG.append("note  " + text)


def table(name, header, rows, delim=","):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, delimiter=delim, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def raster(name, a):
    a = np.asarray(a)
    if a.dtype != np.uint8:
        assert a.min() >= 0 and a.max() <= 1, name
        a = np.rint(255 * a).astype("uint8")
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(OUT / f"{name}.png"), a)


# ---------------------------------------------------------------- checkpoint
class Reader(pickle.Unpickler):
    """Allows only the names a plain PyTorch state dict needs."""

    def __init__(self, file, archive, prefix):
        super().__init__(file)
        self.archive, self.prefix = archive, prefix

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda s, off, size, stride, *_: np.lib.stride_tricks.as_strided(
                s[off:], size, [4 * k for k in stride]).copy()
        if (module, name) == ("torch", "FloatStorage"):
            return "f4"
        raise pickle.UnpicklingError(f"{module}.{name}")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        return np.frombuffer(self.archive.read(f"{self.prefix}/data/{key}"), dtype)


ckpt = ROOT / "simulator_experiments/nvidia_sobel_recovery/best_model.pth"
digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
ok(digest == "88d64738e209e229ba798838e7502209dc0586ba02cfabc9353821d2fb4f4c24",
   f"checkpoint sha256 {digest}")
with zipfile.ZipFile(ckpt) as z:
    with z.open("best_model/data.pkl") as f:
        state = Reader(f, z, "best_model").load()

expected = {
    "features.0": (24, 4, 5, 5), "features.2": (36, 24, 5, 5), "features.4": (48, 36, 5, 5),
    "features.6": (64, 48, 3, 3), "features.8": (64, 64, 3, 3), "regressor.0": (100, 1152),
    "regressor.2": (50, 100), "regressor.4": (10, 50), "regressor.6": (1, 10)}
ok({k[:-7] for k in state if k.endswith("weight")} == set(expected)
   and all(state[k + ".weight"].shape == v for k, v in expected.items()),
   "weight shapes match src/model.py; no Sobel tensor is stored in the checkpoint")
params = {k: state[k + ".weight"].size + state[k + ".bias"].size for k in expected}
total = sum(params.values())
ok(total == sum(v.size for v in state.values()) == 252819, f"trainable parameters {total:,}")

# ------------------------------------------------------- source definitions
src = (ROOT / "src/model.py").read_text(encoding="utf8")
cls = next(n for n in ast.parse(src).body if getattr(n, "name", "") == "NvidiaSobelCNN")
calls = [ast.unparse(n) for n in ast.walk(cls) if isinstance(n, ast.Call)
         and ast.unparse(n.func).startswith("nn.") and ast.unparse(n.func) != "nn.Sequential"]
convs = [c for c in calls if "Conv2d" in c]
ok(convs == ["nn.Conv2d(4, 24, 5, stride=2)", "nn.Conv2d(24, 36, 5, stride=2)",
             "nn.Conv2d(36, 48, 5, stride=2)", "nn.Conv2d(48, 64, 3)", "nn.Conv2d(64, 64, 3)"],
   "five convolutions: 5x5 stride 2 (x3), 3x3 stride 1 (x2), padding 0")
ok(sum("ELU" in c for c in calls) == 8 and not any("Pool" in c or "Norm" in c for c in calls),
   "ELU after 5 convolutions and 3 hidden dense layers; no pooling, no normalisation")
ok([c for c in calls if "Linear" in c][-1] == "nn.Linear(10, 1)", "last layer is linear, no output activation")
ok('persistent=False' in src and "register_buffer" in src and "kernels.unsqueeze(1) / 4.0" in src,
   "Sobel kernels are a fixed, non-persistent buffer divided by 4")
ok(all(t in src for t in ("0.299 * x[:, 0:1]", "0.587 * x[:, 1:2]", "0.114 * x[:, 2:3]",
                          'mode="replicate"', ".sqrt().clamp(0, 1)", "torch.cat([x, edge], dim=1)")),
   "Y=0.299R+0.587G+0.114B; replicate pad 1; E=clamp(sqrt(Gx^2+Gy^2),0,1); concat [R,G,B,E]")

# ------------------------------------------------------------ preprocessing
bgr = cv2.imread(str(SAMPLES / "011290.jpg"))
ok(bgr.shape == (160, 320, 3), "frame 011290 is 320x160")
y0 = int(bgr.shape[0] * 0.25)
roi = bgr[y0:]
rgb = cv2.cvtColor(cv2.resize(roi, (200, 66), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
ok(y0 == 40 and roi.shape == (120, 320, 3) and rgb.shape == (66, 200, 3), "crop row 40; 320x120 -> 200x66")
x = rgb.transpose(2, 0, 1).astype("f4") / np.float32(255)
gray = np.float32(.299) * x[0] + np.float32(.587) * x[1] + np.float32(.114) * x[2]
kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], "f4") / 4


def conv(a, w, b, s):
    k = w.shape[-1]
    win = np.lib.stride_tricks.sliding_window_view(a, (k, k), (1, 2))[:, ::s, ::s]
    return np.einsum("chwij,ocij->ohw", win, w, optimize=True) + b[:, None, None]


pad = np.pad(gray, 1, mode="edge")[None]
gx, gy = conv(pad, np.stack((kx, kx.T))[:, None], np.zeros(2, "f4"), 1)
edge = np.clip(np.sqrt(gx ** 2 + gy ** 2), 0, 1)
joined = np.concatenate((x, edge[None]))
ok(joined.shape == (4, 66, 200), "Conv1 input 4x66x200")

elu = lambda a: np.where(a > 0, a, np.expm1(a))
rows, a = [["input", "3x66x200", "-", "-", "-", 0],
           ["concat[R,G,B,E]", "4x66x200", "3 (fixed)", 1, "replicate 1", 0]], joined
for i, s in zip((0, 2, 4, 6, 8), (2, 2, 2, 1, 1)):
    k = f"features.{i}"
    a = elu(conv(a, state[k + ".weight"], state[k + ".bias"], s))
    rows.append([f"conv{i//2+1}+ELU", "x".join(map(str, a.shape)), expected[k][-1], s, 0, params[k]])
a = a.reshape(-1)
rows.append(["flatten", a.size, "-", "-", "-", 0])
for i in (0, 2, 4, 6):
    k = f"regressor.{i}"
    a = state[k + ".weight"] @ a + state[k + ".bias"]
    a = elu(a) if i < 6 else a
    rows.append([f"fc{i//2+1}" + ("+ELU" if i < 6 else " (linear)"), a.size, "-", "-", "-", params[k]])
ok([r[1] for r in rows[2:8]] == ["24x31x98", "36x14x47", "48x5x22", "64x3x20", "64x1x18", 1152],
   "feature maps 24x31x98, 36x14x47, 48x5x22, 64x3x20, 64x1x18, flatten 1152")
table("model_trace.tsv", "stage output_CxHxW kernel stride padding trainable", rows + [["total", "", "", "", "", total]], "\t")

raw = float(a[0])
recorded = float(re.search(r"raw (-?[\d.]+)", (V3 / "trace.txt").read_text()).group(1))
note(f"NumPy forward pass on 011290: {raw:.8f}; PyTorch value recorded in v3: {recorded:.8f}")
ok(abs(raw - recorded) < 2e-3, f"output agrees with the recorded PyTorch trace, |diff| = {abs(raw-recorded):.2e}")
old = np.load(V3 / "planes.npz")
for n, new, ref in (("RGB", x, old["rgb"][0]), ("gray", gray, old["gray"][0, 0]),
                    ("Gx", gx, old["G"][0, 0]), ("Gy", gy, old["G"][0, 1]), ("E", edge, old["E"][0, 0])):
    d = float(np.abs(new - ref).max())
    ok(d < 2.5 / 255 * (1 if n in "RGB gray" else 4), f"{n} vs PyTorch Conv1 input recorded in v3: max |diff| = {d:.2e}")

raster("frame", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
raster("roi", cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
for n, v in (("rgb", rgb), ("gray", gray), ("abs_gx", np.clip(abs(gx), 0, 1)),
             ("abs_gy", np.clip(abs(gy), 0, 1)), ("edge", edge)):
    raster(n, v)
# Single input channels under one fixed linear tint each, so that R, G and B stay identifiable when stacked.
for n, c, tint in (("ch_r", 0, (1, .42, .38)), ("ch_g", 1, (.45, .88, .48)), ("ch_b", 2, (.45, .62, 1))):
    raster(n, x[c][..., None] * np.float32(tint))
png = cv2.imread(str(OUT / "edge.png"), 0)
ok(np.abs(png / 255 - joined[3]).max() <= .5 / 255 + 1e-6, "edge.png equals model input channel 4 up to 8-bit rounding")
note(f"|Gx| max {abs(gx).max():.4f}, |Gy| max {abs(gy).max():.4f}, unclipped magnitude max "
     f"{np.sqrt(gx**2+gy**2).max():.4f}; pixels clipped: {int((np.sqrt(gx**2+gy**2)>1).sum())}")

# -------------------------------------------------------------- controller
drive = (ROOT / "drive.py").read_text(encoding="utf8")
interp = next(n for n in ast.walk(ast.parse(drive)) if isinstance(n, ast.Call) and ast.unparse(n.func) == "np.interp")
kn = [ast.literal_eval(v) for v in interp.args[1:]]
ok(kn == [[0, .03, .06, .10, .20, .30, .60, 1], [30, 30, 25, 20, 16, 13, 10, 8]], "speed knots")
table("speed_knots.csv", "u v", zip(*kn))
flat = re.sub(r"\s+", " ", drive)
for piece, text in (
        ("MAX_TARGET_SPEED_MPH = 30.0", "maximum target 30 mph"),
        ("lag_infer_ms >= 100.0 or gap_ms >= 130.0", "lag trigger: inference >= 100 ms or gap >= 130 ms"),
        ("time.perf_counter() + 2.0", "lag window 2 s"), ("min(target_speed, 13.0)", "lag cap 13 mph"),
        ("TARGET_SPEED_RISE_MPH_PER_SECOND = 5.0", "rise limit 5 mph/s"),
        ("min(max(dt, 0.0), 0.25)", "rise limit credits at most 0.25 s per update"),
        ("0.25 * (target_speed - speed), -1.0, 1.0", "throttle = clip(0.25 (target - speed), -1, 1)"),
        ("np.clip(angle, -1.0, 1.0)", "steering clipped to [-1, 1]"),
        ('state["moving"] and speed < 0.5 and throttle >= 0.95', "STUCK condition"),
        ('now - state["stuck_start"] >= 4.0', "STUCK after 4 s"), ("return model(x).item()", "only the image enters the CNN")):
    ok(piece in flat, "drive.py: " + text)
sent = drive.index("send_control(sid, steering, throttle)\n\n    if frames")
ok(sent < drive.index("is_stuck = ("), "STUCK is evaluated after the command is sent: warning and log flag only")

# ---------------------------------------------------- split and augmentation
book = json.loads((ROOT / "experiments/steer-train.ipynb").read_text(encoding="utf8"))
code = "\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
for piece, text in (("np.array_split(np.arange(len(df)), 20)", "20 consecutive blocks per track"),
                    ("if i in [3, 10, 17]:", "validation blocks 3, 10, 17"), ("elif i in [5, 12, 19]:", "test blocks 5, 12, 19"),
                    ("indices[30:-30]", "30 rows trimmed at each block end"), ('rows["speed"] >= 1', "speed >= 1 mph"),
                    ("CORRECTION = 0.20", "side-camera correction 0.20"),
                    ('("left", CORRECTION)', "left +0.20"), ('("right", -CORRECTION)', "right -0.20"),
                    ('val_cache = cache_images(public_val, "val")', "validation uses centre images only"),
                    ("random.randint(-16, 16)", "dx uniform integer in [-16, 16]"), ("random.random() < 0.7", "shift p = 0.7"),
                    ("flip = random.random() < 0.5", "flip p = 0.5, any camera"), ("steering += dx * 0.01", "0.01 per pixel"),
                    ("if self.recovery and self.center[index] and shift:", "shift applies to centre views only"),
                    ("borderMode=cv2.BORDER_REPLICATE", "replicated border"), ("steering = np.clip(steering, -1, 1)", "final clip")):
    ok(piece in code, "notebook: " + text)
note("public driving logs are not in the repository: simulator row counts cannot be recomputed")

with (SAMPLES / "recording.csv").open(encoding="utf-8-sig") as f:
    rec, = csv.DictReader(f)
steer = float(rec["steering"])
ok(len({rec[c].split("_", 1)[1] for c in ("left", "center", "right")}) == 1, "camera triplet shares one timestamp")
views = {}
for c in ("left", "center", "right"):
    img = cv2.imread(str(SAMPLES / rec[c]))
    raster(f"cam_{c}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    views[c] = cv2.cvtColor(cv2.resize(img[int(img.shape[0] * .25):], (200, 66), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
dx = -14
shift = cv2.warpAffine(views["center"], np.float32([[1, 0, dx], [0, 1, 0]]), (200, 66), borderMode=cv2.BORDER_REPLICATE)
ok(np.array_equal(shift, np.pad(views["center"][:, 14:], ((0, 0), (0, 14), (0, 0)), mode="edge")), "shift is a pure 14 px translation with replicated border")
flip = cv2.flip(shift, 1)
for n, v in (("aug_center", views["center"]), ("aug_shift", shift), ("aug_flip", flip)):
    raster(n, v)
labels = [("left", steer + .2), ("center", steer), ("right", steer - .2), ("shifted", steer + dx * .01), ("flipped", -(steer + dx * .01))]
ok(np.allclose([v for _, v in labels], [.05, -.15, -.35, -.29, .29]), "labels +0.05, -0.15, -0.35, -0.29, +0.29")
table("recovery_labels.csv", "view label", [(n, f"{v:+.2f}") for n, v in labels])

# ----------------------------------------------------------------- metrics
def history(p):
    with p.open() as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


runs = ["public_3cam_scratch", "public_3cam_sobel", "sobel_recovery", "nvidia_sobel_recovery"]
best = []
for i, r in enumerate(runs, 1):
    h = history(ROOT / "simulator_experiments" / r / "history.csv")
    ok(all(abs((e["straight_mae"] + e["turn_mae"]) / 2 - e["balanced_mae"]) < 1e-7 for e in h), f"{r}: balanced = (straight + turn)/2 in all {len(h)} rows")
    b = min(h, key=lambda e: e["balanced_mae"])
    best.append([i, r, int(b["epoch"]), len(h), b["mae"], b["turn_mae"], b["balanced_mae"], b["straight_mae"]])
ok([b[2] for b in best] == [15, 19, 7, 17], "selected epochs 15, 19, 7, 17 (minimum balanced MAE)")
h = history(ROOT / "simulator_experiments/nvidia_sobel_recovery/history.csv")
ok(len(h) == 24 and best[-1][2] == 17, "deployed run: epoch 17 of 24; 7 epochs without improvement ended training")
table("validation.csv", "row run epoch logged overall turn balanced straight", best)
pairs = {}
for c in ("control", "unsharp", "roi40", "roi40_leaky"):
    pairs[c] = [min(e["val_mae"] for e in history(ROOT / f"steering-dip/{c}_seed{s}/history.csv")) for s in (42, 123, 2026, 3407)]
for name, p, q in (("sharpening", "control", "unsharp"), ("activation", "roi40", "roi40_leaky")):
    table(f"paired_{name}.csv", "row seed before after delta",
          [[i, s, u, v, v - u] for i, (s, u, v) in enumerate(zip((42, 123, 2026, 3407), pairs[p], pairs[q]), 1)])
    d = [v - u for u, v in zip(pairs[p], pairs[q])]
    note(f"{name}: paired difference mean {mean(d):+.4f}, sample SD {stdev(d):.4f}, improved {sum(t < 0 for t in d)}/4")
table("paired_summary.csv", "condition mean sd", [[c, mean(v), stdev(v)] for c, v in pairs.items()])
note("; ".join(f"{c} {mean(v):.4f} +/- {stdev(v):.4f}" for c, v in pairs.items()))
(OUT / "verification.txt").write_text(
    f"numpy {np.__version__}, opencv {cv2.__version__}; PyTorch not used\n" + "\n".join(LOG) + "\n", encoding="utf8")
print((OUT / "verification.txt").read_text())
