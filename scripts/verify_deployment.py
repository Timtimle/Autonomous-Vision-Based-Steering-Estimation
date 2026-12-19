"""Offline CPU smoke test through the simulator's own base64 image decoder."""
import base64
from hashlib import sha256
from pathlib import Path
import math

from torch import nn

import drive


def main():
    checkpoint = Path("simulator_experiments/nvidia_sobel_recovery/best_model.pth")
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    print("SHA-256", digest)
    assert digest == "88d64738e209e229ba798838e7502209dc0586ba02cfabc9353821d2fb4f4c24"
    model = drive.model  # drive.py loads the state dict strictly on CPU at import.
    assert not model.training and next(model.parameters()).device.type == "cpu"
    assert sum(p.numel() for p in model.parameters()) == 252819
    layers = [*model.features, *model.regressor]
    assert [type(m) for m in layers] == (
        [nn.Conv2d, nn.ELU] * 5 + [nn.Flatten] + [nn.Linear, nn.ELU] * 3 + [nn.Linear]
    )
    shapes = []

    def capture(layer, inputs, output):
        if not shapes:
            shapes.append(tuple(inputs[0].shape[1:]))
        shapes.append(tuple(output.shape[1:]))

    hooks = [m.register_forward_hook(capture) for m in layers if not isinstance(m, nn.ELU)]
    frame = Path("docs/figures/samples/011290.jpg").read_bytes()
    try:
        prediction = drive.predict(base64.b64encode(frame))
    finally:
        for hook in hooks:
            hook.remove()
    assert shapes == [
        (4, 66, 200), (24, 31, 98), (36, 14, 47), (48, 5, 22), (64, 3, 20),
        (64, 1, 18), (1152,), (100,), (50,), (10,), (1,)
    ]
    assert math.isfinite(prediction)
    print("CPU, 252819 parameters", shapes)
    print(f"Frame 011290, raw steering {prediction:+.6f}")


if __name__ == "__main__":
    main()
