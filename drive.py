import base64
import socketio
import eventlet
import eventlet.wsgi

import torch
import cv2
import numpy as np

from src.model import NvidiaSobelCNN
from src.dip.roi import crop_road


model = NvidiaSobelCNN()

model.load_state_dict(
    torch.load(
        "simulator_experiments/nvidia_sobel_recovery/best_model.pth",
        map_location = "cpu"
    )
)

model.eval()

sio = socketio.Server(
    async_mode = "eventlet",
    always_connect = True,
)

app = socketio.WSGIApp(sio)
frames = 0

def send_control(sid, steering, throttle):
    sio.emit(
        "steer",
        data = {
            "steering_angle": str(steering),
            "throttle": str(throttle),
        },
        room = sid,
    )

@sio.on("connect")
def connect(sid, environ):
    print("Simulator connected:")
    send_control(sid, 0, 0)

@torch.inference_mode()
def predict(image):
    raw = base64.b64decode(image)
    img = cv2.imdecode(
        np.frombuffer(raw, dtype = np.uint8),
        cv2.IMREAD_COLOR
    )

    roi, _ = crop_road(img, top = 0.25)
    img = cv2.resize(roi, (200, 66), interpolation = cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    x = torch.from_numpy(img)
    x = x.permute(2, 0, 1).unsqueeze(0)
    x = x.float() / 255.0

    return model(x).item()

@sio.on("telemetry")
def telemetry(sid, data):
    global frames

    if not data or not data.get("image"):
        return

    frames += 1

    angle = predict(data["image"])

    cnn_steering = float(np.clip(angle, -1.0, 1.0))

    steering = cnn_steering
    target_speed = float(np.interp(
        abs(steering),
        [0.0, 0.05, 0.1, 0.3, 0.6, 1.0],
        [30.0, 28.0, 22.0, 15.0, 10.0, 8.0]
    ))
    speed = float(data["speed"])
        
    throttle = float(np.clip(
        0.25 * (target_speed - speed),
        -1.0, 1.0
    ))
    
    if frames % 10 == 0:
        print(
            f"Steering: {steering:.4f} | "
            f"Speed: {speed:.2f} | "
            f"Target: {target_speed:.2f} | "
            f"Throttle: {throttle:.4f} | "
        )

    send_control(sid, steering, throttle)

@sio.on("disconnect")
def disconnect(sid):
    print("Simulator disconnected!")

if __name__ == "__main__":
    print("Listening on port 4567...")
    eventlet.wsgi.server(eventlet.listen(("127.0.0.1", 4567)), app, log_output = False)