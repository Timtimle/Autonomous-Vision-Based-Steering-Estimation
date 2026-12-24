import base64
import socketio
import eventlet
import eventlet.wsgi
import csv
import time
import atexit

import torch
import cv2
import numpy as np

from src.model import NvidiaSobelCNN
from src.dip.roi import crop_road
from datetime import datetime
from pathlib import Path

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
cv2.setNumThreads(1)

MAX_TARGET_SPEED_MPH = 30.0
TARGET_SPEED_RISE_MPH_PER_SECOND = 5.0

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

lag_by_sid = {}

Path("logs").mkdir(exist_ok = True)

log_file = open(
    f"logs/drive_{datetime.now():%Y%m%d_%H%M%S}.csv",
    "w",
    newline = "",
    encoding = "utf-8"
)

log = csv.writer(log_file)

log.writerow([
    "time_s", "frame", "recv_fps", "infer_ms",
    "angle", "steering", "speed", "target_speed",
    "throttle", "stuck"
])

atexit.register(log_file.close)

start_clock = time.perf_counter()
state_by_sid = {}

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
    state_by_sid.pop(sid, None)
    lag_by_sid.pop(sid, None)
    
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

    #angle = predict(data["image"])

    now = time.perf_counter()

    state = state_by_sid.setdefault(sid, {
        "last": None,
        "last_target": None,
        "moving": False,
        "stuck_start": None,
        "warned": False
    })

    dt = now - state["last"] if state["last"] is not None else 0
    state["last"] = now

    recv_fps = 1.0 / dt if dt > 0 else 0.0

    t0 = time.perf_counter()

    lag_now = time.perf_counter()

    lag_state = lag_by_sid.setdefault(sid, {"last" : None, "until" : 0.0})

    gap_ms = (
        (lag_now - lag_state["last"]) * 1000.0
        if lag_state["last"] is not None
        else 0.0
    )

    lag_state["last"] = lag_now

    lag_start = time.perf_counter()
    angle = predict(data["image"]) 
    lag_infer_ms = (time.perf_counter() - lag_start) * 1000.0

    if lag_infer_ms >= 100.0 or gap_ms >= 130.0:
        lag_state["until"] = time.perf_counter() + 2.0

    infer_ms = (time.perf_counter() - t0) * 1000.0  

    cnn_steering = float(np.clip(angle, -1.0, 1.0))

    steering = cnn_steering
    target_speed = float(np.interp(
        abs(steering),
        [0.0, 0.03, 0.06, 0.10, 0.20, 0.30, 0.60, 1.0],
        [30.0, 30.0, 25.0, 20.0, 16.0, 13.0, 10.0, 8.0]
    ))

    target_speed = min(target_speed, MAX_TARGET_SPEED_MPH)

    if time.perf_counter() < lag_state["until"]:
        target_speed = min(target_speed, 13.0)

    previous_target = state["last_target"]

    if previous_target is not None:
        dt_safe = min(max(dt, 0.0), 0.25)

        target_speed = min(
            target_speed,
            previous_target
            + TARGET_SPEED_RISE_MPH_PER_SECOND * dt_safe
        )

    state["last_target"] = target_speed

    speed = float(data["speed"])
        
    throttle = float(np.clip(
        0.25 * (target_speed - speed),
        -1.0, 1.0
    ))

    send_control(sid, steering, throttle)

    if frames % 150 == 0:
        print(
            f"Steering: {steering:.4f} | "
            f"Speed: {speed:.2f} | "
            f"Target: {target_speed:.2f} | "
            f"Throttle: {throttle:.4f} | "
        )

    if speed >= 2.0:
        state["moving"] = True

    is_stuck = (
        state["moving"]
        and speed < 0.5
        and throttle >= 0.95
    )

    if is_stuck:
        if state["stuck_start"] is None:
            state["stuck_start"] = now

        if now - state["stuck_start"] >= 4.0:
            if not state["warned"]:
                print("STUCK: Vehicle may be blocked !")
                state["warned"] = True
    else:
        state["stuck_start"] = None
        state["warned"] = False

    log.writerow([
        round(now - start_clock, 3),
        frames,
        round(recv_fps, 2),
        round(infer_ms, 2),
        round(angle, 5),
        round(steering, 5),
        round(speed, 3),
        round(target_speed, 3),
        round(throttle, 4),
        int(state["warned"])
    ])

    if frames % 100 == 0:
        log_file.flush()


@sio.on("disconnect")
def disconnect(sid):
    state_by_sid.pop(sid, None)
    lag_by_sid.pop(sid, None)
    print("Simulator disconnected!")

if __name__ == "__main__":
    print("Listening on port 4567...")
    eventlet.wsgi.server(eventlet.listen(("127.0.0.1", 4567)), app, log_output = False)