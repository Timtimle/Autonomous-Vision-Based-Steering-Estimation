import cv2
import numpy as np

from src.dip.preprocess import gaussian_filter

def lane_segmentation(image):
    height, width = image.shape[:2]

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = gaussian_filter(gray, size = 9, sigma = 1.5)    

    contrast = gray.astype(np.float32) - blurred.astype(np.float32)

    white = (
        (s <= 70) & (v >= 75) & (contrast >= 12)
    )

    yellow = (
        (h >= 15) & (h <= 40) & (s >= 90) & (v >= 100) & (contrast >= 8)
    )

    mask = (white | yellow).astype(np.uint8) * 255

    mask[: int(height * 0.28)] = 0
    mask[int(height * 0.91) : ] = 0

    return mask

def road_segmentation(image):
    b, g, r = image.astype(np.int16).transpose(2, 0, 1)

    maximum = np.maximum(np.maximum(b, g), r)
    minimum = np.minimum(np.minimum(b, g), r)

    sunlight = (
        (maximum >= 85) &
        (maximum - minimum <= 28) &
        (g - b <= 10) &
        (g - r <= 9)
    )

    shadow = (
        (b - g >= 6) &
        (g - r >= -5) &
        (b - r >= 8) &
        (maximum >= 35)
    )

    mask = (sunlight | shadow).astype(np.uint8) * 255

    h, w = mask.shape

    mask[: int(h * 0.33)] = 0
    mask[int(h * 0.86) : ] = 0

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )

    return mask

def detect_lanes(image):
    mask = lane_segmentation(image)

    edges = cv2.Canny(mask, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        rho = 1,
        theta = np.pi / 180,
        threshold = 13,
        minLineLength = 16,
        maxLineGap = 9
    )

    res = image.copy()

    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx = x2 - x1
            dy = y2 - y1

            if abs(dy) < 0.3 * abs(dx):
                continue

            cv2.line(res, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return mask, edges, res

def estimate_lane(points, shape):
    h, w = shape[:  2]

    left = []
    center = []

    for x, y in points:
        yn = y * 160 / h

        if not 80 <= yn <= 120:
            continue

        width = np.interp(
            yn,
            [80, 100, 120], 
            [85, 157, 240]
        ) * w / 320

        lx = x - width
        cx = x - width / 2

        left.append((int(round(lx)), y))
        center.append((int(round(cx)), y))

    return left, center

def right_boundary(mask):
    h, w = mask.shape

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity = 8
    )

    if n <= 1:
        return []

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    road = labels == largest

    points = []

    for y in range(int(h * 0.4375), int(h * 0.8125) + 1, 10):
        xs = []

        for row in range(y - 3, y + 4):
            pixels = np.flatnonzero(road[row])

            if len(pixels) >= 15:
                xs.append(pixels[-1])

        if len(xs) >= 4:
            x = int(np.median(xs))

            if 2 < x < w - 3:
                points.append((x, y))

    return points

def lane_error(center, mask):
    h, w = mask.shape

    points = [
        (x, y) for x, y in center
        if 0.55 * h <= y <= 0.70 * h
    ]

    if len(points) < 3:
        return None

    for x, y in points:
        if not (0 <= x < w and mask[y, x] > 0):
            return None

    for p1, p2, in zip(points, points[1 : ]):
        if abs(p2[0] - p1[0]) > 0.12 * w:
            return None

    x = np.median([x for x, y in points])

    return float((x - w / 2) / (w / 2))

def centerline_error(image, mask):
    h, w = mask.shape

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity = 8
    )

    if n <= 1:
        return None

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


    if stats[largest, cv2.CC_STAT_AREA] < 0.07 * h * w:
        return None

    road = (labels == largest).astype(np.uint8) * 255

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)

    blurred = cv2.GaussianBlur(gray, (15, 5), 0)

    contrast = gray - blurred

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    _, s, _ = cv2.split(hsv)

    interior = cv2.erode(
        road, np.ones((7, 7), np.uint8)
    )

    candidate = (
        (contrast > 10) & 
        (s < 55) &
        (gray > 100) &
        (interior > 0)
    ).astype(np.uint8) * 255

    candidate[:int(0.40 * h)] = 0
    candidate[int(0.84 * h):] = 0

    lines = cv2.HoughLinesP(
        candidate, 1, np.pi / 180,
        threshold = 7,
        minLineLength = 8,
        maxLineGap = 5
    )

    if lines is None:
        return None

    candidates = []
    yref = int(h * 0.70)

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx = int(x2 - x1)
        dy = int(y2 - y1)

        if abs(dy) < 6:
            continue

        if abs(dx) > 2.2 * abs(dy):
            continue

        if not min(y1, y2) - 20 <= yref <= max(y1, y2) + 20:
            continue

        x = x1 + (yref - y1) * dx / dy

        if not 0 <= x < w:
            continue

        pixels = np.flatnonzero(road[yref])

        if len(pixels) < 30:
            continue

        if not pixels[0] + 12 <= x <= pixels[-1] - 8:
            continue

        valid = True

        for xx, yy in [(x1, y1), (x2, y2)]:
            p = np.flatnonzero(road[yy])

            if len(p) < 30 or xx - p[0] < 12  or p[-1] - xx < 8:
                valid = False
                break

        if valid:
            distance = max(
                0,
                min(y1, y2) - yref,
                yref - max(y1, y2)
            )

            score = (
                abs(dy) +
                0.2 * np.hypot(dx, dy) -
                0.2 * distance
            )

            candidates.append((score, x))

    if not candidates:
        return None

    candidates.sort(reverse = True)

    score, x = candidates[0]

    for other_score, other_x in candidates[1:]:
        if other_score >= 0.75 * score and abs(other_x - x) > 25:
            return None
        
    width = np.interp(
        yref * 160 / h,
        [80, 100, 120], 
        [85, 157, 240]
    ) * w / 320

    center = x + width / 2

    cx = int(round(center))

    if not 0 <= cx < w:
        return None

    if road[yref, cx] == 0:
        return None
    
    return float(np.clip((center - w / 2) / (w / 2), -1, 1))

def road_boundary_guard(mask, steering):
    h, w = mask.shape

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity = 8
    )

    if n <= 1:
        return steering, "unknown"

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    if stats[largest, cv2.CC_STAT_AREA] < 0.07 * h * w:
        return steering, "unknown"

    road = labels == largest

    cx = (w - 1) / 2.0

    left_risk = []
    right_risk = []

    for f in (0.70, 0.75, 0.80):
        y = int(f * h)
        bounds = []

        for row in road[max(0, y - 2) : min(h, y + 3)]:
            xs = np.flatnonzero(row)

            if len(xs) < 0.20 * w:
                continue

            if len(xs) < 0.75 * (xs[-1] - xs[0] + 1):
                continue
                
            bounds.append((xs[0], xs[-1]))

        if len(bounds) < 3:
            continue

        left, right = np.median(bounds, axis = 0)

        margin = min(
            0.15 * w,
            0.25 * (right - left)
        )

        left_risk.append(max(
            0.0, 
            (left + margin - cx) / (w / 2)
        ))

        right_risk.append(max(
            0.0, 
            (cx + margin - right) / (w / 2)
        ))

    if len(left_risk) < 2:
        return steering, "unknown"
    
    l = sorted(left_risk)[-2]
    r = sorted(right_risk)[-2]

    if l > 0 and r > 0:
        return steering, "conflict"

    if r > 0:
        return float(min(steering, -min(r, 0.6))), "right"

    if l > 0:
        return float(max(steering, min(l, 0.6))), "left"

    return steering, "clear"

def road_geometry(mask):
    h, w = mask.shape
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                             np.ones((1, max(3, int(.03*w)|1)), np.uint8))
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE,
                             np.ones((1, max(3, int(.025*w)|1)), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    if n <= 1:
        return 0., 0., 0.
    support = labels[int(.76*h):int(.85*h), int(.35*w):int(.65*w)]
    counts = np.bincount(support.ravel(), minlength=n)
    counts[0] = 0
    idx = int(np.argmax(counts))
    if counts[idx] < .5*support.size or stats[idx, cv2.CC_STAT_AREA] < .06*h*w:
        return 0., 0., 0.
    road = labels == idx
    cx = (w-1)/2
    prev = None
    points = []
    for t in np.linspace(.82, .46, 13):
        y = int(t*h)
        xs = np.flatnonzero(road[y])
        runs = [r for r in np.split(xs, np.where(np.diff(xs)>1)[0]+1) if len(r)>=.14*w]
        if prev is None:
            runs = [r for r in runs if r[0] <= cx <= r[-1]]
            if not runs:
                return 0., 0., 0.
            run = max(runs, key=len)
        else:
            def overlap(r):
                return max(0, min(prev[1],r[-1])-max(prev[0],r[0])+1)
            runs = [r for r in runs if overlap(r) >= .45*min(len(r), prev[1]-prev[0]+1)]
            if not runs:
                break
            run = max(runs,key=overlap)
        left, right = int(run[0]), int(run[-1]); prev=(left,right)
        left_seen = left > .02*w
        right_seen = right < .98*w
        margin = min(.12*w, .22*(right-left))
        if left_seen and right_seen:
            target = (left+right)/2
            quality = 1.
        elif left_seen or right_seen:
            target = np.clip(cx, left+margin, right-margin)
            quality = .7
        else:
            target = cx
            quality = 0.
        points.append((t, (target-cx)/(w/2), quality))
    near = [p for p in points if p[0]>=.70]
    far = [p for p in points if p[0]<=.61 and p[2]>0]
    if len(near)<3 or len(far)<3:
        return 0.,0.,0.
    offset = float(np.median([p[1] for p in near]))
    look = float(np.median([p[1] for p in far]))
    bend = look-offset
    confidence = min(1.,len(points)/13) * np.mean([p[2] for p in far])
    return offset, bend, float(confidence)

def adaptive_road_mask(image):
    h,w = image.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(image,(5,5),0),cv2.COLOR_BGR2LAB).astype(np.float32)
    seed = lab[int(.76*h):int(.85*h),int(.35*w):int(.65*w),1:]
    ref = np.median(seed.reshape(-1,2),axis=0)
    mad = np.median(np.abs(seed-ref),axis=(0,1))
    tol = np.clip(3*mad+np.array([4,7]),[4,7],[7,12])
    diff = np.abs(lab[:,:,1:]-ref)
    valid = (diff[:,:,0]<=tol[0]) & (diff[:,:,1]<=tol[1])
    valid &= (np.abs(lab[:,:,1]-128)<=10) & (np.abs(lab[:,:,2]-128)<=19)
    valid &= (lab[:,:,0]>=25)
    mask = valid.astype(np.uint8)*255
    mask[:int(.33*h)] = 0
    mask[int(.86*h):] = 0
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    return mask

def road_observation(image, mask):
    offset, bend, confidence = road_geometry(mask)
    if confidence >= 0.55:
        return offset, bend, confidence, mask, "primary"

    alternative = adaptive_road_mask(image)
    offset, bend, confidence = road_geometry(alternative)
    if confidence >= 0.70:
        return offset, bend, 0.80 * confidence, alternative, "adaptive"

    return 0.0, 0.0, 0.0, mask, "lost"


def fuse_steering(cnn, offset, bend, confidence):
    if confidence < 0.55:
        return cnn, 10.0, 0.0

    dip = float(np.clip(1.0 * offset + 1.5 * bend, -1, 1))
    correction = 0.0

    if abs(dip) >= 0.12:
        correction = float(np.clip(
            0.60 * confidence * (dip - cnn),
            -0.25, 0.25
        ))

    steering = float(np.clip(cnn + correction, -1, 1))
    severity = float(np.clip(2.0 * abs(bend) + abs(offset), 0, 1))
    target_speed = 10.0 - 4.0 * confidence * severity
    return steering, target_speed, dip

def verified_boundary_guard(image, mask, steering):
    guarded, side = road_boundary_guard(mask, steering)
    if side not in ('left', 'right') or guarded == steering:
        return steering, side

    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    road = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    direction = 1 if side == 'right' else -1
    votes = 0
    checked = 0
    for f in (.70,.75,.80):
        y = int(f*h)
        for row in range(y-2, y+3):
            xs = np.flatnonzero(road[row])
            if len(xs) < .20*w or len(xs) < .75*(xs[-1]-xs[0]+1):
                continue
            edge = xs[-1] if direction == 1 else xs[0]
            step = max(1, round(w/320))
            x = edge + direction * step * np.arange(-16, 13)
            if x.min() < 0 or x.max() >= w:
                continue
            v = gray[row, x]
            center = v[12:22]
            inner = v[:9]
            outer = v[23:]
            k = int(np.argmax(center)) + 12
            checked += 1
            if v[k] >= 145 and sat[row,x[k]] <= 65 and v[k]-np.median(inner) >= 18 and v[k]-np.median(outer) >= 18:
                votes += 1
    if checked < 6 or votes < max(4, .45*checked):
        return steering, 'unverified'
    return guarded, side