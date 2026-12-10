import cv2
import numpy as np
from src.dip.roi import crop_road

def preprocess_image(image):
    roi, _ = crop_road(image, top = 0.25)
    res = cv2.resize(roi, (200, 66), interpolation = cv2.INTER_AREA)

    return res

def gamma_correction(image, gamma = 0.7): #adjust img brightness
    normalized = image / 255.0
    corrected = 255.0 * (normalized ** gamma)

    return np.clip(corrected, 0, 255).astype(np.uint8)

def gaussian_filter(image, size = 5, sigma = 1.0): #Reduce image noise
    coords = np.arange(-(size // 2), size // 2 + 1)
    x, y = np.meshgrid(coords, coords)

    kernel = np.exp(-(x**2 + y**2) / (2 * sigma ** 2))
    kernel /= kernel.sum()

    return cv2.filter2D(image, -1, kernel)

def unsharp_masking(image, amount = 1.0): #Sharpen image edges
    ori = image.astype(np.float32)
    blurred = gaussian_filter(ori, size = 3, sigma = 0.8).astype(np.float32)

    sharpened = ori + amount * (ori - blurred)

    return np.clip(sharpened, 0, 255).astype(np.uint8)
