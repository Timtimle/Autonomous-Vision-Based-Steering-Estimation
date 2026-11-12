def crop_road(image, top = 0.25):
    if not 0 <= top <= 1:
        raise ValueError("Top must be between 0 and 1")

    height = image.shape[0]

    y0 = int(height * top)

    roi = image[y0:, :].copy()

    return roi, y0