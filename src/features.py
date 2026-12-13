"""Hand-built image features: colour (HSV histogram), shape/edges (HOG) and texture (LBP)."""
import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern

SIZE = (128, 96)  # width, height


def extract(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(SIZE)
    arr = np.asarray(img) / 255.0
    hsv = rgb2hsv(arr)
    colour = np.concatenate([
        np.histogram(hsv[..., 0], bins=16, range=(0, 1), density=True)[0],
        np.histogram(hsv[..., 1], bins=8, range=(0, 1), density=True)[0],
        np.histogram(hsv[..., 2], bins=8, range=(0, 1), density=True)[0],
        hsv.reshape(-1, 3).mean(0), hsv.reshape(-1, 3).std(0),
    ])
    gray = rgb2gray(arr)
    shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    lbp = local_binary_pattern((gray * 255).astype("uint8"), P=8, R=1, method="uniform")
    texture = np.histogram(lbp, bins=10, range=(0, 10), density=True)[0]
    return np.concatenate([colour, shape, texture]).astype("float32")
