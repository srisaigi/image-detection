import cv2
import numpy as np
from skimage import filters
from scipy import stats

def entropy(image_gray):
    hist = cv2.calcHist([image_gray], [0], None, [256], [0,256]).ravel()
    hist = hist[hist>0]
    probs = hist/hist.sum()
    return -np.sum(probs * np.log2(probs))

def estimate_noise(image_gray):
    h, w = image_gray.shape
    M = image_gray.astype(np.float32)
    kernel = np.array([[1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(M, -1, kernel)
    sigma = np.std(conv)
    return float(sigma)

def extract_features(image_rgb):
    # image_rgb: HxWx3 uint8
    img = image_rgb
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # sharpness (Laplacian variance)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())

    # brightness and contrast
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # noise estimate
    noise = estimate_noise(gray)

    # entropy
    ent = float(entropy(gray))

    # edge density
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(edges.sum() / (gray.size))

    # saturation stats
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    sat_mean = float(saturation.mean())
    sat_var = float(saturation.var())

    # dark/bright pixel ratios
    dark_ratio = float((gray < 30).sum() / gray.size)
    bright_ratio = float((gray > 225).sum() / gray.size)

    features = {
        "sharpness": sharpness,
        "brightness": brightness,
        "contrast": contrast,
        "noise": noise,
        "entropy": ent,
        "edge_density": edge_density,
        "saturation_mean": sat_mean,
        "saturation_var": sat_var,
        "dark_ratio": dark_ratio,
        "bright_ratio": bright_ratio,
    }
    return features
