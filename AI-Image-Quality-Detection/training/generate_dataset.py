"""Simple dataset generator that copies sample images into class folders and applies degradations.
This is a lightweight script to create synthetic degradations for training.
"""
import os
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "sample_images"
OUT = ROOT / "dataset"

def ensure_dirs():
    for d in ["ACCEPTABLE","DEGRADED","DEFECTIVE"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

def save(img, path):
    cv2.imwrite(str(path), img)

def create_degradations():
    ensure_dirs()
    for f in SAMPLES.glob("*.jpg"):
        img = cv2.imread(str(f))
        if img is None:
            continue
        # acceptable: save original
        save(img, OUT / "ACCEPTABLE" / f.name)

        # degraded: blur
        blur = cv2.GaussianBlur(img, (9,9), 0)
        save(blur, OUT / "DEGRADED" / (f.stem + "_blur.jpg"))

        # degraded: noise
        noise = img.copy().astype(np.float32)
        noise += np.random.normal(0, 25, noise.shape)
        noise = np.clip(noise, 0, 255).astype(np.uint8)
        save(noise, OUT / "DEGRADED" / (f.stem + "_noise.jpg"))

        # defective: severe dark
        dark = (img * 0.2).astype(np.uint8)
        save(dark, OUT / "DEFECTIVE" / (f.stem + "_dark.jpg"))

        # defective: heavy noise & blur
        heavy = cv2.GaussianBlur(noise, (21,21), 0)
        save(heavy, OUT / "DEFECTIVE" / (f.stem + "_heavy.jpg"))

        # additional augmentations
        # motion blur
        size = 15
        kernel_motion_blur = np.zeros((size, size))
        kernel_motion_blur[int((size-1)/2), :] = np.ones(size)
        kernel_motion_blur = kernel_motion_blur / size
        motion = cv2.filter2D(img, -1, kernel_motion_blur)
        save(motion, OUT / "DEGRADED" / (f.stem + "_motion.jpg"))

        # brightness vary
        bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
        save(bright, OUT / "DEGRADED" / (f.stem + "_bright.jpg"))

        dark2 = cv2.convertScaleAbs(img, alpha=0.6, beta=-40)
        save(dark2, OUT / "DEGRADED" / (f.stem + "_dark2.jpg"))

        # salt and pepper
        s_and_p = img.copy()
        prob = 0.02
        rnd = np.random.rand(*s_and_p[:,:,0].shape)
        s_and_p[rnd < prob] = 0
        s_and_p[rnd > 1-prob] = 255
        save(s_and_p, OUT / "DEGRADED" / (f.stem + "_sap.jpg"))

if __name__ == '__main__':
    create_degradations()
    print("Dataset generated under dataset/")
