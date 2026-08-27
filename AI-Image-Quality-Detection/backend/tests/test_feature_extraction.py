import pytest
import numpy as np
import cv2
from app.services.feature_extraction import extract_features

def make_test_image():
    img = np.zeros((100,100,3), dtype=np.uint8)
    cv2.rectangle(img, (10,10),(90,90),(150,150,150), -1)
    return img

def test_extract_features_runs():
    img = make_test_image()
    feats = extract_features(img)
    assert 'sharpness' in feats
    assert 'brightness' in feats
    assert isinstance(feats['sharpness'], float)
