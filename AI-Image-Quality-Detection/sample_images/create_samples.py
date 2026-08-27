"""Generate small synthetic sample images for dataset seeding."""
from pathlib import Path
import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "sample_images"
OUT.mkdir(parents=True, exist_ok=True)

def make_solid(color, path, size=(256,256)):
    img = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    img[:] = color
    cv2.imwrite(str(path), img)

def make_gradient(path, size=(256,256)):
    gx = np.linspace(0,255,size[0],dtype=np.uint8)
    img = np.tile(gx, (size[1],1))
    img = cv2.merge([img,img,img])
    cv2.imwrite(str(path), img)

def make_texture(path, size=(256,256)):
    img = (np.random.rand(size[1], size[0],3)*255).astype(np.uint8)
    cv2.imwrite(str(path), img)

def main():
    make_solid((200,200,200), OUT / 'clean.jpg')
    make_gradient(OUT / 'bright.jpg')
    make_solid((30,30,30), OUT / 'dark.jpg')
    make_texture(OUT / 'noisy.jpg')
    # create a slightly blurred photo-like image
    base = cv2.imread(str(OUT / 'clean.jpg'))
    blur = cv2.GaussianBlur(base, (7,7), 0)
    cv2.imwrite(str(OUT / 'blurry.jpg'), blur)
    print('sample images created in sample_images/')

if __name__ == '__main__':
    main()
