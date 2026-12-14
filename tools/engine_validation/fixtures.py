"""Build deterministic image fixtures from the two repository sample JPEGs."""
import argparse
from pathlib import Path

import cv2
import numpy as np


def make_fixtures(images, destination):
    destination.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)

    def save(name, image):
        if not cv2.imwrite(str(destination / (name + ".png")), image):
            raise IOError(f"Could not write fixture {name}")

    for name in ("bus", "zidane"):
        image = cv2.imread(str(images / (name + ".jpg")), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Missing or unreadable source image: {name}.jpg")
        height, width = image.shape[:2]
        save(name + "_original", image)
        save(name + "_flip", image[:, ::-1])
        save(name + "_half", cv2.resize(image, (width // 2, height // 2)))
        save(name + "_large", cv2.resize(image, (3 * width // 2, 3 * height // 2)))
        save(name + "_dark", np.clip(image.astype(np.float32) * .35, 0, 255).astype(np.uint8))
        save(name + "_bright", np.clip(image.astype(np.float32) * 1.6, 0, 255).astype(np.uint8))
        save(name + "_crop", image[height // 5:4 * height // 5, width // 5:4 * width // 5])
        save(name + "_tiles", np.tile(cv2.resize(image, (320, 320)), (2, 2, 1)))
    for value in (0, 114, 255):
        save(f"blank_{value}", np.full((479, 641, 3), value, np.uint8))
    rng = np.random.default_rng(260013)
    save("noise", rng.integers(0, 256, size=(63, 81, 3), dtype=np.uint8))
    checker = (np.indices((19, 31)).sum(axis=0) % 2 * 255).astype(np.uint8)
    save("checker", np.repeat(checker[:, :, None], 3, axis=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="Repository directory containing bus.jpg and zidane.jpg")
    parser.add_argument("destination", type=Path, help="New output directory")
    args = parser.parse_args()
    make_fixtures(args.images, args.destination)
