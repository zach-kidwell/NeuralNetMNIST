from pathlib import Path

import numpy as np

folder = Path("docs")

# write each layer in the same order the browser reads it
with np.load("model.npz") as model, open(folder / "weights.bin", "wb") as file:
    for name in ["w1", "b1", "w2", "b2"]:
        model[name].astype("<f4").tofile(file)

# keep the first download small by using 500 test images
with np.load("test.npz") as data:
    data["images"][:500].tofile(folder / "images.bin")
    data["labels"][:500].tofile(folder / "labels.bin")
