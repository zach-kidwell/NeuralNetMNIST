import random
from io import BytesIO

import numpy as np
from flask import Flask, render_template, request, send_file
from PIL import Image

from network import forward

app = Flask(__name__)

with np.load("model.npz") as model:
    w1, b1 = model["w1"], model["b1"]
    w2, b2 = model["w2"], model["b2"]

with np.load("test.npz") as data:
    images = data["images"]
    labels = data["labels"]


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")

    i = random.randrange(len(images))
    x = images[i].reshape(1, 784).astype(np.float32) / 255
    _, probabilities = forward(x, w1, b1, w2, b2)
    prediction = probabilities[0].argmax()

    return render_template("index.html", i=i, prediction=prediction, actual=labels[i],
                           confidence=f"{probabilities[0, prediction]:.2%}")


@app.get("/digit/<int:i>")
def digit(i):
    if i >= len(images):
        return "Image not found", 404

    # send the same image the network used
    picture = BytesIO()
    Image.fromarray(images[i]).save(picture, "PNG")
    picture.seek(0)
    return send_file(picture, mimetype="image/png")


if __name__ == "__main__":
    app.run()
