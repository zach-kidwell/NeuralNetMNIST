from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

from network import forward

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.1


def load_data():
    if not Path("mnist.npz").exists():
        print("Downloading MNIST...")
        urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", "mnist.npz")

    with np.load("mnist.npz") as data:
        return data["x_train"], data["y_train"], data["x_test"], data["y_test"]


def train():
    images, labels, test_images, test_labels = load_data()
    # each 28 by 28 image becomes one row of 784 values between 0 and 1
    images = images.reshape(-1, 784).astype(np.float32) / 255
    test = test_images.reshape(-1, 784).astype(np.float32) / 255

    rng = np.random.default_rng(42)
    w1 = rng.normal(0, (2 / 784)**0.5, (784, 64)).astype(np.float32)
    b1 = np.zeros(64, dtype=np.float32)
    w2 = rng.normal(0, (2 / 64)**0.5, (64, 10)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(len(images))
        for start in range(0, len(images), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            x = images[batch]
            y = labels[batch]
            hidden, probabilities = forward(x, w1, b1, w2, b2)

            # gradient of cross entropy with softmax
            output_error = probabilities.copy()
            output_error[np.arange(len(batch)), y] -= 1
            output_error /= len(batch)

            # pass the error back through the weights and ReLU
            hidden_error = output_error @ w2.T
            hidden_error[hidden <= 0] = 0

            w2 -= LEARNING_RATE * (hidden.T @ output_error)
            b2 -= LEARNING_RATE * output_error.sum(axis=0)
            w1 -= LEARNING_RATE * (x.T @ hidden_error)
            b1 -= LEARNING_RATE * hidden_error.sum(axis=0)

        print("Finished epoch", epoch + 1)

    _, probabilities = forward(test, w1, b1, w2, b2)
    correct = np.sum(probabilities.argmax(axis=1) == test_labels)
    accuracy = correct / len(test_labels)
    print(f"Test accuracy: {correct}/{len(test_labels)} ({accuracy:.2%})")

    np.savez("model.npz", w1=w1, b1=b1, w2=w2, b2=b2, accuracy=accuracy)
    np.savez_compressed("test.npz", images=test_images, labels=test_labels)


if __name__ == "__main__":
    train()
