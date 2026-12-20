import numpy as np


def forward(images, w1, b1, w2, b2):
    hidden = np.maximum(0, images @ w1 + b1)
    scores = hidden @ w2 + b2

    # subtract the largest score in each row before taking the exponential
    scores -= scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    return hidden, probabilities
