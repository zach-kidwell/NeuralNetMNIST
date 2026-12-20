function predict(pixels, weights) {
    // weights.bin contains w1, b1, w2, then b2
    const w1 = weights.subarray(0, 784 * 64);
    const b1 = weights.subarray(w1.length, w1.length + 64);
    const w2 = weights.subarray(w1.length + 64, weights.length - 10);
    const b2 = weights.subarray(weights.length - 10);

    const hidden = Array.from(b1);
    for (let i = 0; i < 784; i++) {
        const pixel = pixels[i] / 255;
        for (let j = 0; j < 64; j++) {
            hidden[j] += pixel * w1[i * 64 + j];
        }
    }

    const scores = Array.from(b2);
    for (let i = 0; i < 64; i++) {
        hidden[i] = Math.max(0, hidden[i]);
        for (let j = 0; j < 10; j++) {
            scores[j] += hidden[i] * w2[i * 10 + j];
        }
    }

    // softmax for the highest scoring digit
    const best = Math.max(...scores);
    let total = 0;
    for (const score of scores) {
        total += Math.exp(score - best);
    }
    return { digit: scores.indexOf(best), confidence: 1 / total };
}
