const button = document.querySelector("button");
const context = document.querySelector("canvas").getContext("2d");

function draw(pixels) {
    const image = context.createImageData(28, 28);
    for (let i = 0; i < pixels.length; i++) {
        const gray = pixels[i];
        image.data.set([gray, gray, gray, 255], i * 4);
    }
    context.putImageData(image, 0, 0);
}

async function loadFile(name) {
    const response = await fetch(name);
    if (!response.ok) {
        throw new Error(name);
    }
    return response.arrayBuffer();
}

async function start() {
    const files = await Promise.all([
        loadFile("weights.bin"), loadFile("images.bin"), loadFile("labels.bin")
    ]);
    const weights = new Float32Array(files[0]);
    const images = new Uint8Array(files[1]);
    const labels = new Uint8Array(files[2]);

    button.disabled = false;
    button.onclick = function () {
        const i = Math.floor(Math.random() * labels.length);
        const pixels = images.subarray(i * 784, (i + 1) * 784);
        const result = predict(pixels, weights);

        draw(pixels);
        document.getElementById("prediction").textContent = result.digit;
        document.getElementById("actual").textContent = labels[i];
        document.getElementById("confidence").textContent = (result.confidence * 100).toFixed(2) + "%";
        document.getElementById("result").hidden = false;
    };
}

start().catch(function () {
    document.getElementById("error").textContent = "Could not load the model or images. Please reload the page.";
});
