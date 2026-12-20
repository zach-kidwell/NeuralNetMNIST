# MNIST Neural Network

[Try the demo](https://zach-kidwell.github.io/NeuralNetMNIST/)

I built a neural network from scratch in Python using NumPy to recognize handwritten digits. It got 9,726 out of 10,000 test images right (97.26%).

To run it locally, run these commands and open http://127.0.0.1:5000.

    python -m pip install -r requirements.txt
    python app.py

I included the trained model. To train it again, run `python train.py` and then `python export.py` to update the browser demo.
