from sklearn.datasets import fetch_openml
import numpy as np


def load_mnist():

    mnist = fetch_openml("mnist_784", version=1, as_frame=False)

    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(int)

    # One-hot encoding
    y_onehot = np.zeros((y.size, 10))
    y_onehot[np.arange(y.size), y] = 1

    return X, y_onehot