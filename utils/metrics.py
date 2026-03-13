import numpy as np


def accuracy(predictions, labels):

    pred = np.argmax(predictions, axis=1)
    true = np.argmax(labels, axis=1)

    return np.mean(pred == true)