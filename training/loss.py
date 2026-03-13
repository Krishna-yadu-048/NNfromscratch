import numpy as np


def cross_entropy(y_pred, y_true):

    m = y_true.shape[0]

    loss = -np.sum(y_true * np.log(y_pred + 1e-8)) / m

    return loss