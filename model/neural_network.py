import numpy as np
from model.layers import Dense
from model.activations import relu, relu_derivative, softmax


class NeuralNetwork:

    def __init__(self):

        self.layer1 = Dense(784, 128)
        self.layer2 = Dense(128, 10)

    def forward(self, X):

        # Layer 1
        self.z1 = self.layer1.forward(X)
        self.a1 = relu(self.z1)

        # Layer 2
        self.z2 = self.layer2.forward(self.a1)
        self.output = softmax(self.z2)

        return self.output

    def backward(self, X, y, learning_rate):

        m = y.shape[0]

        d_loss = (self.output - y) / m

        d_a1 = self.layer2.backward(d_loss, learning_rate)

        d_z1 = d_a1 * relu_derivative(self.z1)

        self.layer1.backward(d_z1, learning_rate)