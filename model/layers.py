import numpy as np


class Dense:

    def __init__(self, input_size, output_size):

        # He initialization for ReLU
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.bias = np.zeros((1, output_size))

    def forward(self, X):

        self.input = X
        self.output = np.dot(X, self.weights) + self.bias

        return self.output

    def backward(self, d_output, learning_rate):

        m = self.input.shape[0]

        # Gradients
        d_weights = np.dot(self.input.T, d_output)
        d_bias = np.sum(d_output, axis=0, keepdims=True)

        # Gradient to previous layer
        d_input = np.dot(d_output, self.weights.T)

        # Update parameters
        self.weights -= learning_rate * d_weights
        self.bias -= learning_rate * d_bias

        return d_input