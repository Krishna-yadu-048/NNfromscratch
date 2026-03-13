import numpy as np
from training.loss import cross_entropy
from utils.metrics import accuracy


class Trainer:

    def __init__(self, model, learning_rate=0.01, batch_size=64):

        self.model = model
        self.lr = learning_rate
        self.batch_size = batch_size

    def train(self, X, y, epochs):

        n = X.shape[0]

        history = {
            "loss": [],
            "accuracy": []
        }

        for epoch in range(epochs):

            indices = np.random.permutation(n)
            X = X[indices]
            y = y[indices]

            for i in range(0, n, self.batch_size):

                X_batch = X[i:i+self.batch_size]
                y_batch = y[i:i+self.batch_size]

                output = self.model.forward(X_batch)

                self.model.backward(X_batch, y_batch, self.lr)

            output = self.model.forward(X)

            loss = cross_entropy(output, y)
            acc = accuracy(output, y)

            history["loss"].append(loss)
            history["accuracy"].append(acc)

            print(f"Epoch {epoch+1}/{epochs} Loss:{loss:.4f} Accuracy:{acc:.4f}")

        return history