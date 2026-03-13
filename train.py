from data.mnist_loader import load_mnist
from model.neural_network import NeuralNetwork
from training.trainer import Trainer
from utils.model_io import save_model
import pickle

X, y = load_mnist()

X = X[:20000]
y = y[:20000]

model = NeuralNetwork()

trainer = Trainer(model)

history = trainer.train(X, y, epochs=10)

save_model(model, "saved_models/mnist_nn.pkl")

with open("saved_models/history.pkl", "wb") as f:
    pickle.dump(history, f)