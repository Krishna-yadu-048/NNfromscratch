# Neural Network From Scratch (MNIST)

This project implements a **fully connected neural network from scratch using NumPy** to classify handwritten digits from the MNIST dataset. The goal of the project was to better understand how neural networks work internally by building the core components manually instead of relying on deep learning frameworks such as TensorFlow or PyTorch.

## Project Overview

The model is trained on the **MNIST handwritten digit dataset**, which contains 70,000 grayscale images of digits (0–9). Each image is 28×28 pixels and is flattened into a 784-dimensional input vector.

The neural network architecture used in this project is intentionally simple:

* **Input layer:** 784 neurons (flattened image)
* **Hidden layer:** 128 neurons with ReLU activation
* **Output layer:** 10 neurons with Softmax activation

Training is performed using **mini-batch gradient descent** and **backpropagation**, with **cross-entropy loss** used as the objective function.

## Methods Implemented

To build the neural network from scratch, the following components were implemented manually:

* **Dense (Fully Connected) Layers**
  Matrix multiplication with learnable weights and biases.

* **Activation Functions**

  * ReLU for the hidden layer
  * Softmax for output probabilities

* **Loss Function**
  Cross-entropy loss for multi-class classification.

* **Backpropagation**
  Gradients are computed manually and used to update parameters via gradient descent.

* **Weight Initialization**
  He initialization is used for stable training with ReLU activations.

## Training Process

The training loop performs the following steps:

1. Shuffle the dataset each epoch
2. Split data into mini-batches
3. Perform forward propagation
4. Compute cross-entropy loss
5. Perform backpropagation
6. Update weights using gradient descent

The model is trained for several epochs while tracking **loss** and **accuracy** to monitor learning progress.

## Model Evaluation

The trained model is evaluated using:

* **Accuracy on the test set**
* **Confusion matrix** to analyze class-level performance
* **Misclassified image visualization** to inspect common prediction errors
* **Feature visualization** of the first layer weights to observe learned patterns

## Interactive Visualization

A **Streamlit dashboard** is included to visualize:

* Training loss and accuracy
* Model evaluation results
* Confusion matrix
* Misclassified examples
* Learned feature detectors

This makes it easier to interpret how the model behaves and understand what it learns during training.

## What I Learned

This project helped me understand the internal mechanics of neural networks, including how **forward propagation, loss calculation, and backpropagation interact to train a model**. Implementing the training pipeline manually also reinforced how gradient descent updates weights and how design choices such as activation functions and initialization affect learning stability.

Building the visualization dashboard also highlighted the importance of **model interpretability and performance monitoring** when developing machine learning systems.
