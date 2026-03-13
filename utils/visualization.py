import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix

sns.set_theme(
    style="darkgrid",
    context="talk",
    palette="bright"
)


def training_plot(history):

    fig, ax = plt.subplots(figsize=(5,4))

    epochs = range(1, len(history["loss"]) + 1)

    ax.plot(epochs, history["loss"], label="Loss", linewidth=3)
    ax.plot(epochs, history["accuracy"], label="Accuracy", linewidth=3)

    ax.set_title("Training Performance")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Metric Value")

    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()

    return fig


def confusion_matrix_plot(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8,7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="viridis",
        linewidths=1,
        linecolor="white",
        square=True,
        cbar=True,
        ax=ax
    )

    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    plt.tight_layout()

    return fig


def misclassified_images(X, y_true, y_pred):

    true = np.argmax(y_true, axis=1)
    pred = np.argmax(y_pred, axis=1)

    wrong = np.where(true != pred)[0][:10]

    fig, axes = plt.subplots(2, 5, figsize=(7,3))

    for ax, i in zip(axes.flatten(), wrong):

        ax.imshow(X[i].reshape(28,28), cmap="gray")
        ax.set_title(f"{true[i]} → {pred[i]}", fontsize=10)
        ax.axis("off")

    plt.tight_layout()

    return fig


def weight_visualization(model):

    weights = model.layer1.weights

    fig, axes = plt.subplots(4,4, figsize=(5,5))

    for i, ax in enumerate(axes.flatten()):

        ax.imshow(weights[:, i].reshape(28,28), cmap="magma")
        ax.axis("off")

    plt.tight_layout()

    return fig

