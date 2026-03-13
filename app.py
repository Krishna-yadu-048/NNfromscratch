import streamlit as st
import numpy as np
import pickle

from data.mnist_loader import load_mnist
from utils.model_io import load_model
from utils.metrics import accuracy
from utils.visualization import (
    training_plot,
    confusion_matrix_plot,
    misclassified_images,
    weight_visualization
)

#page config

st.set_page_config(
    page_title="Neural Network From Scratch",
    page_icon="🧠",
    layout="wide"
)

#loading cache data
@st.cache_data
def load_dataset():
    return load_mnist()


@st.cache_resource
def load_trained_model():
    return load_model("saved_models/mnist_nn.pkl")


@st.cache_data
def load_training_history():
    with open("saved_models/history.pkl", "rb") as f:
        history = pickle.load(f)
    return history


# loading data and model

model = load_trained_model()
history = load_training_history()

X, y = load_dataset()

X_test = X[60000:]
y_test = y[60000:]

pred = model.forward(X_test)
acc = accuracy(pred, y_test)

true = np.argmax(y_test, axis=1)
predicted = np.argmax(pred, axis=1)

#title 

st.title("🧠 Neural Network From Scratch")
st.markdown("### MNIST Classification using NumPy Only")

st.markdown("---")

#sidebar
st.sidebar.title("Project Overview")

st.sidebar.markdown("""
This project demonstrates a **Fully Connected Neural Network implemented from scratch using NumPy**.

Pipeline:

1️⃣ Load MNIST dataset  
2️⃣ Preprocess images  
3️⃣ Build Neural Network  
4️⃣ Train using Backpropagation  
5️⃣ Evaluate performance  
6️⃣ Visualize model behavior
""")

#tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Project Pipeline",
    "📈 Training Performance",
    "📉 Model Evaluation",
    "❌ Misclassified Samples",
    "🔍 Learned Features"
])

#Pipeline 

with tab1:

    st.header("Project Pipeline")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dataset")

        st.write("Dataset: MNIST Handwritten Digits")
        st.write("Images: 70,000")
        st.write("Image Size: 28 × 28")
        st.write("Classes: 10 digits")

    with col2:
        st.subheader("Neural Network Architecture")

        st.code("""
Input Layer: 784 neurons
Hidden Layer: 128 neurons (ReLU)
Output Layer: 10 neurons (Softmax)
        """)

    st.markdown("---")

    st.subheader("Training Process")

    st.markdown("""
Training steps implemented manually:

1. Forward propagation
2. Compute softmax probabilities
3. Calculate cross entropy loss
4. Backpropagation
5. Gradient descent weight updates
""")

#training performance tab

with tab2:

    st.header("Training Performance")

    fig = training_plot(history)
    st.pyplot(fig, use_container_width=False)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Final Training Accuracy", f"{history['accuracy'][-1]:.3f}")

    with col2:
        st.metric("Final Training Loss", f"{history['loss'][-1]:.3f}")

#evaluation tab

with tab3:

    st.header("Model Evaluation")

    st.metric("Test Accuracy", f"{acc:.3f}")

    st.subheader("Confusion Matrix")

    fig = confusion_matrix_plot(true, predicted)
    st.pyplot(fig, use_container_width=False)

#misclassified samples tab
with tab4:

    st.header("Misclassified Samples")

    st.write("Examples where the model made incorrect predictions.")

    fig = misclassified_images(X_test, y_test, pred)
    st.pyplot(fig, use_container_width=False)

# feature visualization tab

with tab5:

    st.header("Learned Feature Detectors")

    st.write("""
The first layer weights can be visualized as image filters.
Each neuron learns patterns such as edges, curves, and strokes.
""")

    fig = weight_visualization(model)
    st.pyplot(fig, use_container_width=False)

#footer

st.markdown("---")
st.caption("Neural Network implemented from scratch using NumPy | MSc AI Project")

