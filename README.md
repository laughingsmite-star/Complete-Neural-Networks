# 🧠 Complete Neural Networks — From Mathematics to Implementation

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-blue?logo=numpy)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

A practical and educational implementation of an **Artificial Neural Network (ANN)** using Python and TensorFlow/Keras to recognize handwritten digits from the MNIST dataset.

This repository accompanies the Neural Networks educational tutorial by **Tech Tales**.

The project explores the mathematical foundations of neural networks and demonstrates how a model learns patterns from data through forward propagation, loss calculation, backpropagation, and optimization.

---

## 🎯 Project Overview

How does a computer recognize handwritten digits?

A neural network learns patterns from numerical pixel values and uses those learned patterns to classify images.

In this project, we build a fully connected neural network that takes a 28 × 28 grayscale image as input and predicts one of ten possible digits (0–9).

### Topics Covered

- Artificial neurons
- Weights and biases
- Weighted sums
- Activation functions
- ReLU, Sigmoid, and Tanh
- Forward propagation
- Loss functions
- Derivatives and gradients
- Chain Rule
- Backpropagation
- Gradient Descent
- Neural network training
- Handwritten digit classification

---

## 🏗️ Neural Network Architecture

The model uses a feedforward, fully connected neural network.

```text
       INPUT IMAGE
          28 × 28
             |
             v
          FLATTEN
          784 Units
             |
             v
       HIDDEN LAYER
        128 Neurons
           ReLU
             |
             v
       OUTPUT LAYER
        10 Neurons
          Softmax
             |
             v
      PREDICTED DIGIT
          0 – 9
```

### Architecture Details

| Layer | Configuration |
|---|---|
| Input | 28 × 28 |
| Flatten | 784 features |
| Hidden Dense Layer | 128 neurons |
| Hidden Activation | ReLU |
| Output Dense Layer | 10 neurons |
| Output Activation | Softmax |

---

## ⚙️ Model Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Metric | Accuracy |
| Epochs | 5 |
| Batch Size | 32 |
| Validation Split | 10% |
| Random Seed | 42 |

---

## 📊 Dataset — MNIST

The project uses the MNIST Handwritten Digit Dataset.

- 60,000 training images.
- 10,000 testing images.
- Image dimensions: 28 × 28 pixels.
- Grayscale images.
- 10 classes representing digits 0–9.

Pixel values are normalized from the range [0, 255] to [0, 1] before training.

---

## 🛠️ Technologies Used

- **Python** — Programming language.
- **TensorFlow / Keras** — Neural network development and training.
- **NumPy** — Numerical computation.
- **Matplotlib** — Data visualization.
- **Jupyter Notebook** — Interactive development and experimentation.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/laughingsmite-star/Complete-Neural-Networks.git
```

### 2. Navigate to the Project

```bash
cd Complete-Neural-Networks
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install tensorflow numpy matplotlib jupyter
```

### 5. Run the Jupyter Notebook

```bash
jupyter notebook mnist_neural_network.ipynb
```

Execute the notebook cells sequentially.

### 6. Run the Python Implementation

```bash
python scripts/run_mnist.py
```

The script trains the neural network, evaluates its performance on the test dataset, and saves the training and evaluation results.

---

## 📈 Model Evaluation

The implementation evaluates the trained model on the MNIST test dataset.

The following results are generated:

- Test loss.
- Test accuracy.
- Training accuracy.
- Validation accuracy.
- Training loss.
- Validation loss.
- Predictions for sample handwritten digits.
- Comparison between predicted and actual labels.

Actual evaluation metrics are produced by running the implementation.

---

## 📁 Repository Structure

```text
Complete-Neural-Networks/
│
├── README.md
│
├── mnist_neural_network.ipynb
│
├── scripts/
│   └── run_mnist.py
│
└── assets/
    └── data/
        └── mnist_results.json
```

**Note:** The results JSON file is generated when the Python script runs. The script expects to be inside the `scripts/` directory.

---

## 🎓 Learning Outcomes

After completing this project, you should understand:

1. How artificial neurons work.
2. How weights and biases influence predictions.
3. Why activation functions are necessary.
4. How forward propagation works.
5. How loss functions measure errors.
6. How derivatives and gradients help learning.
7. How backpropagation updates model parameters.
8. How gradient-based optimization works.
9. How to train and evaluate a neural network.
10. How to implement an ANN using TensorFlow.

---

## 🎥 Watch the Complete Tutorial

**Neural Networks Explained From Scratch | Complete Deep Learning Tutorial with Python & TensorFlow**

📺 YouTube: [ADD YOUR PUBLISHED VIDEO LINK]

The tutorial covers the mathematical foundations, working principles, and practical implementation of neural networks.

---

## 🔮 Future Improvements

- Experiment with different hidden-layer sizes.
- Compare activation functions.
- Experiment with different optimizers.
- Tune learning rates and batch sizes.
- Implement regularization techniques.
- Visualize the learning process.
- Extend the model to Convolutional Neural Networks (CNNs).
- Compare ANN and CNN performance.

---

## 🤝 Contributions

Suggestions, improvements, and discussions are welcome!

Feel free to fork this repository, experiment with the architecture, and submit pull requests.

If you find this project useful, consider giving it a ⭐.

---

## 👨‍💻 Created By

**laughingsmite-star**

Part of the educational content initiative **Tech Tales**.

Exploring Artificial Intelligence, Machine Learning, Deep Learning, and the mathematics behind intelligent systems.

---

*Understand the mathematics. Build the model. Discover how machines learn.*
