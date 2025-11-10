
    """Python Basics with NumPy - Mini Project

This script includes fundamental operations commonly used in machine learning pipelines:
- Sigmoid function
- Vectorization and reshaping
- Normalization
- Softmax function
- L1 and L2 loss calculations
    """


import math
import numpy as np

def basic_sigmoid(x):
    return 1 / (1 + math.exp(-x))

def numpy_sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    s = 1 / (1 + np.exp(-x))
    ds = s * (1 - s)
    return ds

def image_to_vector(image):
    return image.reshape(-1, 1)

def normalize_rows(x):
    x_norm = np.linalg.norm(x, ord=2, axis=1, keepdims=True)
    return x / x_norm

def softmax(x):
    x_exp = np.exp(x)
    x_sum = np.sum(x_exp, axis=1, keepdims=True)
    return x_exp / x_sum

def l1_loss(yhat, y):
    return np.sum(np.abs(yhat - y))

def l2_loss(yhat, y):
    return np.sum((yhat - y)**2)


if __name__ == "__main__":
    print("Example sigmoid:", basic_sigmoid(1))
    print("Example numpy sigmoid:", numpy_sigmoid(np.array([1, 2, 3])))
