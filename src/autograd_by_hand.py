import numpy as np

def mse_gradient(X, y, w):
    """
    Compute the gradient of mean squared error
    with respect to the model weights.
    """
    n = X.shape[0]

    y_pred = X @ w
    gradient = (2 / n) * (X.T @ (y_pred - y))

    return gradient

def mse_loss(X, y, w):
    """
    Compute mean squared error.
    """
    y_pred = X @ w
    return np.mean((y_pred - y) ** 2)


def finite_difference_gradient(loss_function, X, y, w, h=1e-5):
    """
    Compute the numerical gradient using central finite differences.
    """
    numerical_gradient = np.zeros_like(w, dtype=float)

    for i in range(len(w)):
        w_plus = w.copy()
        w_minus = w.copy()

        w_plus[i] += h
        w_minus[i] -= h

        numerical_gradient[i] = (
            loss_function(X, y, w_plus)
            - loss_function(X, y, w_minus)
        ) / (2 * h)

    return numerical_gradient


def sigmoid(z):
    """
    Compute the sigmoid function.
    """
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(X, y, w):
    """
    Compute binary cross-entropy loss.
    """
    z = X @ w
    p = sigmoid(z)

    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)

    return -np.mean(
        y * np.log(p) + (1 - y) * np.log(1 - p)
    )


def bce_gradient(X, y, w):
    """
    Compute the gradient of binary cross-entropy
    with respect to the model weights.
    """
    p = sigmoid(X @ w)

    return X.T @ (p - y) / len(y)


def gradient_descent(X, y, learning_rate, epochs, w=None):
    """
    Fit a linear model using full-batch gradient descent
    with mean squared error.
    """
    if w is None:
        w = np.zeros(X.shape[1], dtype=float)

    losses = []

    for _ in range(epochs):
        gradient = mse_gradient(X, y, w)
        w = w - learning_rate * gradient

        loss = mse_loss(X, y, w)
        losses.append(loss)

    return w, np.array(losses)


def two_layer_forward(X, W1, b1, W2, b2):
    """
    Forward pass for a two-layer neural network.

    Architecture:
        input -> tanh hidden layer -> linear output
    """
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)

    Z2 = A1 @ W2 + b2
    y_pred = Z2

    return Z1, A1, Z2, y_pred


def two_layer_backward(X, y, W1, b1, W2, b2):
    n = X.shape[0]

    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)

    Z2 = A1 @ W2 + b2
    y_pred = Z2

    dZ2 = (2 / n) * (y_pred - y)

    dW2 = A1.T @ dZ2
    db2 = np.sum(dZ2, axis=0, keepdims=True)

    dA1 = dZ2 @ W2.T

    dZ1 = dA1 * (1 - A1 ** 2)

    dW1 = X.T @ dZ1
    db1 = np.sum(dZ1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2

def numerical_gradient_network(X, y, W1, b1, W2, b2, parameter_name, h=1e-5):
    if parameter_name == "W1":
        parameter = W1
    elif parameter_name == "b1":
        parameter = b1
    elif parameter_name == "W2":
        parameter = W2
    elif parameter_name == "b2":
        parameter = b2
    else:
        raise ValueError("Unknown parameter name")

    numerical = np.zeros_like(parameter)

    for index in np.ndindex(parameter.shape):
        original = parameter[index]

        parameter[index] = original + h
        _, _, _, y_plus = two_layer_forward(
            X, W1, b1, W2, b2
        )
        loss_plus = np.mean((y_plus - y) ** 2)

        parameter[index] = original - h
        _, _, _, y_minus = two_layer_forward(
            X, W1, b1, W2, b2
        )
        loss_minus = np.mean((y_minus - y) ** 2)

        parameter[index] = original

        numerical[index] = (
            loss_plus - loss_minus
        ) / (2 * h)

    return numerical
