import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Load WER data
df = pd.read_csv("data/raw/utterance_eval.csv")

# Use two features so the loss surface can be visualised
X = df[["duration_s", "speaking_rate_wps"]].to_numpy(dtype=float)
y = df["wer"].to_numpy(dtype=float)

# Standardise features
X = (X - X.mean(axis=0)) / X.std(axis=0)


def loss(w):
    """Mean squared error for the two-parameter model."""
    predictions = X @ w
    return np.mean((predictions - y) ** 2)


def gradient(w):
    """Analytical MSE gradient."""
    predictions = X @ w
    return (2 / len(y)) * (X.T @ (predictions - y))


def gradient_descent(start, learning_rate, epochs):
    """Gradient descent that records the parameter path."""
    w = start.copy()
    path = [w.copy()]

    for _ in range(epochs):
        w = w - learning_rate * gradient(w)
        path.append(w.copy())

    return np.array(path)


# Three learning rates from Stage D
learning_rates = [0.00001, 0.0003, 0.001]

# Starting point
start = np.array([2.0, 2.0])

paths = {}

for lr in learning_rates:
    paths[lr] = gradient_descent(
        start,
        lr,
        epochs=100
    )


# Create the loss surface
w1_values = np.linspace(-1, 3, 200)
w2_values = np.linspace(-1, 3, 200)

W1, W2 = np.meshgrid(w1_values, w2_values)

Z = np.zeros_like(W1)

for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        w = np.array([W1[i, j], W2[i, j]])
        Z[i, j] = loss(w)


# Plot contour
plt.figure(figsize=(9, 7))

contours = plt.contour(
    W1,
    W2,
    Z,
    levels=30
)

plt.clabel(contours, inline=True, fontsize=8)

# Plot gradient-descent paths
for lr, path in paths.items():

    # Only plot finite values
    finite = np.all(np.isfinite(path), axis=1)

    path = path[finite]

    if len(path) > 1:
        plt.plot(
            path[:, 0],
            path[:, 1],
            marker="o",
            markersize=3,
            label=f"Learning rate = {lr}"
        )

plt.xlabel("Weight: duration_s")
plt.ylabel("Weight: speaking_rate_wps")
plt.title("WER Loss Surface and Gradient Descent Paths")

plt.legend()
plt.grid(True)

plt.savefig(
    "docs/loss_surface_gradient_paths.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()