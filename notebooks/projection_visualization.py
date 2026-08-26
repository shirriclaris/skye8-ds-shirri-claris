import numpy as np
import matplotlib.pyplot as plt

from src.linalg_scratch import projection


# 2D projection
A = np.array([
    [1, 2],
    [2, 1]
], dtype=float)

b = np.array([3, 1], dtype=float)

b_hat = projection(A, b)

residual = b - b_hat

print("Original vector:", b)
print("Projected vector:", b_hat)
print("Residual:", residual)
print("A^T residual:", A.T @ residual)


# Column space of A
t = np.linspace(-1, 4, 100)

line = A.flatten()[:, None] * t

plt.figure()

plt.plot(line[0], line[1], label="Column space of A")

plt.quiver(
    0, 0,
    b[0], b[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    label="b"
)

plt.quiver(
    0, 0,
    b_hat[0], b_hat[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    label="Projection"
)

plt.quiver(
    b_hat[0], b_hat[1],
    residual[0], residual[1],
    angles="xy",
    scale_units="xy",
    scale=1,
    label="Residual"
)

plt.xlim(-1, 4)
plt.ylim(-1, 4)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Projection of b onto the Column Space of A")
plt.grid()
plt.legend()

plt.show()