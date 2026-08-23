import numpy as np
import matplotlib.pyplot as plt

from src.linalg_scratch import projection


A = np.array([
    [1, 0],
    [0, 1],
    [1, 1]
], dtype=float)

b = np.array([2, 3, 4], dtype=float)

b_hat = projection(A, b)

residual = b - b_hat


fig = plt.figure()

ax = fig.add_subplot(111, projection="3d")


# Column space vectors
ax.quiver(
    0, 0, 0,
    A[0, 0], A[1, 0], A[2, 0],
    label="Column space of A"
)

ax.quiver(
    0, 0, 0,
    A[0, 1], A[1, 1], A[2, 1]
)


# Original vector b
ax.quiver(
    0, 0, 0,
    b[0], b[1], b[2],
    label="b"
)


# Projection
ax.quiver(
    0, 0, 0,
    b_hat[0], b_hat[1], b_hat[2],
    label="Projection"
)


# Residual
ax.quiver(
    b_hat[0], b_hat[1], b_hat[2],
    residual[0], residual[1], residual[2],
    label="Residual"
)


ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("3D Projection onto the Column Space of A")

ax.legend()

plt.show()