import numpy as np


def matrix_multiply(A, B):
    """
    Multiply two compatible matrices without using np.linalg.

    A must have shape (m, n)
    B must have shape (n, p)

    The result has shape (m, p).
    """
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            "Matrix dimensions are not compatible for multiplication."
        )

    m = A.shape[0]
    n = A.shape[1]
    p = B.shape[1]

    C = np.zeros((m, p))

    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]

    return C


def transpose(A):
    """
    Return the transpose of a matrix.

    If A has shape (m, n), the transpose has shape (n, m).
    """
    rows = A.shape[0]
    cols = A.shape[1]

    result = np.zeros((cols, rows))

    for i in range(rows):
        for j in range(cols):
            result[j, i] = A[i, j]

    return result


def determinant(A):
    """
    Calculate the determinant of a 2x2 or 3x3 matrix.
    """
    rows, cols = A.shape

    if rows != cols:
        raise ValueError("Determinant requires a square matrix.")

    if rows == 2:
        return (A[0, 0] * A[1, 1]) - (A[0, 1] * A[1, 0])

    if rows == 3:
        a = A[0, 0]
        b = A[0, 1]
        c = A[0, 2]

        d = A[1, 0]
        e = A[1, 1]
        f = A[1, 2]

        g = A[2, 0]
        h = A[2, 1]
        i = A[2, 2]

        return (
            a * (e * i - f * h)
            - b * (d * i - f * g)
            + c * (d * h - e * g)
        )

    raise ValueError("Only 2x2 and 3x3 matrices are supported.")