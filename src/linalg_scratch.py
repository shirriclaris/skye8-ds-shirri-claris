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