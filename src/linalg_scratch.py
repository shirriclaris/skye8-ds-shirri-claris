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


def inverse(A):
    """
    Calculate the inverse of a 2x2 or 3x3 matrix.
    """
    rows, cols = A.shape

    if rows != cols:
        raise ValueError("Inverse requires a square matrix.")

    det = determinant(A)

    if det == 0:
        raise ValueError("Matrix is singular and has no inverse.")

    if rows == 2:
        result = np.array([
            [A[1, 1], -A[0, 1]],
            [-A[1, 0], A[0, 0]]
        ])

        return result / det

    if rows == 3:
        cofactors = np.zeros((3, 3))

        for i in range(3):
            for j in range(3):
                minor = np.delete(
                    np.delete(A, i, axis=0),
                    j,
                    axis=1
                )

                sign = (-1) ** (i + j)
                cofactors[i, j] = sign * determinant(minor)

        adjugate = transpose(cofactors)

        return adjugate / det

    raise ValueError("Only 2x2 and 3x3 matrices are supported.")

def projection(A, b):
    """
    Project vector b onto the column space of A.
    """
    At = transpose(A)

    AtA = matrix_multiply(At, A)

    AtA_inverse = inverse(AtA)

    Atb = matrix_multiply(At, b.reshape(-1, 1))

    x_hat = matrix_multiply(AtA_inverse, Atb)

    b_hat = matrix_multiply(A, x_hat)

    return b_hat.flatten()

def gram_schmidt(A):
    """
    Orthonormalize the columns of A using Gram-Schmidt.
    """
    rows, cols = A.shape

    Q = np.zeros((rows, cols))

    for j in range(cols):
        v = A[:, j].copy()

        for i in range(j):
            projection = np.dot(Q[:, i], A[:, j])
            v = v - projection * Q[:, i]

        norm = np.sqrt(np.dot(v, v))

        if norm == 0:
            raise ValueError("Columns are linearly dependent.")

        Q[:, j] = v / norm

    return Q

def solve_linear_system(A, b):
    """
    Solve Ax = b using Gaussian elimination with partial pivoting.
    No np.linalg functions are used.
    """
    A = A.astype(float).copy()
    b = b.astype(float).reshape(-1, 1).copy()

    n = A.shape[0]

    if A.shape[1] != n:
        raise ValueError("A must be square.")

    if b.shape[0] != n:
        raise ValueError("A and b have incompatible dimensions.")

    # Forward elimination
    for i in range(n):

        # Find the row with the largest pivot
        pivot_row = i

        for r in range(i + 1, n):
            if abs(A[r, i]) > abs(A[pivot_row, i]):
                pivot_row = r

        if abs(A[pivot_row, i]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular.")

        # Swap rows
        if pivot_row != i:
            A[[i, pivot_row]] = A[[pivot_row, i]]
            b[[i, pivot_row]] = b[[pivot_row, i]]

        # Eliminate entries below pivot
        for r in range(i + 1, n):
            factor = A[r, i] / A[i, i]

            for c in range(i, n):
                A[r, c] -= factor * A[i, c]

            b[r, 0] -= factor * b[i, 0]

    # Back substitution
    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        total = 0.0

        for j in range(i + 1, n):
            total += A[i, j] * x[j]

        x[i] = (b[i, 0] - total) / A[i, i]

    return x

