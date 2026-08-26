import numpy as np

from src.linalg_scratch import matrix_multiply, transpose
def power_iteration(A, max_iter=1000, tol=1e-10):
    """
    Find the dominant eigenvector using power iteration.

    Returns:
        eigenvalue: estimated dominant eigenvalue
        eigenvector: corresponding normalized eigenvector
        iterations: number of iterations performed
        convergence: list of eigenvalue estimates
    """
    n = A.shape[0]

    if A.shape[1] != n:
        raise ValueError("A must be square.")

    v = np.ones(n, dtype=float)
    v = v / np.sqrt(np.dot(v, v))

    convergence = []

    for iteration in range(1, max_iter + 1):
        w = np.zeros(n, dtype=float)

        for i in range(n):
            for j in range(n):
                w[i] += A[i, j] * v[j]

        norm = np.sqrt(np.dot(w, w))

        if norm == 0:
            raise ValueError("Power iteration failed: zero vector.")

        v_new = w / norm

        Av = np.zeros(n, dtype=float)

        for i in range(n):
            for j in range(n):
                Av[i] += A[i, j] * v_new[j]

        eigenvalue = np.dot(v_new, Av)

        convergence.append(eigenvalue)

        if np.sqrt(np.dot(v_new - v, v_new - v)) < tol:
            v = v_new
            break

        v = v_new

    return eigenvalue, v, iteration, convergence
def jacobi_eigen(A, max_iter=100, tol=1e-10):
    """
    Compute eigenvalues and eigenvectors of a symmetric matrix
    using the Jacobi eigenvalue algorithm.
    """
    n = A.shape[0]

    if A.shape[1] != n:
        raise ValueError("Matrix must be square.")

    D = A.copy().astype(float)
    V = np.eye(n)

    for _ in range(max_iter):
        p = 0
        q = 1
        largest = abs(D[p, q])

        for i in range(n):
            for j in range(i + 1, n):
                if abs(D[i, j]) > largest:
                    largest = abs(D[i, j])
                    p = i
                    q = j

        if largest < tol:
            break

        if D[p, p] == D[q, q]:
            theta = np.pi / 4
        else:
            theta = 0.5 * np.arctan(
                (2 * D[p, q]) / (D[p, p] - D[q, q])
            )

        c = np.cos(theta)
        s = np.sin(theta)

        R = np.eye(n)

        R[p, p] = c
        R[q, q] = c
        R[p, q] = -s
        R[q, p] = s

        D = transpose(R) @ D @ R
        V = V @ R

    eigenvalues = np.diag(D)

    return eigenvalues, V




def pca_eigen(X):
    """
    PCA using eigendecomposition of the covariance matrix.

    Returns:
        components: principal directions
        eigenvalues: variance associated with each component
        X_centered: centred input data
    """
    X_centered = X - np.mean(X, axis=0)

    covariance = (
        matrix_multiply(transpose(X_centered), X_centered)
        / (X_centered.shape[0] - 1)
    )

    # Compute the eigendecomposition using our Jacobi implementation.
    eigenvalues, eigenvectors = jacobi_eigen(covariance)

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    components = eigenvectors[:, order]

    return components, eigenvalues, X_centered


def pca_svd(X):
    """
    PCA using SVD of the centred data matrix.

    Returns:
        components: principal directions
        eigenvalues: variance associated with each component
        X_centered: centred input data
    """
    X_centered = X - np.mean(X, axis=0)

    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

    components = Vt.T
    eigenvalues = (S ** 2) / (X_centered.shape[0] - 1)

    return components, eigenvalues, X_centered
