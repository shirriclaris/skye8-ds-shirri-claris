import numpy as np
import pytest

from src.linalg_scratch import (
    matrix_multiply,
    transpose,
    determinant,
    inverse,
    projection,
    gram_schmidt,
    mse_gradient,
    mse_loss,
    bce_gradient,
    bce_loss,
    finite_difference_gradient,
    pca_eigen,
)


def test_matrix_multiply_2x2():
    A = np.array([
        [1, 2],
        [3, 4]
    ])

    B = np.array([
        [5, 6],
        [7, 8]
    ])

    result = matrix_multiply(A, B)
    expected = np.matmul(A, B)

    np.testing.assert_array_equal(result, expected)


def test_matrix_multiply_3x3():
    A = np.array([
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ])

    B = np.array([
        [9, 8, 7],
        [6, 5, 4],
        [3, 2, 1]
    ])

    result = matrix_multiply(A, B)
    expected = np.matmul(A, B)

    np.testing.assert_array_equal(result, expected)


def test_matrix_multiply_incompatible_shapes():
    A = np.array([
        [1, 2],
        [3, 4]
    ])

    B = np.array([
        [1, 2, 3]
    ])

    with pytest.raises(ValueError):
        matrix_multiply(A, B)


def test_transpose_2x3():
    A = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    result = transpose(A)
    expected = np.transpose(A)

    np.testing.assert_array_equal(result, expected)


def test_transpose_3x2():
    A = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    result = transpose(A)
    expected = np.transpose(A)

    np.testing.assert_array_equal(result, expected)


def test_determinant_2x2():
    A = np.array([
        [4, 7],
        [2, 6]
    ])

    result = determinant(A)
    expected = np.linalg.det(A)

    np.testing.assert_allclose(result, expected)


def test_determinant_3x3():
    A = np.array([
        [1, 2, 3],
        [0, 4, 5],
        [1, 0, 6]
    ])

    result = determinant(A)
    expected = np.linalg.det(A)

    np.testing.assert_allclose(result, expected)


def test_determinant_non_square():
    A = np.array([
        [1, 2, 3],
        [4, 5, 6]
    ])

    with pytest.raises(ValueError):
        determinant(A)


def test_inverse_2x2():
    A = np.array([
        [4, 7],
        [2, 6]
    ])

    result = inverse(A)
    expected = np.linalg.inv(A)

    np.testing.assert_allclose(result, expected)


def test_inverse_3x3():
    A = np.array([
        [1, 2, 3],
        [0, 4, 5],
        [1, 0, 6]
    ])

    result = inverse(A)
    expected = np.linalg.inv(A)

    np.testing.assert_allclose(result, expected)


def test_inverse_singular_matrix():
    A = np.array([
        [1, 2],
        [2, 4]
    ])

    with pytest.raises(ValueError):
        inverse(A)


def test_projection_onto_column_space():
    A = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    b = np.array([2, 3, 4], dtype=float)

    result = projection(A, b)

    expected = A @ np.linalg.inv(A.T @ A) @ A.T @ b

    np.testing.assert_allclose(result, expected)


def test_projection_residual_is_orthogonal():
    A = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    b = np.array([2, 3, 4], dtype=float)

    projected = projection(A, b)

    residual = b - projected

    result = A.T @ residual

    np.testing.assert_allclose(
        result,
        np.zeros(A.shape[1]),
        atol=1e-10
    )


def test_gram_schmidt_orthonormality():
    A = np.array([
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0]
    ])

    Q = gram_schmidt(A)

    np.testing.assert_allclose(
        Q.T @ Q,
        np.eye(A.shape[1]),
        atol=1e-10
    )


def test_mse_gradient_against_finite_difference():
    X = np.array([
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0],
        [1.0, 5.0]
    ])

    y = np.array([2.0, 3.0, 4.0, 5.0])
    w = np.array([0.5, 1.2])

    analytical = mse_gradient(X, y, w)

    numerical = finite_difference_gradient(
        mse_loss,
        X,
        y,
        w
    )

    np.testing.assert_allclose(
        analytical,
        numerical,
        atol=1e-5
    )


def test_mse_loss():
    X = np.array([
        [1.0, 2.0],
        [1.0, 3.0],
        [1.0, 4.0]
    ])

    y = np.array([2.0, 3.0, 4.0])
    w = np.array([0.0, 1.0])

    result = mse_loss(X, y, w)

    expected = np.mean((X @ w - y) ** 2)

    np.testing.assert_allclose(result, expected)


def test_bce_gradient_against_finite_difference():
    X = np.array([
        [1.0, 0.5],
        [1.0, 1.5],
        [1.0, 2.5],
        [1.0, 3.5]
    ])

    y = np.array([0.0, 0.0, 1.0, 1.0])
    w = np.array([0.2, 0.7])

    analytical = bce_gradient(X, y, w)

    numerical = finite_difference_gradient(
        bce_loss,
        X,
        y,
        w
    )

    np.testing.assert_allclose(
        analytical,
        numerical,
        atol=1e-5
    )


def test_bce_loss():
    X = np.array([
        [1.0, 0.5],
        [1.0, 1.5],
        [1.0, 2.5],
        [1.0, 3.5]
    ])

    y = np.array([0.0, 0.0, 1.0, 1.0])
    w = np.array([0.2, 0.7])

    result = bce_loss(X, y, w)

    assert result > 0
    assert np.isfinite(result)


def test_pca_eigen():
    X = np.array([
        [2.0, 1.0, 3.0],
        [3.0, 2.0, 4.0],
        [4.0, 4.0, 5.0],
        [5.0, 3.0, 6.0],
        [6.0, 5.0, 7.0]
    ])

    components, eigenvalues, X_centered = pca_eigen(X)

    # PCA should return one component per feature.
    assert components.shape == (3, 3)

    # There should be one eigenvalue per component.
    assert eigenvalues.shape == (3,)

    # Centered data should have approximately zero mean.
    np.testing.assert_allclose(
        np.mean(X_centered, axis=0),
        np.zeros(3),
        atol=1e-10
    )

    # Principal components should be orthonormal.
    np.testing.assert_allclose(
        components.T @ components,
        np.eye(3),
        atol=1e-6
    )

    # Eigenvalues should be sorted from largest to smallest.
    assert np.all(np.diff(eigenvalues) <= 0)

    # Variances cannot be negative.
    assert np.all(eigenvalues >= -1e-10)
def test_pca_sign_handling():
    X = np.array([
        [1.0, 2.0],
        [2.0, 4.0],
        [3.0, 6.0],
        [4.0, 8.0]
    ])

    components, _, _ = pca_eigen(X)

    component = components[:, 0]
    flipped = -component

    similarity = abs(np.dot(component, flipped))

    np.testing.assert_allclose(
        similarity,
        np.dot(component, component),
        atol=1e-10
    )

def test_pca_against_sklearn():
    from sklearn.decomposition import PCA

    X = np.array([
        [2.0, 1.0, 3.0],
        [3.0, 2.0, 4.0],
        [4.0, 4.0, 5.0],
        [5.0, 3.0, 6.0],
        [6.0, 5.0, 7.0]
    ])

    components_scratch, eigenvalues_scratch, _ = pca_eigen(X)

    pca = PCA()
    pca.fit(X)

    components_sklearn = pca.components_.T
    eigenvalues_sklearn = pca.explained_variance_

    np.testing.assert_allclose(
        eigenvalues_scratch,
        eigenvalues_sklearn,
        atol=1e-8
    )

    for i in range(components_scratch.shape[1]):
        correlation = np.dot(
            components_scratch[:, i],
            components_sklearn[:, i]
        )

        assert np.isclose(
            abs(correlation),
            1.0,
            atol=1e-6
        )

    for i in range(components_scratch.shape[1]):
        if np.dot(
            components_scratch[:, i],
            components_sklearn[:, i]
        ) < 0:
            components_sklearn[:, i] *= -1

    np.testing.assert_allclose(
        components_scratch,
        components_sklearn,
        atol=1e-6
    )