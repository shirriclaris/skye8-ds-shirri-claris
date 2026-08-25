import numpy as np
import pytest

from src.linalg_scratch import (
    matrix_multiply,
    transpose,
    determinant,
    inverse,
    projection,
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


    