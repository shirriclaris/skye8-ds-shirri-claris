Projection Derivation

1. The projection can be written as:

b_hat = Ax_hat

The residual is:

r = b - b_hat

For b_hat to be the closest point in the column space of A,
the residual must be perpendicular to the column space.

Therefore:

Aᵀr = 0

Substitute r:

Aᵀ(b - Ax_hat) = 0

Aᵀb - AᵀAx_hat = 0

Therefore:

AᵀAx_hat = Aᵀb

If AᵀA is invertible:
x_hat = (AᵀA)⁻¹Aᵀb

2. Final Projection Formula

Since:

b_hat = Ax_hat

we get:

b_hat = A(AᵀA)⁻¹Aᵀb


3. Residual

The residual is:

r = b - b_hat

and:

Aᵀr = 0

Therefore, the residual is orthogonal to the column space of A.

Residual Orthogonality

The projection of b onto the column space of A is:

b̂ = A(AᵀA)⁻¹Aᵀb

The residual is:

r = b - b̂

The residual is orthogonal to the column space of A, which means:

Aᵀr = 0

This was verified numerically in the tests using a tolerance of 1e-10.