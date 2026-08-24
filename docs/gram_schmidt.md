Gram-Schmidt Orthogonalisation

Given the columns of a matrix A:

A = [a₁ a₂ ... aₙ]

The first orthonormal vector is:

q₁ = a₁ / ||a₁||

For each remaining column:

uⱼ = aⱼ - Σ(qᵢᵀaⱼ)qᵢ

where i runs from 1 to j-1.

Then normalize:

qⱼ = uⱼ / ||uⱼ||

The resulting matrix Q contains orthonormal columns.

Therefore:



Numerical Verification

The feature matrix contains 57 observations and 11 numeric features, so the resulting matrix Q has dimensions 57 × 11.

I verified that QᵀQ is numerically equal to the identity matrix.

Using a tolerance of 10⁻¹⁰, the numerical test returned:

True

The maximum absolute deviation from the identity matrix was:

3.5888653160398576 × 10⁻¹³

This is much smaller than the accepted tolerance of 10⁻¹⁰.

The tolerance is necessary because floating-point arithmetic introduces small rounding errors during the projection and normalisation calculations. Therefore, QᵀQ does not need to be exactly equal to I; it only needs to be sufficiently close.