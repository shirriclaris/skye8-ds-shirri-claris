# Linear Algebra Notes

## Power Iteration

Power iteration is an iterative method for finding the eigenvector associated with the eigenvalue of largest magnitude.

Let A be a square matrix and let v be a non-zero starting vector.

At each iteration, calculate:

w = A v

Then normalise the result:

v_new = w / ||w||

The process is repeated until the vector stops changing significantly.

If the dominant eigenvalue is unique and its magnitude is strictly larger than the second-largest eigenvalue, the iteration converges to the corresponding dominant eigenvector.

The convergence depends on the ratio between the magnitude of the second-largest eigenvalue and the dominant eigenvalue.

A larger gap between the first and second eigenvalues generally produces faster convergence, while a smaller gap produces slower convergence.



## Principal Component Analysis

PCA finds directions in the data that capture the greatest amount of variance.

First, the feature matrix is centred by subtracting the mean of each feature from every observation.

If X is the centred data matrix, the covariance matrix is:

C = XᵀX / (n - 1)

The principal components are the eigenvectors of this covariance matrix.

If:

C v = λ v

then v is an eigenvector of the covariance matrix and λ is the variance explained in that direction.

The eigenvectors are ordered according to their eigenvalues from largest to smallest. The eigenvector with the largest eigenvalue is the first principal component, the second-largest eigenvalue gives the second principal component, and so on.

Therefore, PCA can be calculated by eigendecomposing the covariance matrix.

PCA can also be calculated using the singular value decomposition of the centred data matrix:

X = U S Vᵀ

Substituting this into the covariance matrix gives:

C = XᵀX / (n - 1)

C = (V Sᵀ Uᵀ)(U S Vᵀ) / (n - 1)

Because UᵀU = I:

C = V S² Vᵀ / (n - 1)

Therefore, the columns of V are the eigenvectors of the covariance matrix, and the corresponding covariance eigenvalues are:

λ = S² / (n - 1)

This shows why PCA computed using covariance-matrix eigendecomposition and PCA computed using SVD should produce the same principal directions.

The signs of eigenvectors are not unique. If v is an eigenvector, then -v is also an eigenvector for the same eigenvalue. Therefore, two correct PCA implementations may return corresponding components with opposite signs.

To compare the two implementations directly, a consistent sign convention is required. I will choose the sign so that the element with the largest absolute magnitude in each component is positive. This changes only the sign and not the direction represented by the component.