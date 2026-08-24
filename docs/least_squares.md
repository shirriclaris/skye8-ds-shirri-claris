 Least-Squares Regression

We want to find the coefficient vector beta that gives the best fit of the target y using the feature matrix X.

The linear model is:

y ≈ X beta

The residual is:

r = y - X beta

We minimise the sum of squared residuals:

||y - X beta||²

The least-squares solution satisfies the normal equations:

XᵀX beta = Xᵀy

If XᵀX is invertible, then:

beta = (XᵀX)⁻¹Xᵀy

This gives the least-squares coefficient vector using the normal-equation approach.

Solving the Normal Equations

The feature matrix X has 11 columns, so XᵀX is an 11 × 11 matrix.

Our inverse function is intentionally limited to 2 × 2 and 3 × 3 matrices, so it cannot be used directly to invert XᵀX.

Instead, the normal equations are treated as a linear system:

(XᵀX)β = Xᵀy

This system can be solved using Gaussian elimination without explicitly computing the inverse.

This approach still implements the normal-equation method while avoiding the need for a general matrix inverse.


 Numerical Comparison

Three least-squares solutions were calculated:

1. Normal equations
2. QR decomposition using the implemented Gram-Schmidt algorithm
3. NumPy's np.linalg.lstsq

The sum of squared errors (SSE) was:

Normal equations:
846.7357018382764

QR:
846.7357018382753

np.linalg.lstsq:
846.7357018382803

The three SSE values are extremely close, and the coefficient vectors are also numerically almost identical for this dataset.

The np.linalg.lstsq solution reported a numerical rank of 11, meaning the design matrix was treated as full rank.

Conditioning of the Design Matrix

The condition number of the feature matrix X was:

21168524.469640736

This is approximately:

2.12 × 10⁷

which confirms that the design matrix is very poorly conditioned.

The two columns identified as causing the near-linear dependence are corpus_hours and corpus_minutes."

These columns represent the same underlying quantity in different units. One hour corresponds to approximately 60 minutes.

Their correlation was:

0.9999987610052539

The maximum deviation of corpus_minutes from 60 × corpus_hours was 8.61 minutes. Therefore, the columns are not exactly identical, but they are extremely close to being linearly dependent.

 Why Conditioning Matters

A large condition number means that small numerical errors in the input or calculations can produce relatively large changes in the computed solution.

The normal-equation method is particularly sensitive because it forms XᵀX. The condition number of XᵀX is approximately the square of the condition number of X. Therefore, forming XᵀX greatly magnifies the numerical conditioning problem.

The QR method avoids explicitly forming XᵀX and is therefore numerically more stable.

The np.linalg.lstsq method also uses a numerically stable least-squares algorithm rather than relying on the normal equations.

For this particular dataset, the three coefficient vectors happened to be extremely close despite the large condition number. However, the condition number shows that the problem is numerically sensitive, and the normal-equation formulation is theoretically less stable because it squares the conditioning.

The important issue is therefore not that the coefficients are dramatically different in this particular run, but that the redundant information in corpus_hours and corpus_minutes makes the design matrix ill-conditioned and makes normal equations more vulnerable to floating-point error.