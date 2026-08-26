 # Linear Algebra Notes

 Matrix Multiplication

Let A be an m × n matrix and B be an n × p matrix.

The product AB is an m × p matrix.

The entry in row i and column j is obtained by multiplying the entries of row i of A by the corresponding entries of column j of B and adding the results:

C(i,j) = A(i,1)B(1,j) + A(i,2)B(2,j) + ... + A(i,n)B(n,j)

Equivalently,

C(i,j) = sum over k from 1 to n of A(i,k)B(k,j)

The dimensions must be compatible:

A: m × n
B: n × p
AB: m × p

The inner dimensions must match.

My implementation performs this calculation explicitly using nested loops rather than calling a matrix multiplication routine.

Transpose

The transpose of a matrix is obtained by exchanging its rows and columns.

If A is an m × n matrix, then its transpose A^T is an n × m matrix.

The entries satisfy:

A^T(i,j) = A(j,i)

For example, if

A =

[ a  b  c ]
[ d  e  f ]

then

A^T =

[ a  d ]
[ b  e ]
[ c  f ]

The transpose is important throughout the project because expressions such as A^T A appear in least-squares regression and covariance matrices.
Determinant of a 2 × 2 Matrix

For

A =

[ a  b ]
[ c  d ]

the determinant is

det(A) = ad - bc

The determinant measures whether a square matrix is invertible.

If

det(A) = 0

then the matrix is singular and has no ordinary inverse.

If

det(A) != 0

then the matrix is invertible.

 Determinant of a 3 × 3 Matrix

For

A =

[ a  b  c ]
[ d  e  f ]
[ g  h  i ]

the determinant can be obtained by expansion along the first row:

det(A) = a(ei - fh) - b(di - fg) + c(dh - eg)

Each term contains an entry from the first row multiplied by the determinant of the corresponding 2 × 2 minor.

The alternating signs are:



This gives the complete 3 × 3 determinant formula.

 Matrix Inverse

For an invertible square matrix A, the inverse A^-1 is defined by:

A A^-1 = I

where I is the identity matrix.

For a 2 × 2 matrix

A =

[ a  b ]
[ c  d ]

with

det(A) = ad - bc != 0

the inverse is:

A^-1 = 1/(ad - bc) [ d  -b ]
[ -c  a ]

For the 3 × 3 case, the inverse can be constructed from cofactors.

First compute the cofactor matrix.

Then transpose it to obtain the adjugate:

adj(A) = C^T

Finally:

A^-1 = adj(A) / det(A)

This requires det(A) to be non-zero.

In this project, the inverse implementation is constructed directly from these mathematical relationships rather than calling np.linalg.inv.

 Projection Onto a Column Space

Suppose A contains the columns that span a subspace and b is a vector that we want to project onto that subspace.

We want to find a vector p in the column space of A that is closest to b.

Every vector in the column space can be written as:

p = A x

for some coefficient vector x.

The residual is:

r = b - Ax

At the closest point, the residual must be orthogonal to every column of A.

Therefore:

A^T r = 0

Substituting r:

A^T(b - Ax) = 0

Expand:

A^T b - A^T A x = 0

Therefore:

A^T A x = A^T b

Assuming A^T A is invertible:

x = (A^T A)^-1 A^T b

Substituting this back into p = Ax gives the projection:

p = A(A^T A)^-1 A^T b

The matrix

P = A(A^T A)^-1 A^T

is therefore the projection matrix onto the column space of A.

The residual must satisfy:

A^T(b - p) = 0

which provides a numerical test for a correct projection implementation.

 Gram-Schmidt Orthogonalisation

Gram-Schmidt converts a set of linearly independent vectors into an orthonormal set spanning the same subspace.

Suppose the input vectors are:

a1, a2, ..., ak

The first orthogonal vector is:

u1 = a1

Normalise it:

q1 = u1 / ||u1||

For the second vector, remove the component parallel to q1:

u2 = a2 - (q1^T a2)q1

Then normalise:

q2 = u2 / ||u2||

For the third vector, remove its components along both previous orthonormal vectors:

u3 = a3 - (q1^T a3)q1 - (q2^T a3)q2

Then:

q3 = u3 / ||u3||

In general:

uk = ak - sum over j from 1 to k-1 of (qj^T ak)qj

and:

qk = uk / ||uk||

The resulting vectors satisfy:

qi^T qj = 0 when i != j

and:

qi^T qi = 1

If the vectors are stored as columns of Q, then:

Q^T Q = I

This identity is one of the numerical checks used in the project.

 QR Decomposition

After applying Gram-Schmidt to the columns of X, the resulting orthonormal vectors form Q.

The original matrix can then be written as:

X = QR

where Q has orthonormal columns and R is upper triangular.

Multiplying both sides by Q^T:

Q^T X = Q^T Q R

Since:

Q^T Q = I

we obtain:

R = Q^T X

Therefore the QR decomposition allows a least-squares problem to be solved without explicitly forming X^T X.

 Least Squares and the Normal Equations

For a linear model:

y approximately equals X beta

we want to choose beta to minimise the squared residual:

S(beta) = ||y - X beta||^2

Expanding the squared norm:

S(beta) = (y - X beta)^T(y - X beta)

Expanding:

S(beta) =
y^T y

* y^T X beta
* beta^T X^T y

- beta^T X^T X beta

Taking the gradient with respect to beta gives:

gradient S =
-2X^T y + 2X^T X beta

At the minimum, the gradient is zero:

-2X^T y + 2X^T X beta = 0

Therefore:

X^T X beta = X^T y

These are the normal equations.

If X^T X is invertible:

beta = (X^T X)^-1 X^T y

This is mathematically correct, but it can be numerically unstable when X is poorly conditioned.
 Least Squares Using QR

Starting with:

X = QR

the least-squares problem becomes:

minimise ||y - QR beta||^2

Because Q has orthonormal columns, we can project y onto the column space of Q.

Set:

R beta = Q^T y

Since R is triangular, beta can be found by back substitution.

The important numerical difference is that QR works directly with X rather than first constructing:

X^T X

Forming X^T X squares the condition number approximately:

cond(X^T X) = cond(X)^2

for the standard 2-norm when X has full column rank.

Therefore QR is generally more numerically stable than solving the normal equations.

 Power Iteration

Power iteration is an iterative method for finding the eigenvector associated with the eigenvalue of largest magnitude.

Let A be a square matrix and let v be a non-zero starting vector.

At each iteration:

w = Av

Then normalise:

v_new = w / ||w||

The process is repeated until the vector changes by less than a chosen tolerance.

If the dominant eigenvalue is unique and its magnitude is strictly larger than the magnitude of the second-largest eigenvalue, the iteration converges toward the dominant eigenvector.

The convergence rate depends on:

|lambda_2| / |lambda_1|

where lambda_1 is the dominant eigenvalue and lambda_2 is the second-largest eigenvalue in magnitude.

A smaller ratio means a larger spectral gap and generally faster convergence.

 PCA Through Covariance Eigendecomposition

Principal Component Analysis finds orthogonal directions that capture the greatest variance in the data.

First, centre every feature by subtracting its mean.

If the original data matrix is X, the centred matrix is:

X_c = X - mean(X)

The sample covariance matrix is:

C = X_c^T X_c / (n - 1)

The principal directions are the eigenvectors of C.

The eigenvalue equation is:

Cv = lambda v

Here:

v = principal direction

lambda = variance explained along that direction

The eigenvectors are sorted according to decreasing eigenvalue.

Therefore the eigenvector corresponding to the largest eigenvalue is the first principal component.
 Why PCA Eigenvalues Represent Variance

For a unit vector v, the projected data is:

X_c v

The variance of these projections is:

(1 / (n - 1)) ||X_c v||^2

This can be written as:

(1 / (n - 1))(X_c v)^T(X_c v)

= (1 / (n - 1))v^T X_c^T X_c v

Using the covariance matrix:

= v^T C v

Therefore the variance in direction v is:

v^T C v

The directions that maximise this quantity subject to:

||v|| = 1

are the eigenvectors of C.

Thus PCA chooses eigenvectors of the covariance matrix because those directions maximise projected variance.

PCA Through SVD

The centred data matrix can also be decomposed using Singular Value Decomposition:

X_c = U S V^T

The covariance matrix is:

C = X_c^T X_c / (n - 1)

Substitute the SVD:

C = (U S V^T)^T(U S V^T) / (n - 1)

Taking the transpose:

C = (V S^T U^T)(U S V^T) / (n - 1)

Because:

U^T U = I

we obtain:

C = V S^T S V^T / (n - 1)

For the usual reduced SVD, S is diagonal, so:

S^T S = S^2

Therefore:

C = V S^2 V^T / (n - 1)

This is an eigendecomposition of the covariance matrix.

Therefore:

* The columns of V are the PCA directions.
* The eigenvalues are S^2 / (n - 1).

This explains why covariance-eigendecomposition PCA and SVD-based PCA produce the same principal directions and explained variances, apart from numerical differences and possible sign changes.

 Sign Ambiguity of Eigenvectors

Eigenvectors are not unique in sign.

If:

Cv = lambda v

then:

C(-v) = -Cv = -lambda v = lambda(-v)

Therefore both v and -v are valid eigenvectors for the same eigenvalue.

This means two correct PCA implementations may return:

v

and:

-v

for the same principal component.

The directions are identical even though the numerical signs differ.

When comparing PCA implementations, the sign should therefore be aligned before directly comparing component matrices.

One possible convention is to find the element with the largest absolute value in each component and require that element to be positive.

This changes only the representation of the vector, not the principal direction.


16. Numerical Verification

The implementations in this project are validated using several mathematical identities.

For matrix multiplication:

scratch result = NumPy matrix product

For determinants:

scratch determinant approximately equals np.linalg.det

For inverses:

A A^-1 approximately equals I

For projection:

A^T(b - projection) approximately equals 0

For Gram-Schmidt:

Q^T Q approximately equals I

For PCA:

* eigenvalues are non-negative
* eigenvalues are sorted from largest to smallest
* components are orthonormal
* centred features have approximately zero mean
* scratch PCA agrees with sklearn PCA after accounting for sign ambiguity

These checks connect the implementations directly to the mathematical definitions rather than only testing whether a function runs successfully.
