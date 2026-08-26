# Conditioning and the Normal Equations

 What Conditioning Means

The condition number measures how sensitive the solution of a numerical problem is to small changes in the input.

For a matrix X, a large condition number means that small numerical errors in X can produce much larger changes in quantities calculated from X.

In this project, the condition number of the feature matrix was:

cond(X) = 2.1168524 × 10^7

This is approximately:

21 million

This indicates that the design matrix is poorly conditioned.

A poorly conditioned matrix does not necessarily mean that the regression problem has no solution. Instead, it means that numerical calculations involving the matrix can be sensitive to small errors.

 The Problem With the Data

The main source of the poor conditioning was the presence of two columns representing essentially the same quantity in different units:

* corpus_hours
* corpus_minutes

The relationship between the two columns was approximately:

corpus_minutes = 60 × corpus_hours

The measured correlation between the columns was:

0.9999987610052539

The maximum deviation from an exact 60-to-1 conversion was:

8.61

Therefore, these two features contain almost the same information.

Including both columns in the design matrix creates near-linear dependence between columns.

This makes the columns of X nearly dependent and causes the condition number to become very large.

 Normal Equations

The least-squares problem seeks a parameter vector beta that minimises:

||X beta - y||^2

The normal equations are obtained by setting the gradient of the squared error to zero:

X^T X beta = X^T y

Therefore, the solution is obtained by solving:

beta = (X^T X)^(-1) X^T y

when X^T X is invertible.

The problem is that forming X^T X makes conditioning worse.

The condition number approximately satisfies:

cond(X^T X) = cond(X)^2

Therefore, if:

cond(X) ≈ 2.12 × 10^7

then:

cond(X^T X) ≈ (2.12 × 10^7)^2

which is approximately:

4.48 × 10^14

This is a very large condition number.

The nearly duplicated corpus_hours and corpus_minutes columns therefore become even more problematic after forming X^T X.

 What This Means Numerically

The normal equations require multiplying the feature matrix by its transpose:

X^T X

This operation combines the nearly dependent columns and squares the condition number.

As a result, floating-point rounding errors can become significant.

The mathematical least-squares problem may still be well-defined, but the numerical representation of the problem becomes much more sensitive.

This is why normal equations are generally less numerically stable than QR-based methods for poorly conditioned problems.

 What QR Does Differently

QR decomposition factors the design matrix as:

X = QR

where:

* Q has orthonormal columns
* R is upper triangular

The columns of Q satisfy:

Q^T Q = I

Instead of forming X^T X, the least-squares problem can be transformed into:

QR beta ≈ y

Multiplying by Q^T gives:

R beta = Q^T y

Because R is triangular, the system can be solved using back substitution.

The important difference is that QR does not explicitly form X^T X.

Therefore, it avoids the direct squaring of the condition number.

This makes QR numerically more stable than the normal equations, especially when the feature matrix is poorly conditioned.

 Results From This Project

Three least-squares approaches were compared:

1. Normal equations
2. QR decomposition
3. NumPy's least-squares solver

The resulting sum of squared errors was approximately:

Normal equations:

SSE = 846.7357018382764

QR:

SSE = 846.7357018382753

NumPy least squares:

SSE = 846.7357018382803

The three SSE values are extremely close.

The fitted coefficients were also numerically very similar in this particular experiment.

This does not mean that the normal equations are equally stable.

It means that, for this dataset and this particular calculation, the numerical differences were small enough that they did not substantially change the final SSE.

The condition number still shows that the problem is poorly conditioned.

 Why the Normal Equations Can Appear to Work

A poorly conditioned problem does not necessarily produce an obvious failure.

The normal-equation solution can still produce reasonable-looking predictions and an apparently correct loss.

This can make the method appear safe.

However, the large condition number means that the coefficients are sensitive to small numerical perturbations.

Two models can therefore produce similar predictions while having noticeably different individual coefficients.

This is especially important when the coefficients themselves are being interpreted.

In this project, the duplicated unit columns make the individual effects of corpus_hours and corpus_minutes difficult to interpret independently because they represent nearly the same underlying quantity.

 What I Would Tell an Engineer

I would not recommend fitting this model using the normal equations in their current form.

First, I would remove the redundant feature.

There is no useful reason to include both corpus_hours and corpus_minutes because they encode essentially the same information.

One representation should be selected, preferably the unit that is most natural for the problem.

Second, if the feature matrix remains poorly conditioned, I would use a numerically stable least-squares method such as QR decomposition rather than explicitly forming:

X^T X

Third, I would inspect the condition number before trusting coefficient-level interpretations.

A model can have a reasonable prediction error while its individual coefficients remain numerically unstable.

 Engineering Recommendation

For this dataset, my recommended workflow would be:

1. Inspect the feature matrix.
2. Check for duplicated or nearly duplicated features.
3. Remove redundant representations such as corpus_hours and corpus_minutes.
4. Check the condition number again.
5. Use QR decomposition or another numerically stable least-squares method.
6. Compare the resulting predictions and residual errors.
7. Only interpret individual coefficients after checking numerical stability.

The key lesson is that a model can produce a good-looking result while still being poorly conditioned.

The condition number should therefore be treated as an important diagnostic rather than relying only on the final prediction error.


10. Conclusion

The main numerical problem in this project was not that least squares itself was invalid.

The problem was that the design matrix contained two almost redundant features:

corpus_hours and corpus_minutes.

This produced a condition number of approximately:

2.12 × 10^7

The normal equations then effectively squared this conditioning problem because they operate on X^T X.

QR decomposition avoids explicitly forming X^T X and therefore provides a more numerically stable route to the least-squares solution.

The practical lesson is simple:

**Do not blindly use the normal equations when the design matrix is poorly conditioned.**

Check the data for redundant features, inspect the condition number, and prefer a numerically stable method such as QR when conditioning is a concern.
