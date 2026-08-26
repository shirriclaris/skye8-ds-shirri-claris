# Calculus and Optimisation Derivations

 Mean Squared Error

For a regression model, let:

* X be the feature matrix
* w be the parameter vector
* y be the target vector

The model prediction is:

y_hat = Xw

The residual for each observation is:

r = y - Xw

The Mean Squared Error loss is:

MSE = (1/n) sum of (y_i - y_hat_i)^2

Using vector notation:

MSE = (1/n)(y - Xw)^T(y - Xw)

The purpose of the loss is to measure how far the model predictions are from the true target values.

A smaller MSE means that the predictions are, on average, closer to the targets.

 Derivation of the MSE Gradient

Start with:

L(w) = (1/n)(y - Xw)^T(y - Xw)

Let:

r = y - Xw

Then:

L(w) = (1/n)r^T r

Expanding the expression:

L(w) = (1/n)(y - Xw)^T(y - Xw)

= (1/n)(y^T y - y^T Xw - w^T X^T y + w^T X^T Xw)

Because y^T Xw and w^T X^T y are scalars and therefore equal:

L(w) = (1/n)(y^T y - 2w^T X^T y + w^T X^T Xw)

Differentiate with respect to w.

The first term does not contain w, so its derivative is zero.

The derivative of:

-2w^T X^T y

is:

-2X^T y

The derivative of:

w^T X^T Xw

is:

2X^T Xw

Therefore:

gradient L(w) = (2/n)(X^T Xw - X^T y)

Factor X^T:

gradient L(w) = (2/n)X^T(Xw - y)

Since:

y_hat = Xw

the gradient can also be written as:

gradient L(w) = (2/n)X^T(y_hat - y)

This is the expression implemented by the MSE gradient function.

 Why the MSE Gradient Points Toward Improvement

The gradient points in the direction in which the loss increases most rapidly.

Therefore, to decrease the loss, we move in the opposite direction of the gradient.

If:

g = gradient L(w)

then a small movement in the direction:

-g

should reduce the loss.

This gives the basic idea behind gradient descent.

 Gradient Descent

Suppose the current parameter vector is w.

Calculate the gradient:

g = gradient L(w)

Choose a learning rate alpha.

Update the parameters using:

w_new = w - alpha g

The learning rate controls the size of the update.

If alpha is too small, convergence can be very slow.

If alpha is too large, the algorithm can overshoot the minimum and may fail to converge.

The gradient descent process is therefore:

1. Calculate predictions.
2. Calculate the loss.
3. Calculate the gradient.
4. Update the parameters.
5. Repeat until convergence or until a maximum number of iterations is reached.

 Finite-Difference Gradient

An analytical gradient can be checked numerically using finite differences.

Suppose the loss is:

L(w)

For parameter w_j, the central finite-difference approximation is:

dL/dw_j approximately equals:

[L(w_j + h) - L(w_j - h)] / (2h)

where h is a small positive number.

The reason this works comes from the Taylor expansions around w_j.

Forward expansion:

L(w_j + h) = L(w_j) + hL'(w_j) + O(h^2)

Backward expansion:

L(w_j - h) = L(w_j) - hL'(w_j) + O(h^2)

Subtracting:

L(w_j + h) - L(w_j - h)

= 2hL'(w_j) + O(h^3)

Divide by 2h:

[L(w_j + h) - L(w_j - h)] / (2h)

= L'(w_j) + O(h^2)

Therefore the central finite difference has second-order accuracy.

In the project, this numerical derivative is used to verify the analytical gradient.

 Comparing Analytical and Numerical Gradients

For every parameter, we can calculate two values:

1. The analytical gradient derived mathematically.
2. The finite-difference approximation.

They should be approximately equal.

The comparison can be expressed using an absolute difference:

error = |gradient_analytical - gradient_numerical|

A small error indicates that the analytical derivative is likely implemented correctly.

This provides an independent validation method because the finite-difference calculation does not use the analytical gradient formula.

Binary Cross-Entropy Loss

For binary classification, let:

y_i be the true label and p_i be the predicted probability.

The binary cross-entropy loss for one observation is:

L_i = -[y_i log(p_i) + (1 - y_i)log(1 - p_i)]

For n observations:

L = -(1/n) sum of:

[y_i log(p_i) + (1 - y_i)log(1 - p_i)]

If y_i = 1, the loss becomes:

-log(p_i)

so confident predictions close to 1 have small loss.

If y_i = 0, the loss becomes:

-log(1 - p_i)

so confident predictions close to 0 have small loss.

Incorrect confident predictions receive a large penalty.

Logistic Sigmoid Function

Binary classification commonly converts a linear score into a probability using the sigmoid function:

p = sigmoid(z)

where:

sigmoid(z) = 1 / (1 + exp(-z))

The derivative of the sigmoid is:

sigmoid'(z) = sigmoid(z)(1 - sigmoid(z))

Therefore, if:

p = sigmoid(z)

then:

dp/dz = p(1 - p)

This derivative is important when deriving the BCE gradient.

 Derivation of the BCE Gradient

Consider one observation.

The BCE loss is:

L = -[y log(p) + (1-y)log(1-p)]

Differentiate with respect to p:

dL/dp = -y/p + (1-y)/(1-p)

Now simplify:

dL/dp =
[-y(1-p) + p(1-y)] / [p(1-p)]

Expand the numerator:

-y + yp + p - py

The middle terms cancel:

dL/dp = (p-y) / [p(1-p)]

Because:

dp/dz = p(1-p)

the chain rule gives:

dL/dz = dL/dp × dp/dz

Therefore:

dL/dz =
[(p-y)/(p(1-p))] × p(1-p)

The terms cancel:

dL/dz = p-y

Therefore, for logistic regression with BCE:

gradient with respect to z = p-y

Since:

z = Xw

the gradient with respect to w is:

gradient L(w) = (1/n)X^T(p-y)

where:

p = sigmoid(Xw)

This is the gradient implemented for binary cross-entropy.

 Numerical Stability in BCE

The logarithm requires probabilities strictly between zero and one.

If p becomes exactly zero or one, log(p) or log(1-p) can become undefined.

Therefore implementations commonly protect the probability using a small epsilon:

p_clipped = minimum(maximum(p, epsilon), 1-epsilon)

This prevents taking the logarithm of zero.

The clipping is a numerical safeguard and does not change the basic mathematical definition of BCE.

 Two-Layer Neural Network Forward Pass

For a two-layer network, let:

* X be the input
* W1 and b1 be the first-layer weights and bias
* W2 and b2 be the second-layer weights and bias

The first layer computes:

Z1 = XW1 + b1

An activation function is then applied:

A1 = activation(Z1)

The second layer computes:

Z2 = A1W2 + b2

For binary classification, the final prediction can be:

A2 = sigmoid(Z2)

The forward pass therefore transforms the input through a sequence of linear transformations and nonlinear activations.

Backpropagation

Backpropagation calculates how the loss changes with respect to each parameter by applying the chain rule from the output layer back toward the input.

For binary classification with sigmoid output and BCE loss:

dL/dZ2 = A2 - y

The gradient with respect to the second-layer weights is:

dL/dW2 = A1^T(dL/dZ2)

The gradient with respect to the second-layer bias is:

dL/db2 = sum of dL/dZ2 across observations

To propagate the error back through the first layer:

dL/dA1 = (dL/dZ2)W2^T

If the first layer uses an activation function f, then:

dL/dZ1 = dL/dA1 multiplied elementwise by f'(Z1)

The first-layer weight gradient is:

dL/dW1 = X^T(dL/dZ1)

The first-layer bias gradient is:

dL/db1 = sum of dL/dZ1 across observations

These equations allow every trainable parameter to receive a gradient.

 Gradient Checking for the Neural Network

The analytical gradients for the neural network can be checked using finite differences.

For any individual parameter theta:

numerical_gradient(theta) approximately equals:

[L(theta + h) - L(theta - h)] / (2h)

The result can then be compared with the corresponding analytical gradient from backpropagation.

Agreement between the two provides evidence that the chain-rule derivation and implementation are correct.

The test does not require the numerical gradient to be exactly equal to the analytical gradient because finite differences contain approximation and floating-point errors.

Instead, the two values should agree within a small numerical tolerance.

 Overall Optimisation Process

The optimisation process used throughout the project follows the same mathematical structure:

1. Start with an initial parameter vector.
2. Calculate model predictions.
3. Calculate the loss.
4. Calculate the analytical gradient.
5. Verify gradients numerically when required.
6. Update parameters in the negative gradient direction.
7. Repeat.

The fundamental update is:

parameter_new = parameter_old - learning_rate × gradient

The objective is to find parameters that minimise the chosen loss function.

The mathematics of the gradient determines the direction of improvement, while the learning rate controls the size of each step.

---

 Connection Between Calculus and Implementation

The purpose of deriving these equations before coding is to ensure that every implementation has a mathematical basis.

The implementation can then be tested independently by comparing:

* analytical gradients with finite differences,
* loss values with expected mathematical behaviour,
* and optimisation behaviour across different learning rates.

This provides stronger evidence of correctness than simply checking whether the Python code executes without errors.
