  # Stage D - Calculus and Optimisation Notes

 1. MSE Gradient

For a linear model:

y_hat = Xw

The mean squared error is:

L(w) = (1/n) Σ(y_hat_i - y_i)^2

Differentiating with respect to w gives:

∇L(w) = (2/n) X^T(Xw - y)

The analytical gradient was verified using finite differences.

Maximum gradient error:

2.62 × 10^-11

This is below the required tolerance of 1 × 10^-6.

 2. Binary Cross-Entropy Gradient

For sigmoid output:

p = 1 / (1 + e^(-Xw))

Binary cross-entropy is:

L(w) = -(1/n) Σ[y log(p) + (1-y)log(1-p)]

The gradient is:

∇L(w) = (1/n) X^T(p - y)

Finite-difference checking gave:

Maximum BCE gradient error = 6.09 × 10^-11

This is below the required tolerance of 1 × 10^-6.

 3. Gradient Descent

Gradient descent updates the weights using:

w_(t+1) = w_t - η∇L(w_t)

For the WER dataset:

λ_max(X^T X) = 8.77874672 × 10^6

The largest Hessian eigenvalue was:

λ_max(H) = 3125.22

The approximate stability limit was:

η < 0.00063995

Three learning rates were tested:

| Learning rate | Final loss | Result   |
| ------------- | ---------: | -------- |
| 0.00001       |   0.012999 | Stable   |
| 0.0003        |   0.010007 | Stable   |
| 0.001         |        NaN | Diverged |

The learning rate 0.001 is above the stability limit. The updates therefore overshoot the minimum, causing the loss to grow rapidly until numerical overflow produces NaN.

The loss curves are shown in:

`docs/gradient_descent_learning_rates.png`

 4. Two-Layer Neural Network

A two-layer network was used to predict WER from the five utterance features. The network contains an eight-neuron tanh hidden layer and one linear output.

 Forward Pass

Z1 = XW1 + b1

A1 = tanh(Z1)

Z2 = A1W2 + b2

y_hat = Z2

The output is linear because WER is a continuous regression target.

 Backward Pass

For the MSE loss:

L = (1/n) Σ(y_hat - y)^2

The output gradient is:

dZ2 = (2/n)(y_hat - y)

For the second layer:

dW2 = A1^T dZ2

db2 = ΣdZ2

The gradient passed to the hidden layer is:

dA1 = dZ2 W2^T

The derivative of tanh is:

d(tanh(z))/dz = 1 - tanh²(z)

Therefore:

dZ1 = dA1 * (1 - A1²)

For the first layer:

dW1 = X^T dZ1

db1 = ΣdZ1

The forward and backward passes are implemented from scratch using NumPy.

All four parameter gradients will be verified using finite-difference gradient checking with a tolerance of 1 × 10^-6.

5. Loss Surface

A two-parameter version of the model will be used to visualize the MSE loss surface.

The loss will be evaluated over a grid of two parameter values and displayed as a contour plot.

Gradient-descent paths for the three learning rates will be overlaid to show:

* stable convergence for the smaller learning rates;
* faster convergence for the intermediate learning rate;
* divergence for the learning rate above the stability limit.

The resulting contour plot will provide a visual explanation of how the curvature of the loss surface affects gradient descent.
