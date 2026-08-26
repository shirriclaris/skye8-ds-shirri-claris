# Skye8 Data Science Project

This repository contains my implementation of the Skye8 Data Science project. The project builds linear algebra, decomposition, calculus, and optimisation tools from the underlying mathematics and validates the implementations numerically.

 Project Overview

The project investigates why language-model evaluation scores can behave poorly when the underlying feature matrix is badly conditioned.

The main finding is that `corpus_hours` and `corpus_minutes` encode the same quantity in different units. This creates a condition number of approximately:

`2.12 × 10^7`

The project demonstrates the consequences of this poor conditioning by comparing least-squares solutions obtained using normal equations, QR, and NumPy's least-squares solver.

 Stages Completed

Stage A — Engineering Environment

 Repository structure created.
 Python virtual environment configured.
 Git feature branches used for each stage.
 Pull requests used to merge stages into `main`.
 A deliberate merge conflict was created and resolved.
 Conflict resolution documented in `docs/conflict-note.md`.
 Data files are excluded from Git.

Stage B — Linear Algebra

Implemented from scratch in `src/linalg_scratch.py`:

 Matrix multiplication
 Matrix transpose
 Determinant
 Matrix inverse
 Projection onto a column space
 Gram-Schmidt orthogonalisation
 Gaussian elimination
 Power iteration
 Jacobi eigendecomposition
 Least-squares solving

The implementations avoid `np.linalg` in the implementation code. NumPy linear algebra routines are used only for validation tests.

 Stage C — Decompositions

Implemented and investigated:

 Power iteration
 PCA through covariance-matrix eigendecomposition
 PCA through SVD
 PCA sign handling
 Scree analysis
 Truncated SVD image compression
 Reconstruction error
 Storage-cost analysis

SVD compression results are stored in:

 `docs/svd_reconstruction_error.png`
 `docs/svd_storage_cost.png`
 Stage D — Calculus and Optimisation

Implemented:

 Mean squared error
 MSE gradient
 Binary cross-entropy
 BCE gradient 
 Finite-difference gradient checking
 Gradient descent
 Two-layer neural-network forward pass
 Two-layer neural-network backward pass
 Numerical gradient checking
 Loss-surface visualisation

Stage E — Mathematical Documentation and Validation

The mathematical derivations and numerical validation are documented in:

 `docs/linalg_notes.md`
 `docs/calculus_derivations.md`
 `docs/conditioning.md`

The test suite validates the implementations against numerical references and finite differences.

Least-Squares Comparison

The language-feature regression was solved three ways.

Least-Squares Comparison

The language-feature regression was solved three ways.

Normal equations produced an SSE of 846.7357018382764.

My own QR implementation produced an SSE of 846.7357018382753.

np.linalg.lstsq produced an SSE of 846.7357018382803.

The three SSE values are extremely close in this run. The important issue is not the SSE difference but the poor conditioning of the design matrix, with a condition number of approximately 2.12 × 10^7.
The solutions are numerically very close in this run, but the design matrix is poorly conditioned, with:

`cond(X) ≈ 2.12 × 10^7`

The problematic columns are:

 `corpus_hours`
 `corpus_minutes`

These columns represent the same underlying quantity using different units.

The important numerical lesson is that forming `XᵀX` in the normal equations squares the condition number approximately, making the computation more sensitive to floating-point error. QR avoids explicitly forming `XᵀX` and is therefore the safer approach for this problem.

Tests

Run the complete test suite with:

```powershell
python -m pytest -q