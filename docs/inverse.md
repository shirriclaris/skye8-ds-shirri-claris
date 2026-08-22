 Matrix Inverse Derivation

1. Definition of a Matrix Inverse

Let A be a square matrix with shape n × n.

The inverse of A is written as A⁻¹.

A matrix has an inverse if there exists a matrix A⁻¹ such that:

A A⁻¹ = A⁻¹ A = I

where I is the n × n identity matrix.

Therefore, the inverse satisfies:

A A⁻¹ = I


 2. Condition for an Inverse to Exist

A square matrix A is invertible only when its determinant is non-zero.

Therefore:

det(A) ≠ 0  →  A is invertible

det(A) = 0  →  A is singular and has no inverse.


 3. Formula for the Inverse

For an n × n matrix A, the inverse can be calculated using:

A⁻¹ = 1/det(A) × adj(A)

where adj(A) is the adjugate of A.

The adjugate is the transpose of the cofactor matrix:

adj(A) = Cᵀ

Therefore:

A⁻¹ = 1/det(A) × Cᵀ


4. Cofactor Matrix

For every element Aᵢⱼ of A, its cofactor is:

Cᵢⱼ = (-1)ⁱ⁺ʲ Mᵢⱼ

where Mᵢⱼ is the minor of Aᵢⱼ.

The minor Mᵢⱼ is the determinant of the matrix obtained by
removing row i and column j from A.

The cofactor matrix is therefore:

C = [C₁₁  C₁₂  ...  C₁ₙ]
    [C₂₁  C₂₂  ...  C₂ₙ]
    [ ...   ...   ...  ]
    [Cₙ₁  Cₙ₂  ...  Cₙₙ]


5. Adjugate Matrix

The adjugate matrix is the transpose of the cofactor matrix:

adj(A) = Cᵀ

Therefore:

adj(A) = [C₁₁  C₂₁  ...  Cₙ₁]
         [C₁₂  C₂₂  ...  Cₙ₂]
         [ ...   ...   ...  ]
         [C₁ₙ  C₂ₙ  ...  Cₙₙ]


