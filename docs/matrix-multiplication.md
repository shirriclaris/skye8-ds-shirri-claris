Matrix Multiplication Derivation
Let A have shape m × n.

Let B have shape n × p.

For AB to be defined, the number of columns of A must equal
the number of rows of B.

Therefore:

A (m × n) × B (n × p) = C (m × p)

The resulting matrix C therefore has m rows and p columns.

FOR EXAMPLE
Suppose A has shape m × n and B has shape n × p.
For AB to be defined, the number of columns of A must be equal
to the number of rows of B.
The resulting matrix C = AB has shape m × p.

suppose 
A = [a11  a12]
    [a21  a22]
and 
B = [b11  b12]
    [b21  b22]  
then 
AB = [a11b11 + a12b21    a11b12 + a12b22]
     [a21b11 + a22b21     a21b12 + a22b22]
     so 
     C_ij = ∑( k=1 to n)A_ik B_kj      