// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: medium

// Sum of squares: 1^2 + 2^2 + ... + n^2 = n*(n+1)*(2n+1)/6
function SumSquares(n: nat): nat {
  if n == 0 then 0 else n*n + SumSquares(n-1)
}
lemma SumSquaresFormula(n: nat)
  ensures 6 * SumSquares(n) == n * (n+1) * (2*n+1)
{
  // Triple product nonlinear — hard for Z3
}
