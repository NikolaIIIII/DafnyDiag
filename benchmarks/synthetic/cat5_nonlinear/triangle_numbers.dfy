// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: medium

// T(n) = n*(n+1)/2 — verification requires NIA
function Triangle(n: nat): nat {
  if n == 0 then 0 else n + Triangle(n-1)
}
lemma TriangleFormula(n: nat)
  ensures 2 * Triangle(n) == n * (n + 1)
{
  // Nonlinear: 2 * T(n) = n*(n+1) requires induction + NIA
}
