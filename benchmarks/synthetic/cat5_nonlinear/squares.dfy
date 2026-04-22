// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: medium

function Sq(n: int): int { n * n }
lemma SqNonNeg(n: int)
  ensures Sq(n) >= 0
{
  // Nonlinear: n * n >= 0 for all int n
}
lemma SqAdd(a: int, b: int)
  ensures Sq(a + b) == Sq(a) + 2 * a * b + Sq(b)
{
  // Expanding: (a+b)^2 = a^2 + 2ab + b^2 — nonlinear NIA
}
