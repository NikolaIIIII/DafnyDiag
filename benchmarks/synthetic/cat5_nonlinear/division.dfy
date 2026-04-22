// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: medium

method EuclideanDiv(n: nat, d: nat) returns (q: nat, r: nat)
  requires d > 0
  ensures q * d + r == n
  ensures r < d
{
  q := 0; r := n;
  while r >= d
    invariant q * d + r == n
    invariant r >= 0
    decreases r
  {
    r := r - d;
    q := q + 1;
  }
  // postcondition q * d + r == n involves nonlinear multiplication
}
