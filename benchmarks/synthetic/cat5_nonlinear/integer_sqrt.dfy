// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: medium

method IntSqrt(n: nat) returns (s: nat)
  ensures s * s <= n < (s+1) * (s+1)
{
  s := 0;
  while (s+1) * (s+1) <= n
    invariant s * s <= n
    // Loop condition and invariant involve nonlinear: s*s and (s+1)*(s+1)
    decreases n - s * s
  {
    s := s + 1;
  }
}
