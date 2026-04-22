// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: medium

// Verify sum of pairs property (involves n^2)
method SumPairs(n: nat) returns (s: nat)
  ensures s == n * n
{
  s := 0;
  var i := 0;
  while i < n
    invariant 0 <= i <= n
    invariant s == i * i  // nonlinear: i*i updated each iteration
    decreases n - i
  {
    s := s + 2 * i + 1;  // (i+1)^2 = i^2 + 2i + 1
    i := i + 1;
  }
}
