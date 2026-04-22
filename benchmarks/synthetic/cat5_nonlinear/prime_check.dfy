// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: hard

predicate IsPrime(n: nat) {
  n >= 2 && forall d :: 2 <= d < n ==> n % d != 0
}
method CheckPrime(n: nat) returns (r: bool)
  ensures r <==> IsPrime(n)
{
  if n < 2 { r := false; return; }
  r := true;
  var d := 2;
  while d * d <= n  // nonlinear loop condition
    invariant 2 <= d
    invariant r <==> forall k :: 2 <= k < d ==> n % k != 0
    decreases n - d * d + 1
  {
    if n % d == 0 { r := false; return; }
    d := d + 1;
  }
}
