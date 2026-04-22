// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: easy

method Multiply(a: nat, b: nat) returns (r: nat)
  ensures r == a * b
{
  r := 0;
  var i := 0;
  while i < b
    invariant 0 <= i <= b
    invariant r == a * i
    decreases b - i
  {
    r := r + a;
    i := i + 1;
  }
  // postcondition: r == a * b involves NIA
}
