// DafnyDiag Synthetic Benchmark
// category: nonlinear_arithmetic
// difficulty: hard

function ModExp(b: nat, e: nat, m: nat): nat
  requires m > 0
  decreases e
{
  if e == 0 then 1 % m
  else if e % 2 == 0 then
    var h := ModExp(b, e/2, m);
    (h * h) % m
  else
    (b * ModExp(b, e-1, m)) % m
}
lemma ModExpCorrect(b: nat, e: nat, m: nat)
  requires m > 0
  ensures ModExp(b, e, m) < m
{
  // Requires nonlinear reasoning about mod and multiplication
}
