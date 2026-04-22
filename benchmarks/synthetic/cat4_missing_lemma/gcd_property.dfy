// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: hard

function GCD(a: nat, b: nat): nat
  requires a > 0 || b > 0
  decreases a + b
{
  if b == 0 then a
  else GCD(b, a % b)
}
lemma GCDDivides(a: nat, b: nat)
  requires a > 0 || b > 0
  ensures GCD(a, b) > 0
  ensures a % GCD(a, b) == 0
  ensures b % GCD(a, b) == 0
{
  // MISSING: nontrivial proof
}
