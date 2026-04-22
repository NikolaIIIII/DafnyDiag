// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: medium

function Power(b: nat, e: nat): nat {
  if e == 0 then 1 else b * Power(b, e-1)
}
lemma PowerAdd(b: nat, m: nat, n: nat)
  ensures Power(b, m + n) == Power(b, m) * Power(b, n)
{
  // MISSING: induction on n
}
lemma PowerMono(b: nat, m: nat, n: nat)
  requires b >= 1 && m <= n
  ensures Power(b, m) <= Power(b, n)
{
  // MISSING: uses PowerAdd
}
