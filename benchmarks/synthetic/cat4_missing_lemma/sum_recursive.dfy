// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: medium

function Sum(n: nat): nat {
  if n == 0 then 0 else n + Sum(n-1)
}
method ComputeSum(n: nat) returns (s: nat)
  ensures s == n * (n + 1) / 2
{
  s := 0;
  var i := 0;
  while i <= n
    invariant 0 <= i <= n + 1
    invariant s == Sum(i-1)  // wrong: off by one
    decreases n + 1 - i
  {
    s := s + i;
    i := i + 1;
  }
  // MISSING: lemma SumFormula(n: nat) ensures Sum(n) == n*(n+1)/2
}
