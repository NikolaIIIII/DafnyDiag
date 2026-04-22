// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: easy

method ArraySum(a: array<int>) returns (s: int)
  requires a.Length >= 0
  ensures s == Sum(a, 0, a.Length)
{
  s := 0;
  var i := 0;
  while i < a.Length
    // MISSING: invariant 0 <= i <= a.Length
    // MISSING: invariant s == Sum(a, 0, i)
    decreases a.Length - i
  {
    s := s + a[i];
    i := i + 1;
  }
}
function Sum(a: array<int>, lo: int, hi: int): int
  requires 0 <= lo <= hi <= a.Length
  reads a
  decreases hi - lo
{
  if lo == hi then 0 else a[lo] + Sum(a, lo+1, hi)
}
