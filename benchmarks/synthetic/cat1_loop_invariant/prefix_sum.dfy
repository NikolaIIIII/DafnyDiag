// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: easy

method PrefixSum(a: array<int>, out: array<int>)
  requires a.Length == out.Length
  ensures forall i :: 0 <= i < out.Length ==>
    out[i] == Sum(a, 0, i+1)
  modifies out
{
  var i := 0;
  while i < a.Length
    // MISSING invariants
    decreases a.Length - i
  {
    if i == 0 { out[0] := a[0]; }
    else       { out[i] := out[i-1] + a[i]; }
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
