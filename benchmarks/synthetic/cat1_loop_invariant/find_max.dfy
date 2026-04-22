// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: easy

method FindMax(a: array<int>) returns (m: int)
  requires a.Length > 0
  ensures forall i :: 0 <= i < a.Length ==> a[i] <= m
  ensures exists i :: 0 <= i < a.Length && a[i] == m
{
  m := a[0];
  var i := 1;
  while i < a.Length
    // MISSING: invariant 1 <= i <= a.Length
    // MISSING: invariant forall j :: 0 <= j < i ==> a[j] <= m
    // MISSING: invariant exists j :: 0 <= j < i && a[j] == m
    decreases a.Length - i
  {
    if a[i] > m { m := a[i]; }
    i := i + 1;
  }
}
