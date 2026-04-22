// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: easy

method CountOccurrences(a: array<int>, key: int) returns (count: int)
  ensures count == |set i | 0 <= i < a.Length && a[i] == key|
{
  count := 0;
  var i := 0;
  while i < a.Length
    // MISSING: invariant 0 <= i <= a.Length
    // MISSING: invariant count == |set j | 0 <= j < i && a[j] == key|
    decreases a.Length - i
  {
    if a[i] == key { count := count + 1; }
    i := i + 1;
  }
}
