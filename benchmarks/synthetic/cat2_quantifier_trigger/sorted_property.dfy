// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: easy

predicate Sorted(a: array<int>)
  reads a
{
  forall i, j :: 0 <= i < j < a.Length ==> a[i] <= a[j]
  // MISSING: {:trigger a[i], a[j]}
}
lemma SortedSlice(a: array<int>, lo: int, hi: int)
  requires Sorted(a)
  requires 0 <= lo <= hi <= a.Length
  ensures forall i, j :: lo <= i < j < hi ==> a[i] <= a[j]
{
}
