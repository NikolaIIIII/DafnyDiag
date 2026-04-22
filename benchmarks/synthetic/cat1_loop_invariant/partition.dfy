// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: medium

method Partition(a: array<int>, pivot: int) returns (k: int)
  modifies a
  requires a.Length > 0
  ensures 0 <= k <= a.Length
  ensures forall i :: 0 <= i < k ==> a[i] <= pivot
  ensures forall i :: k <= i < a.Length ==> a[i] > pivot
  ensures multiset(a[..]) == multiset(old(a[..]))
{
  var lo := 0; var hi := a.Length;
  while lo < hi
    // MISSING: 3-way partition invariants
    decreases hi - lo
  {
    if a[lo] <= pivot { lo := lo + 1; }
    else { hi := hi - 1; var t := a[lo]; a[lo] := a[hi]; a[hi] := t; }
  }
  k := lo;
}
