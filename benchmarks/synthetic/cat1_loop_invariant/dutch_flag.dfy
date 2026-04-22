// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: hard

method DutchFlag(a: array<int>, pivot: int)
  modifies a
  ensures forall i, j :: 0 <= i < j < a.Length && a[i] > pivot ==> a[j] >= a[i]
  ensures multiset(a[..]) == multiset(old(a[..]))
{
  var lo := 0; var mid := 0; var hi := a.Length;
  while mid < hi
    // MISSING: complex 3-partition invariants
    decreases hi - mid
  {
    if      a[mid] < pivot { var t := a[lo]; a[lo] := a[mid]; a[mid] := t; lo := lo+1; mid := mid+1; }
    else if a[mid] == pivot { mid := mid+1; }
    else                   { hi := hi-1; var t := a[hi]; a[hi] := a[mid]; a[mid] := t; }
  }
}
