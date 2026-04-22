// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: medium

method ArrayReverse(a: array<int>)
  modifies a
  ensures forall i :: 0 <= i < a.Length ==> a[i] == old(a[a.Length-1-i])
{
  var lo := 0;
  var hi := a.Length - 1;
  while lo < hi
    // MISSING: invariant 0 <= lo <= hi + 1 <= a.Length
    // MISSING: invariant forall k :: 0 <= k < lo ==> a[k] == old(a[a.Length-1-k])
    // MISSING: invariant forall k :: hi < k < a.Length ==> a[k] == old(a[a.Length-1-k])
    // MISSING: invariant multiset(a[..]) == multiset(old(a[..]))
    decreases hi - lo
  {
    var tmp := a[lo];
    a[lo] := a[hi];
    a[hi] := tmp;
    lo := lo + 1;
    hi := hi - 1;
  }
}
