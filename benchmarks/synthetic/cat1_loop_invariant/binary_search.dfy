// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: medium

method BinarySearch(a: array<int>, key: int) returns (idx: int)
  requires forall i :: 0 <= i < a.Length-1 ==> a[i] <= a[i+1]
  ensures idx >= 0 ==> (idx < a.Length && a[idx] == key)
  ensures idx < 0 ==> forall i :: 0 <= i < a.Length ==> a[i] != key
{
  var lo := 0;
  var hi := a.Length;
  idx := -1;
  while lo < hi
    // MISSING: invariant 0 <= lo <= hi <= a.Length
    // MISSING: invariant forall i :: 0 <= i < lo ==> a[i] != key
    // MISSING: invariant forall i :: hi <= i < a.Length ==> a[i] != key
    decreases hi - lo
  {
    var mid := lo + (hi - lo) / 2;
    if a[mid] == key      { idx := mid; return; }
    else if a[mid] < key  { lo := mid + 1; }
    else                  { hi := mid; }
  }
}
