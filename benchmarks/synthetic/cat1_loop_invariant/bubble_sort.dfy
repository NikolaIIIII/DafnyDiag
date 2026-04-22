// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: hard

method BubbleSort(a: array<int>)
  modifies a
  ensures forall i :: 0 <= i < a.Length-1 ==> a[i] <= a[i+1]
  ensures multiset(a[..]) == multiset(old(a[..]))
{
  var n := a.Length;
  var i := 0;
  while i < n
    // MISSING outer invariants
    decreases n - i
  {
    var j := 0;
    while j < n - i - 1
      // MISSING inner invariants
      decreases n - i - 1 - j
    {
      if a[j] > a[j+1] {
        var tmp := a[j]; a[j] := a[j+1]; a[j+1] := tmp;
      }
      j := j + 1;
    }
    i := i + 1;
  }
}
