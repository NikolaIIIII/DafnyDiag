// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: hard

method InsertionSort(a: array<int>)
  modifies a
  ensures forall i :: 0 <= i < a.Length-1 ==> a[i] <= a[i+1]
  ensures multiset(a[..]) == multiset(old(a[..]))
{
  var i := 1;
  while i < a.Length
    // MISSING: invariant 1 <= i <= a.Length
    // MISSING: invariant forall p,q :: 0 <= p < q < i ==> a[p] <= a[q]
    // MISSING: invariant multiset(a[..]) == multiset(old(a[..]))
    decreases a.Length - i
  {
    var key := a[i];
    var j := i - 1;
    while j >= 0 && a[j] > key
      // MISSING inner invariants
      decreases j + 1
    {
      a[j+1] := a[j];
      j := j - 1;
    }
    a[j+1] := key;
    i := i + 1;
  }
}
