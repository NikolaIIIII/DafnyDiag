// DafnyDiag Synthetic Benchmark [FIXED]  
// category: missing_loop_invariant
method CountOccurrences(a: array<int>, key: int) returns (count: nat)
  ensures count == |multiset(a[..])[key]|
{
  count := 0;
  var i := 0;
  while i < a.Length
    invariant 0 <= i <= a.Length
    invariant count == multiset(a[..i])[key]
    decreases a.Length - i
  {
    if a[i] == key { count := count + 1; }
    i := i + 1;
  }
}
