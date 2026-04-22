// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: medium

method StringSearch(s: seq<char>, target: char) returns (idx: int)
  ensures idx >= 0 ==> idx < |s| && s[idx] == target
  ensures idx < 0 ==> forall i :: 0 <= i < |s| ==> s[i] != target
{
  var i := 0;
  while i < |s|
    // MISSING invariants
    decreases |s| - i
  {
    if s[i] == target { return i; }
    i := i + 1;
  }
  return -1;
}
