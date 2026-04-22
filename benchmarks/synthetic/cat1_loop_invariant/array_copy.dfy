// DafnyDiag Synthetic Benchmark
// category: missing_loop_invariant
// difficulty: easy
// fix: add `invariant 0 <= k <= src.Length` + frame invariant
method ArrayCopy(src: array<int>, dst: array<int>)
  requires src.Length == dst.Length
  ensures forall i :: 0 <= i < dst.Length ==> dst[i] == src[i]
  modifies dst
{
  var k := 0;
  while k < src.Length
    // MISSING: invariant 0 <= k <= src.Length
    // MISSING: invariant forall j :: 0 <= j < k ==> dst[j] == src[j]
    decreases src.Length - k
  {
    dst[k] := src[k];
    k := k + 1;
  }
}
