// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: hard

predicate Sorted(s: seq<int>) {
  forall i, j :: 0 <= i < j < |s| ==> s[i] <= s[j]
}
function Merge(a: seq<int>, b: seq<int>): seq<int>
  requires Sorted(a) && Sorted(b)
  decreases |a| + |b|
{
  if |a| == 0 then b
  else if |b| == 0 then a
  else if a[0] <= b[0] then [a[0]] + Merge(a[1..], b)
  else [b[0]] + Merge(a, b[1..])
}
lemma MergeIsSorted(a: seq<int>, b: seq<int>)
  requires Sorted(a) && Sorted(b)
  ensures Sorted(Merge(a, b))
{
  // MISSING: inductive proof
}
