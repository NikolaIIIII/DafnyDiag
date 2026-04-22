// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: medium

lemma MultisetUnion<T>(s: seq<T>, t: seq<T>)
  ensures multiset(s + t) == multiset(s) + multiset(t)
{
}
lemma MultisetPermutation<T>(s: seq<T>, t: seq<T>)
  requires multiset(s) == multiset(t)
  ensures |s| == |t|
  ensures forall x :: x in s ==> x in t
  // quantifier over seq membership — trigger may be missing
{
}
