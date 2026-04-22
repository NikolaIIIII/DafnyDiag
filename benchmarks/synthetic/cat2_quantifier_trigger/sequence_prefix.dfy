// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: easy

// Sequence quantifier — trigger missing
predicate IsPrefix<T>(p: seq<T>, s: seq<T>) {
  |p| <= |s| && forall i :: 0 <= i < |p| ==> p[i] == s[i]
  // MISSING: {:trigger p[i], s[i]}
}
lemma PrefixTransitive<T>(a: seq<T>, b: seq<T>, c: seq<T>)
  requires IsPrefix(a, b)
  requires IsPrefix(b, c)
  ensures  IsPrefix(a, c)
{
}
