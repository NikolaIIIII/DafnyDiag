// DafnyDiag Synthetic Benchmark [FIXED]
// category: missing_trigger
predicate IsPrefix<T>(p: seq<T>, s: seq<T>) {
  |p| <= |s| && forall i {:trigger p[i], s[i]} :: 0 <= i < |p| ==> p[i] == s[i]
}
lemma PrefixTransitive<T>(a: seq<T>, b: seq<T>, c: seq<T>)
  requires IsPrefix(a, b) && IsPrefix(b, c)
  ensures  IsPrefix(a, c)
{ }
