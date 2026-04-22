// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: easy

function MyLen<T>(s: seq<T>): nat { |s| }
lemma AppendLength<T>(s: seq<T>, t: seq<T>)
  ensures MyLen(s + t) == MyLen(s) + MyLen(t)
{
  // trivially |s+t| == |s| + |t|, but using MyLen() requires unfolding
}
