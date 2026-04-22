// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: medium

function Rev<T>(s: seq<T>): seq<T>
  decreases |s|
{
  if |s| == 0 then []
  else Rev(s[1..]) + [s[0]]
}
lemma RevInvolution<T>(s: seq<T>)
  ensures Rev(Rev(s)) == s
{
  // MISSING: inductive proof body
  // needs lemma RevAppend: Rev(s + t) == Rev(t) + Rev(s)
}
