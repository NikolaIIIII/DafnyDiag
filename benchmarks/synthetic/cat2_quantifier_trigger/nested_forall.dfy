// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: hard

// Nested quantifiers without triggers — Z3 blows up
lemma MatrixSymm(m: seq<seq<int>>, n: int)
  requires |m| == n
  requires forall i :: 0 <= i < n ==> |m[i]| == n
  requires forall i, j :: 0 <= i < n && 0 <= j < n ==> m[i][j] == m[j][i]
  // MISSING: {:trigger m[i][j], m[j][i]}
  ensures forall i, j :: 0 <= i < n && 0 <= j < n ==> m[i][j] == m[j][i]
{
}
