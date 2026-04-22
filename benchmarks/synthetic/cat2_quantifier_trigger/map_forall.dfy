// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: medium

// Map-based quantifier – Z3 needs trigger hints
lemma MapBijection<K, V>(f: map<K, V>, g: map<V, K>)
  requires forall k :: k in f ==> f[k] in g && g[f[k]] == k
  // MISSING: {:trigger f[k]} or {:trigger g[f[k]]}
  requires forall v :: v in g ==> g[v] in f && f[g[v]] == v
  ensures f.Keys == g.Values
  ensures g.Keys == f.Values
{
}
