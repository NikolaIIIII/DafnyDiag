// DafnyDiag Synthetic Benchmark
// category: missing_lemma
// difficulty: medium

lemma MapUpdatePreserves<K, V>(m: map<K,V>, k: K, v: V, k2: K)
  requires k2 != k
  ensures (m[k := v])[k2] == m[k2] || k2 !in m
{
  // map lemma — may need explicit reasoning about map semantics
}
