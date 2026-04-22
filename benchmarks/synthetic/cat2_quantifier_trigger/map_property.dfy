// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: medium

// Quantifier over map keys — trigger missing
lemma MapKeyProperty<K, V>(m: map<K, V>, m2: map<K, V>)
  requires m.Keys == m2.Keys
  requires forall k :: k in m ==> m[k] == m2[k]
  // No {:trigger} on the forall above — Z3 cannot find instantiation ground
  ensures m == m2
{
}
