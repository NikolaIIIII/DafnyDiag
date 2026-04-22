// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: easy

method AllPositive(a: array<int>) returns (r: bool)
  ensures r <==> forall i :: 0 <= i < a.Length ==> a[i] > 0
{
  r := true;
  var i := 0;
  while i < a.Length
    invariant 0 <= i <= a.Length
    invariant r <==> forall j :: 0 <= j < i ==> a[j] > 0
    decreases a.Length - i
  {
    if a[i] <= 0 { r := false; }
    i := i + 1;
  }
}
// The predicate below has no {:trigger} — causes quantifier explosion:
predicate SortedNoTrigger(s: seq<int>) {
  forall i, j :: 0 <= i < j < |s| ==> s[i] <= s[j]
  // MISSING: {:trigger s[i], s[j]} or {:trigger s[i+1]}
}
