// DafnyDiag Synthetic Benchmark
// category: missing_trigger
// difficulty: hard

// Nested quantifier over sequences – no triggers, causes blow-up
lemma SeqProp(s: seq<int>, t: seq<int>)
  requires |s| == |t|
  requires forall i :: 0 <= i < |s| ==>
             forall j :: 0 <= j < |s| ==> (i < j ==> s[i] <= s[j])
  // MISSING: {:trigger s[i], s[j]}
  requires forall i :: 0 <= i < |t| ==>
             forall j :: 0 <= j < |t| ==> (i < j ==> t[i] >= t[j])
  // MISSING: {:trigger t[i], t[j]}
  ensures forall k :: 0 <= k < |s| ==> s[k] + t[|t|-1-k] == s[0] + t[|t|-1]
{
}
