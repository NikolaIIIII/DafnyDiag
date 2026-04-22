// DafnyDiag Synthetic Benchmark [FIXED]
// category: missing_lemma
function Rev<T>(s: seq<T>): seq<T>
  decreases |s|
{
  if |s| == 0 then [] else Rev(s[1..]) + [s[0]]
}
lemma RevAppend<T>(s: seq<T>, t: seq<T>)
  ensures Rev(s + t) == Rev(t) + Rev(s)
{
  if |s| == 0 { assert s + t == t; }
  else {
    calc {
      Rev(s + t);
      == Rev((s + t)[1..]) + [(s + t)[0]];
      == { assert (s + t)[1..] == s[1..] + t; }
         Rev(s[1..] + t) + [s[0]];
      == { RevAppend(s[1..], t); }
         Rev(t) + Rev(s[1..]) + [s[0]];
      == Rev(t) + (Rev(s[1..]) + [s[0]]);
      == Rev(t) + Rev(s);
    }
  }
}
lemma RevInvolution<T>(s: seq<T>)
  ensures Rev(Rev(s)) == s
{
  if |s| == 0 { }
  else {
    calc {
      Rev(Rev(s));
      == Rev(Rev(s[1..]) + [s[0]]);
      == { RevAppend(Rev(s[1..]), [s[0]]); }
         Rev([s[0]]) + Rev(Rev(s[1..]));
      == { RevInvolution(s[1..]); }
         [s[0]] + s[1..];
      == s;
    }
  }
}
