// DafnyDiag Synthetic Benchmark
// category: complex_bitvector
// difficulty: hard

// CRC-style checksum — complex BV operations
method CRC8(data: seq<bv8>) returns (crc: bv8)
  ensures crc < 256  // trivially true for bv8
{
  crc := 0;
  var i := 0;
  while i < |data|
    invariant 0 <= i <= |data|
    decreases |data| - i
  {
    crc := crc ^ data[i];
    var j := 0;
    while j < 8
      invariant 0 <= j <= 8
      decreases 8 - j
    {
      if (crc & 0x80) != 0 { crc := (crc << 1) ^ 0x07; }
      else                  { crc := crc << 1; }
      j := j + 1;
    }
    i := i + 1;
  }
}
