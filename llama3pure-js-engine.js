/*
----------------------------------------------------------------------------

Designed by Leonardo Javier Russo
https://www.lrusso.com

JavaScript Engine for LLM Inference - Llama-3 and Gemma-3 Transformer models.
Supports GGUF files with Q8_0 weights, as a Web Worker or as a Node.js function.
In a Worker the model runs in WebGL 2, or WebGL 1, and in JavaScript without them.

----------------------------------------------------------------------------
*/

"use strict"

// ----------------------------------------------------------------------------
// Constants

var GGUF_MAGIC = 0x46554747 // "GGUF" in little-endian

// GGUF value types
var GGUF_TYPE = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
}

// GGML tensor types
var GGML_F32 = 0
var GGML_Q8_0 = 8

// Bytes of a Q8_0 block: FP16 scale + 32 int8 values
var Q8_0_BLOCK_SIZE = 34

// Prompt tokens per prefill batch
var PREFILL_BATCH_SIZE = 32

// ----------------------------------------------------------------------------
// UTF-8 decoding

// Bytes of the character at i, 0 when the end of the bytes cuts it, or minus the
// number of damaged bytes
function utf8Size(bytes, i) {
  var b0 = bytes[i]
  if (b0 < 0x80) {
    return 1
  }
  if (b0 < 0xc2 || b0 > 0xf4) {
    return -1
  }
  var size = b0 < 0xe0 ? 2 : b0 < 0xf0 ? 3 : 4
  // The second byte has a shorter range after some first bytes
  var low = b0 === 0xe0 ? 0xa0 : b0 === 0xf0 ? 0x90 : 0x80
  var high = b0 === 0xed ? 0x9f : b0 === 0xf4 ? 0x8f : 0xbf
  for (var k = 1; k < size; k++) {
    if (i + k >= bytes.length) {
      return 0
    }
    if (bytes[i + k] < low || bytes[i + k] > high) {
      return -k
    }
    low = 0x80
    high = 0xbf
  }
  return size
}

// Damaged bytes are read as U+FFFD, and a character cut at the end is left out
function decodeUTF8(bytes) {
  var str = ""
  var i = 0
  var size = 1
  while (i < bytes.length && size !== 0) {
    size = utf8Size(bytes, i)
    var cp = bytes[i]
    if (size < 0) {
      str = str + "\uFFFD"
      i = i - size
    } else if (size > 0) {
      if (size > 1) {
        cp = cp & (0x7f >> size)
        for (var k = 1; k < size; k++) {
          cp = (cp << 6) | (bytes[i + k] & 0x3f)
        }
      }
      if (cp > 0xffff) {
        cp = cp - 0x10000
        str = str + String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff))
      } else {
        str = str + String.fromCharCode(cp)
      }
      i = i + size
    }
  }
  return str
}

// Streaming decoder (Llama): a cut sequence waits for the next token's bytes
function createStreamingUTF8Decoder() {
  var pendingBytes = []
  return {
    decode: function decode(bytes, stream) {
      var i
      var combined
      if (!bytes) {
        bytes = new Uint8Array(0)
      }
      if (pendingBytes.length > 0) {
        combined = new Uint8Array(pendingBytes.length + bytes.length)
        for (i = 0; i < pendingBytes.length; i++) {
          combined[i] = pendingBytes[i]
        }
        for (i = 0; i < bytes.length; i++) {
          combined[pendingBytes.length + i] = bytes[i]
        }
        pendingBytes = []
      } else {
        combined = bytes
      }
      // Streaming: a cut sequence waits for the next token
      var len = combined.length
      var end = len
      if (stream) {
        i = 0
        while (i < len) {
          var size = utf8Size(combined, i)
          if (size === 0) {
            end = i
            break
          }
          i = i + (size < 0 ? -size : size)
        }
        for (i = end; i < len; i++) {
          pendingBytes.push(combined[i])
        }
      }
      return decodeUTF8(combined)
    },
  }
}

// ----------------------------------------------------------------------------
// State

var config = null
var weights = null
var state = null
var tokenizer = null
var ggufData = null
var ggufUint8 = null
var dataView = null
var offset = 0

// Scratch of one generate() call: tokenizer hash table, then prefill batch
// buffers, then logits. It lives in the metadata of the file that the engine
// does not use (idleOffset, idleBytes); genScratch has only what doesn't fit
var genScratch = null
var idleOffset = 0
var idleBytes = 0
// Four Float64 rows of dequantized weights (prefill kernel)
var matmulDeqRows = null

// Options of the load (llama3pure)
var temperature
var topP
var minP
var topK
var systemPrompt
var maxTokens
var contextSize
// Reply being written. If the browser takes the WebGL context away, it goes on when
// the model is loaded again
var unfinished = null
// In a Worker, the port that asks for the next token
var stepPort = null

// ----------------------------------------------------------------------------
// DataView helpers

function readUint8() {
  var val = dataView.getUint8(offset)
  offset = offset + 1
  return val
}

function readUint16() {
  var val = dataView.getUint16(offset, true)
  offset = offset + 2
  return val
}

function readUint32() {
  var val = dataView.getUint32(offset, true)
  offset = offset + 4
  return val
}

function readUint64() {
  var low = dataView.getUint32(offset, true)
  var high = dataView.getUint32(offset + 4, true)
  offset = offset + 8
  return low + high * 0x100000000
}

function readInt8() {
  var val = dataView.getInt8(offset)
  offset = offset + 1
  return val
}

function readInt32() {
  var val = dataView.getInt32(offset, true)
  offset = offset + 4
  return val
}

function readInt64() {
  var low = dataView.getUint32(offset, true)
  var high = dataView.getInt32(offset + 4, true)
  offset = offset + 8
  return low + high * 0x100000000
}

function readFloat32() {
  var val = dataView.getFloat32(offset, true)
  offset = offset + 4
  return val
}

function readFloat64() {
  var val = dataView.getFloat64(offset, true)
  offset = offset + 8
  return val
}

function readString() {
  var len = readUint64()
  var bytes = ggufUint8.subarray(offset, offset + len)
  offset = offset + len
  return decodeUTF8(bytes)
}

// ----------------------------------------------------------------------------
// FP16 conversion

// Pre-allocated buffer for float conversion (shared)
var convBuffer = new ArrayBuffer(4)
var convInt = new Uint32Array(convBuffer)
var convFloat = new Float32Array(convBuffer)

// FP16 to FP32 table (256 KB), filled on the first generate() (ensureFp16Table)
var fp16Table = new Float32Array(65536)
var fp16TableReady = false

function ensureFp16Table() {
  if (fp16TableReady) {
    return
  }
  fp16TableReady = true
  var t = fp16Table
  // e = 0: m * 2^-24; e = 31: Infinity or NaN; the upper half is the sign bit
  var scale = Math.pow(2, -24)
  for (var e = 0; e < 31; e = e + 1) {
    var base = e << 10
    var add = e === 0 ? 0 : 1024
    for (var m = 0; m < 1024; m = m + 1) {
      var v = (add + m) * scale
      t[base + m] = v
      t[base + m + 0x8000] = -v
    }
    if (e > 0) {
      scale = scale * 2
    }
  }
  t[0x7c00] = Infinity
  t[0xfc00] = -Infinity
  for (var m = 1; m < 1024; m = m + 1) {
    t[0x7c00 + m] = NaN
    t[0xfc00 + m] = NaN
  }
}

// Convert FP32 to FP16 (for Q8_0 scale storage)
function fp32ToFp16(f) {
  convFloat[0] = f
  var bits = convInt[0]
  // To the nearest, and to the even one in the middle
  bits = bits + 0xfff + ((bits >> 13) & 1)
  var sign = (bits >> 16) & 0x8000
  var exp = ((bits >> 23) & 0xff) - 127 + 15
  var mant = (bits >> 13) & 0x3ff

  if (exp <= 0) {
    // Denormalized or zero
    if (exp < -10) {
      // Too small, return signed zero
      return sign
    }
    mant = (mant | 0x400) >> (1 - exp)
    return sign | mant
  } else if (exp >= 31) {
    // Overflow to infinity
    return sign | 0x7c00
  }
  return sign | (exp << 10) | mant
}

// ----------------------------------------------------------------------------
// Q8_0 KV Cache functions
// Q8_0 format: 2 bytes (FP16 scale) + 32 bytes (int8 quants) = 34 bytes per 32 floats

// Quantize `count` floats (multiple of 32) of src into the Q8_0 cache dst
function quantizeToQ8_0Cache(src, srcOffset, dst, dstOffset, count) {
  var nb = count >> 5 // count / 32
  var bo = dstOffset // byte offset in destination

  for (var i = 0; i < nb; i = i + 1) {
    var bs = srcOffset + (i << 5) // i * 32

    // Find max absolute value in block
    var amax = 0.0
    for (var k = 0; k < 32; k = k + 1) {
      var av = src[bs + k]
      if (av < 0) {
        av = -av
      }
      if (av > amax) {
        amax = av
      }
    }

    // Compute scale
    var d = amax / 127.0
    var id = d > 0 ? 127.0 / amax : 0.0

    // Store scale as FP16
    var dFp16 = fp32ToFp16(d)
    dst[bo] = dFp16
    dst[bo + 1] = dFp16 >> 8

    // Quantize and store values (round half away from zero)
    var qo = bo + 2
    for (var k = 0; k < 32; k = k + 1) {
      var v = src[bs + k] * id
      dst[qo + k] = v > 0 ? (v + 0.5) | 0 : (v - 0.5) | 0
    }

    bo = bo + Q8_0_BLOCK_SIZE
  }
}

// ----------------------------------------------------------------------------
// Row dequantizer and prefill matmul

// Dequantize one Q8_0 row (even number of blocks) through the Int32 view: p is
// its first word, dst a Float64Array
function dequantizeRow(I32, p, dst, dstOff, cols) {
  var nbp = cols >> 6
  var o = dstOff
  for (var b = 0; b < nbp; b = b + 1) {
    var v0 = I32[p]
    var v8 = I32[p + 8]
    var d0 = fp16Table[v0 & 0xffff]
    var d1 = fp16Table[v8 >>> 16]
    dst[o] = d0 * ((v0 << 8) >> 24)
    dst[o + 1] = d0 * (v0 >> 24)
    for (var k = 1; k < 8; k = k + 1) {
      var v = I32[p + k]
      var j = o + 4 * k - 2
      dst[j] = d0 * ((v << 24) >> 24)
      dst[j + 1] = d0 * ((v << 16) >> 24)
      dst[j + 2] = d0 * ((v << 8) >> 24)
      dst[j + 3] = d0 * (v >> 24)
    }
    dst[o + 30] = d0 * ((v8 << 24) >> 24)
    dst[o + 31] = d0 * ((v8 << 16) >> 24)
    for (var k = 9; k < 17; k = k + 1) {
      var v = I32[p + k]
      var j = o + 4 * k - 4
      dst[j] = d1 * ((v << 24) >> 24)
      dst[j + 1] = d1 * ((v << 16) >> 24)
      dst[j + 2] = d1 * ((v << 8) >> 24)
      dst[j + 3] = d1 * (v >> 24)
    }
    p = p + 17
    o = o + 64
  }
}

// Prefill matmul: 4 rows are dequantized into matmulDeqRows, then a 4-row x
// 3-token tile (12 accumulators; 1-2 tokens left: 2 lanes), same column order
// as the single-token kernel. With stage, xs64 is filled first, last token first
// and each backwards: the w2 staging lies over hb itself (slot b covers tokens
// 2b, 2b+1)
function deqTile(outs, xs, bt, nTok, i, cols) {
  var buf0 = matmulDeqRows[0]
  var buf1 = matmulDeqRows[1]
  var buf2 = matmulDeqRows[2]
  var buf3 = matmulDeqRows[3]
  var xA = xs[bt]
  var s0 = 0.0
  var s1 = 0.0
  var s2 = 0.0
  var s3 = 0.0
  var t0 = 0.0
  var t1 = 0.0
  var t2 = 0.0
  var t3 = 0.0
  var u0 = 0.0
  var u1 = 0.0
  var u2 = 0.0
  var u3 = 0.0
  if (nTok === 3) {
    var xB = xs[bt + 1]
    var xC = xs[bt + 2]
    for (var j = 0; j < cols; j = j + 1) {
      var a = xA[j]
      var e = xB[j]
      var q = xC[j]
      var w0 = buf0[j]
      var w1 = buf1[j]
      var w2 = buf2[j]
      var w3 = buf3[j]
      s0 = s0 + a * w0
      t0 = t0 + e * w0
      u0 = u0 + q * w0
      s1 = s1 + a * w1
      t1 = t1 + e * w1
      u1 = u1 + q * w1
      s2 = s2 + a * w2
      t2 = t2 + e * w2
      u2 = u2 + q * w2
      s3 = s3 + a * w3
      t3 = t3 + e * w3
      u3 = u3 + q * w3
    }
    var oC = outs[bt + 2]
    oC[i] = u0
    oC[i + 1] = u1
    oC[i + 2] = u2
    oC[i + 3] = u3
  } else {
    var xB = xs[nTok > 1 ? bt + 1 : bt]
    for (var j = 0; j < cols; j = j + 1) {
      var a = xA[j]
      var e = xB[j]
      var w0 = buf0[j]
      var w1 = buf1[j]
      var w2 = buf2[j]
      var w3 = buf3[j]
      s0 = s0 + a * w0
      t0 = t0 + e * w0
      s1 = s1 + a * w1
      t1 = t1 + e * w1
      s2 = s2 + a * w2
      t2 = t2 + e * w2
      s3 = s3 + a * w3
      t3 = t3 + e * w3
    }
  }
  var oA = outs[bt]
  oA[i] = s0
  oA[i + 1] = s1
  oA[i + 2] = s2
  oA[i + 3] = s3
  if (nTok > 1) {
    var oB = outs[bt + 1]
    oB[i] = t0
    oB[i + 1] = t1
    oB[i + 2] = t2
    oB[i + 3] = t3
  }
}

function matmulBatch(outs, xs, xs64, stage, m, batchSize) {
  var rows = m.rows
  var cols = m.cols
  if (stage) {
    for (var b = batchSize - 1; b >= 0; b = b - 1) {
      var d = xs64[b]
      var x = xs[b]
      for (var j = cols - 1; j >= 0; j = j - 1) {
        d[j] = x[j]
      }
    }
  }
  var rows4 = rows & ~3
  var buf0 = matmulDeqRows[0]
  var buf1 = matmulDeqRows[1]
  var buf2 = matmulDeqRows[2]
  var buf3 = matmulDeqRows[3]
  var view = m.view
  var base = m.base
  var rowWords = m.rowWords
  for (var i = 0; i < rows4; i = i + 4) {
    var p = base + i * rowWords
    dequantizeRow(view, p, buf0, 0, cols)
    dequantizeRow(view, p + rowWords, buf1, 0, cols)
    dequantizeRow(view, p + rowWords + rowWords, buf2, 0, cols)
    dequantizeRow(view, p + rowWords + rowWords + rowWords, buf3, 0, cols)
    for (var bt = 0; bt < batchSize; bt = bt + 3) {
      var nTok = batchSize - bt
      if (nTok > 3) {
        nTok = 3
      }
      deqTile(outs, xs64, bt, nTok, i, cols)
    }
  }
  // Remaining 1-3 rows
  for (var i = rows4; i < rows; i = i + 1) {
    dequantizeRow(view, base + i * rowWords, buf0, 0, cols)
    for (var bt = 0; bt < batchSize; bt = bt + 1) {
      var xArr = xs64[bt]
      var s = 0.0
      for (var j = 0; j < cols; j = j + 1) {
        s = s + xArr[j] * buf0[j]
      }
      outs[bt][i] = s
    }
  }
}
// ----------------------------------------------------------------------------
// Matrix kernel, single token

// 6 rows per step, one Int32 word (4 weights) per row, so every x load serves
// 6 rows; q = word of row i, the other rows at fixed strides; blocks walked in
// pairs (17 words). The last group starts at rows - 6 (same values twice).
function matmul(out, x, m) {
  var I32 = m.view
  var rows = m.rows
  var cols = m.cols
  var rowWords = m.rowWords
  var lastI = rows - 6
  var w1 = rowWords
  var w2 = (w1 + rowWords) | 0
  var w3 = (w2 + rowWords) | 0
  var w4 = (w3 + rowWords) | 0
  var w5 = (w4 + rowWords) | 0
  var q = 0
  for (var i = 0; i < rows; i = i + 6) {
    if (i > lastI) {
      i = lastI
    }
    q = (m.base + i * rowWords) | 0
    var s0 = 0.0
    var s1 = 0.0
    var s2 = 0.0
    var s3 = 0.0
    var s4 = 0.0
    var s5 = 0.0
    for (var xb = 0; xb < cols; xb = xb + 64) {
      // Even block: word 0 holds the scale (low half) and weights 0-1
      var v0 = I32[q]
      var v1 = I32[(q + w1) | 0]
      var v2 = I32[(q + w2) | 0]
      var v3 = I32[(q + w3) | 0]
      var v4 = I32[(q + w4) | 0]
      var v5 = I32[(q + w5) | 0]
      var e0 = v0 & 0xffff
      var e1 = v1 & 0xffff
      var e2 = v2 & 0xffff
      var e3 = v3 & 0xffff
      var e4 = v4 & 0xffff
      var e5 = v5 & 0xffff
      var xa = x[xb]
      var xd = x[(xb + 1) | 0]
      var a0 = xa * ((v0 << 8) >> 24) + xd * (v0 >> 24)
      var a1 = xa * ((v1 << 8) >> 24) + xd * (v1 >> 24)
      var a2 = xa * ((v2 << 8) >> 24) + xd * (v2 >> 24)
      var a3 = xa * ((v3 << 8) >> 24) + xd * (v3 >> 24)
      var a4 = xa * ((v4 << 8) >> 24) + xd * (v4 >> 24)
      var a5 = xa * ((v5 << 8) >> 24) + xd * (v5 >> 24)
      // Words 1-7: weights 2-29
      var j = (xb + 2) | 0
      var qEnd = (q + 8) | 0
      for (q = (q + 1) | 0; q < qEnd; q = (q + 1) | 0) {
        v0 = I32[q]
        v1 = I32[(q + w1) | 0]
        v2 = I32[(q + w2) | 0]
        v3 = I32[(q + w3) | 0]
        v4 = I32[(q + w4) | 0]
        v5 = I32[(q + w5) | 0]
        xa = x[j]
        var xb1 = x[(j + 1) | 0]
        var xc = x[(j + 2) | 0]
        xd = x[(j + 3) | 0]
        j = (j + 4) | 0
        a0 =
          a0 +
          xa * ((v0 << 24) >> 24) +
          xb1 * ((v0 << 16) >> 24) +
          xc * ((v0 << 8) >> 24) +
          xd * (v0 >> 24)
        a1 =
          a1 +
          xa * ((v1 << 24) >> 24) +
          xb1 * ((v1 << 16) >> 24) +
          xc * ((v1 << 8) >> 24) +
          xd * (v1 >> 24)
        a2 =
          a2 +
          xa * ((v2 << 24) >> 24) +
          xb1 * ((v2 << 16) >> 24) +
          xc * ((v2 << 8) >> 24) +
          xd * (v2 >> 24)
        a3 =
          a3 +
          xa * ((v3 << 24) >> 24) +
          xb1 * ((v3 << 16) >> 24) +
          xc * ((v3 << 8) >> 24) +
          xd * (v3 >> 24)
        a4 =
          a4 +
          xa * ((v4 << 24) >> 24) +
          xb1 * ((v4 << 16) >> 24) +
          xc * ((v4 << 8) >> 24) +
          xd * (v4 >> 24)
        a5 =
          a5 +
          xa * ((v5 << 24) >> 24) +
          xb1 * ((v5 << 16) >> 24) +
          xc * ((v5 << 8) >> 24) +
          xd * (v5 >> 24)
      }
      // Word 8 (q): weights 30-31 (low half); the odd scale is in its high half
      v0 = I32[q]
      v1 = I32[(q + w1) | 0]
      v2 = I32[(q + w2) | 0]
      v3 = I32[(q + w3) | 0]
      v4 = I32[(q + w4) | 0]
      v5 = I32[(q + w5) | 0]
      var o0 = v0 >>> 16
      var o1 = v1 >>> 16
      var o2 = v2 >>> 16
      var o3 = v3 >>> 16
      var o4 = v4 >>> 16
      var o5 = v5 >>> 16
      xa = x[(xb + 30) | 0]
      xd = x[(xb + 31) | 0]
      a0 = a0 + xa * ((v0 << 24) >> 24) + xd * ((v0 << 16) >> 24)
      a1 = a1 + xa * ((v1 << 24) >> 24) + xd * ((v1 << 16) >> 24)
      a2 = a2 + xa * ((v2 << 24) >> 24) + xd * ((v2 << 16) >> 24)
      a3 = a3 + xa * ((v3 << 24) >> 24) + xd * ((v3 << 16) >> 24)
      a4 = a4 + xa * ((v4 << 24) >> 24) + xd * ((v4 << 16) >> 24)
      a5 = a5 + xa * ((v5 << 24) >> 24) + xd * ((v5 << 16) >> 24)
      s0 = s0 + fp16Table[e0] * a0
      s1 = s1 + fp16Table[e1] * a1
      s2 = s2 + fp16Table[e2] * a2
      s3 = s3 + fp16Table[e3] * a3
      s4 = s4 + fp16Table[e4] * a4
      s5 = s5 + fp16Table[e5] * a5
      // Odd block: words 9-16, weights 32-63 (0.0 + p is p)
      a0 = 0.0
      a1 = 0.0
      a2 = 0.0
      a3 = 0.0
      a4 = 0.0
      a5 = 0.0
      j = (xb + 32) | 0
      qEnd = (q + 9) | 0
      for (q = (q + 1) | 0; q < qEnd; q = (q + 1) | 0) {
        v0 = I32[q]
        v1 = I32[(q + w1) | 0]
        v2 = I32[(q + w2) | 0]
        v3 = I32[(q + w3) | 0]
        v4 = I32[(q + w4) | 0]
        v5 = I32[(q + w5) | 0]
        xa = x[j]
        var xb1 = x[(j + 1) | 0]
        var xc = x[(j + 2) | 0]
        xd = x[(j + 3) | 0]
        j = (j + 4) | 0
        a0 =
          a0 +
          xa * ((v0 << 24) >> 24) +
          xb1 * ((v0 << 16) >> 24) +
          xc * ((v0 << 8) >> 24) +
          xd * (v0 >> 24)
        a1 =
          a1 +
          xa * ((v1 << 24) >> 24) +
          xb1 * ((v1 << 16) >> 24) +
          xc * ((v1 << 8) >> 24) +
          xd * (v1 >> 24)
        a2 =
          a2 +
          xa * ((v2 << 24) >> 24) +
          xb1 * ((v2 << 16) >> 24) +
          xc * ((v2 << 8) >> 24) +
          xd * (v2 >> 24)
        a3 =
          a3 +
          xa * ((v3 << 24) >> 24) +
          xb1 * ((v3 << 16) >> 24) +
          xc * ((v3 << 8) >> 24) +
          xd * (v3 >> 24)
        a4 =
          a4 +
          xa * ((v4 << 24) >> 24) +
          xb1 * ((v4 << 16) >> 24) +
          xc * ((v4 << 8) >> 24) +
          xd * (v4 >> 24)
        a5 =
          a5 +
          xa * ((v5 << 24) >> 24) +
          xb1 * ((v5 << 16) >> 24) +
          xc * ((v5 << 8) >> 24) +
          xd * (v5 >> 24)
      }
      s0 = s0 + fp16Table[o0] * a0
      s1 = s1 + fp16Table[o1] * a1
      s2 = s2 + fp16Table[o2] * a2
      s3 = s3 + fp16Table[o3] * a3
      s4 = s4 + fp16Table[o4] * a4
      s5 = s5 + fp16Table[o5] * a5
    }
    out[i] = s0
    out[i + 1] = s1
    out[i + 2] = s2
    out[i + 3] = s3
    out[i + 4] = s4
    out[i + 5] = s5
  }
}

// ----------------------------------------------------------------------------
// Math functions

// tanh by a Padé approximant, ±1 beyond 4.97 (where it gets to 1)
function fastTanh(x) {
  if (x < -4.97) {
    return -1.0
  }
  if (x > 4.97) {
    return 1.0
  }
  var x2 = x * x
  return (
    (x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)))) /
    (135135.0 + x2 * (62370.0 + x2 * (3150.0 + 28.0 * x2)))
  )
}

// RMS norm of x[off..off+size) into out (w from 0); Gemma weights already
// carry the +1. Also the per-head QK norms
function rmsnorm(out, x, off, w, size, eps, invSize) {
  var ss = 0.0
  var end = off + size
  for (var i = off; i < end; i = i + 1) {
    var v = x[i]
    ss = ss + v * v
  }
  ss = 1.0 / Math.sqrt(ss * invSize + eps)
  var wi = 0
  for (var i = off; i < end; i = i + 1, wi = wi + 1) {
    out[i] = w[wi] * ss * x[i]
  }
}

// Fused embedding scale + RMS norm for Gemma first layer (scales x in place)
function rmsnormGemmaFusedScale(out, x, w, size, eps, invSize, scale) {
  var ss = 0.0
  for (var i = 0; i < size; i = i + 1) {
    var xv = x[i] * scale
    x[i] = xv
    ss = ss + xv * xv
  }
  ss = 1.0 / Math.sqrt(ss * invSize + eps)
  for (var i = 0; i < size; i = i + 1) {
    out[i] = w[i] * ss * x[i]
  }
}

function accum(a, b, size) {
  for (var i = 0; i < size; i = i + 1) {
    a[i] = a[i] + b[i]
  }
}

// ----------------------------------------------------------------------------
// GGUF parsing

// Keys read by the engine in the two groups of metadata that are skipped
var USED_METADATA_KEYS = {
  "general.architecture": true,
  "general.alignment": true,
  "tokenizer.ggml.tokens": true,
  "tokenizer.ggml.eos_token_id": true,
}

// True when the chat template of the model starts the system prompt with the date
var hasDate = false

// Bytes of a value of each GGUF type (0: string and array)
var GGUF_SIZES = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8]

// Skip n GGUF strings, return the longest; 4 per iteration keeps
// JavaScriptCore's top tier out of the load
function skipStrings(n) {
  var dv = dataView
  var p = offset
  var slen = 0
  var maxLen = 0
  var n4 = n & ~3
  for (var i = 0; i < n4; i = i + 4) {
    slen = dv.getUint32(p, true)
    maxLen = slen > maxLen ? slen : maxLen
    p = p + 8 + slen
    slen = dv.getUint32(p, true)
    maxLen = slen > maxLen ? slen : maxLen
    p = p + 8 + slen
    slen = dv.getUint32(p, true)
    maxLen = slen > maxLen ? slen : maxLen
    p = p + 8 + slen
    slen = dv.getUint32(p, true)
    maxLen = slen > maxLen ? slen : maxLen
    p = p + 8 + slen
  }
  for (var i = n4; i < n; i = i + 1) {
    slen = dv.getUint32(p, true)
    maxLen = slen > maxLen ? slen : maxLen
    p = p + 8 + slen
  }
  offset = p
  return maxLen
}

// Advance offset past a value without building any JS objects
function skipGGUFValue(type) {
  var count = 1
  if (type === GGUF_TYPE.ARRAY) {
    type = readUint32()
    count = readUint64()
  }
  if (type === GGUF_TYPE.STRING) {
    skipStrings(count)
  } else if (GGUF_SIZES[type]) {
    offset = offset + count * GGUF_SIZES[type]
  } else {
    throw new Error("Unknown GGUF type: " + type)
  }
}

function parseGGUF(arrayBuffer) {
  ggufData = arrayBuffer
  dataView = new DataView(arrayBuffer)
  offset = 0

  var magic = readUint32()
  if (magic !== GGUF_MAGIC) {
    throw new Error(
      "Invalid GGUF magic: expected " +
        GGUF_MAGIC.toString(16) +
        ", got " +
        magic.toString(16)
    )
  }

  offset = 8
  var nTensors = readUint64()
  var nKV = readUint64()

  var metadata = {}
  var i
  var key
  var valueType
  // Longest run of skipped keys: where its first value is and how many
  var runKeys = 0
  var runType = 0
  var idleType = 0
  var idleKeys = 0
  idleBytes = 0

  for (i = 0; i < nKV; i = i + 1) {
    key = readString()
    valueType = readUint32()
    if (key === "tokenizer.chat_template") {
      // Only here: the value is lost when the file is parsed again
      var start = offset
      hasDate = readString().indexOf("Cutting Knowledge Date") >= 0
      offset = start
    }
    if (
      !USED_METADATA_KEYS[key] &&
      (key.indexOf("general.") === 0 || key.indexOf("tokenizer.") === 0)
    ) {
      runType = runKeys === 0 ? offset - 4 : runType
      runKeys = runKeys + 1
      skipGGUFValue(valueType)
      if (offset - runType - 16 > idleBytes) {
        idleType = runType
        idleKeys = runKeys
        idleBytes = offset - runType - 16
      }
    } else {
      runKeys = 0
      metadata[key] = readGGUFValue(valueType)
    }
  }

  if (idleBytes > 0) {
    // The run becomes one array of bytes, so the file can be parsed again
    dataView.setUint32(idleType, GGUF_TYPE.ARRAY, true)
    dataView.setUint32(idleType + 4, GGUF_TYPE.UINT8, true)
    dataView.setUint32(idleType + 8, idleBytes, true)
    dataView.setUint32(idleType + 12, 0, true)
    dataView.setUint32(16, nKV - idleKeys + 1, true)
    idleOffset = (idleType + 23) & ~7
    idleBytes = idleBytes - 7
  }

  var tensors = {}
  for (i = 0; i < nTensors; i = i + 1) {
    var name = readString()
    var nDims = readUint32()
    var nElements = 1
    for (var d = 0; d < nDims; d = d + 1) {
      nElements = nElements * readUint64()
    }
    var type = readUint32()
    var tensorOffset = readUint64()

    tensors[name] = {
      type: type,
      offset: tensorOffset,
      nElements: nElements,
    }
  }

  var alignment = metadata["general.alignment"] || 32
  var tensorDataOffset = Math.ceil(offset / alignment) * alignment

  return {
    metadata: metadata,
    tensors: tensors,
    tensorDataOffset: tensorDataOffset,
  }
}

// The token strings stay in the file: note where the array starts and its
// longest string (per-token tables: ensureVocabTables)
function readStringRefs(arrLen) {
  var start = offset
  var maxLen = skipStrings(arrLen)
  return {
    __stringRefs: true,
    vocabOffset: start,
    vocabCount: arrLen,
    vocabMaxLen: maxLen,
  }
}

function readGGUFValue(type) {
  switch (type) {
    case GGUF_TYPE.UINT8:
      return readUint8()
    case GGUF_TYPE.INT8:
      return readInt8()
    case GGUF_TYPE.UINT16:
      return readUint16()
    case GGUF_TYPE.INT16:
      offset = offset + 2
      return dataView.getInt16(offset - 2, true)
    case GGUF_TYPE.UINT32:
      return readUint32()
    case GGUF_TYPE.INT32:
      return readInt32()
    case GGUF_TYPE.FLOAT32:
      return readFloat32()
    case GGUF_TYPE.BOOL:
      return readUint8() !== 0
    case GGUF_TYPE.STRING:
      return readString()
    case GGUF_TYPE.UINT64:
      return readUint64()
    case GGUF_TYPE.INT64:
      return readInt64()
    case GGUF_TYPE.FLOAT64:
      return readFloat64()
    case GGUF_TYPE.ARRAY:
      var arrType = readUint32()
      var arrLen = readUint64()
      if (arrType === GGUF_TYPE.STRING) {
        return readStringRefs(arrLen)
      }
      var arr = new Array(arrLen)
      for (var i = 0; i < arrLen; i = i + 1) {
        arr[i] = readGGUFValue(arrType)
      }
      return arr
    default:
      throw new Error("Unknown GGUF type: " + type)
  }
}

// ----------------------------------------------------------------------------
// Model loading

// Source of the model: a buffer, a File, or a download whose pieces are asked to
// the page. Null when nothing is open. The last two stay after the load, to load
// the model again
var source = null
// Load in progress (loadSource)
var load = null

// Bytes read at once (a request to a server costs more than one to the disk)
var FILE_AHEAD_BYTES = 8388608
var REMOTE_AHEAD_BYTES = 16777216
// A header is never bigger than this: a broken file is not read whole for it
var MAX_HEADER_BYTES = 134217728

function readError(message) {
  var err = new Error(message)
  err.reading = true
  return err
}

function openSource(data) {
  closeSource()
  source = {
    buffer: data.model || null,
    file: data.file || null,
    isRemote: data.isRemote === true,
    size: 0,
    // Last piece read and its position in the file
    ahead: null,
    aheadAt: 0,
    // Bytes that the load is waiting for (sourceHas)
    wantAt: 0,
    wantLength: 0,
    // End of the last bytes read
    loaded: 0,
  }
  if (source.buffer !== null) {
    source.size = source.buffer.byteLength
  } else {
    source.size = source.file !== null ? source.file.size : data.size
  }
}

// Free the piece read ahead
function closeSource() {
  if (source !== null && source.ahead !== null) {
    freeBuffer(source.ahead.buffer)
    source.ahead = null
  }
}

function sourceProgress() {
  postMessage({ type: "progress", loaded: source.loaded, total: source.size })
}

// True when those bytes of the file are in memory; if not, the load stops until
// the piece that starts with them is read (continueLoad)
function sourceHas(at, length) {
  var s = source
  if (at + length > s.size) {
    throw new Error("The file is not complete")
  }
  if (
    s.buffer !== null ||
    (s.ahead !== null &&
      at >= s.aheadAt &&
      at + length <= s.aheadAt + s.ahead.length)
  ) {
    return true
  }
  var piece = s.file !== null ? FILE_AHEAD_BYTES : REMOTE_AHEAD_BYTES
  s.wantAt = at
  s.wantLength = Math.min(Math.max(piece, length), s.size - at)
  return false
}

// Bytes of the file, valid until the next piece is read. sourceHas goes first
function readSource(at, length) {
  var s = source
  if (s.buffer !== null) {
    s.loaded = at + length
    return new Uint8Array(s.buffer, at, length)
  }
  return s.ahead.subarray(at - s.aheadAt, at - s.aheadAt + length)
}

function keepPiece(buffer) {
  var s = source
  if (!buffer || buffer.byteLength !== s.wantLength) {
    throw readError("The model could not be read")
  }
  s.ahead = new Uint8Array(buffer)
  s.aheadAt = s.wantAt
  s.loaded = s.wantAt + s.wantLength
  sourceProgress()
}

function readFilePiece() {
  var s = source
  var buffer = null
  try {
    buffer = new self.FileReaderSync().readAsArrayBuffer(
      s.file.slice(s.wantAt, s.wantAt + s.wantLength)
    )
  } catch (err) {
    throw readError("The model could not be read: " + err)
  }
  keepPiece(buffer)
}

// The piece asked to the page, or null if it could not be downloaded. The page does
// it because a Worker of a data: URL can't make requests to any server
function receivePiece(buffer) {
  if (load === null) {
    return
  }
  if (buffer === null) {
    failLoad(readError("The model could not be downloaded"))
    return
  }
  try {
    keepPiece(buffer)
  } catch (err) {
    failLoad(err)
    return
  }
  continueLoad()
}

// Copy of the file up to the tensor data, in load.header. The piece it comes from
// stays as the read-ahead, with the first tensors. Like the other steps, returns
// false when it needs bytes that are not in memory
function headerStep() {
  var s = source
  while (true) {
    if (!sourceHas(0, load.headerLength)) {
      return false
    }
    var isLast =
      load.headerLength === s.size || load.headerLength >= MAX_HEADER_BYTES
    try {
      ggufUint8 = readSource(0, load.headerLength)
      var end = parseGGUF(ggufUint8.buffer).tensorDataOffset
      if (end <= load.headerLength || isLast) {
        load.header = ggufUint8.buffer.slice(0, end)
        return true
      }
    } catch (err) {
      if (isLast || !(err instanceof RangeError)) {
        throw err
      }
    }
    // Too short, and parseGGUF may have written in it: a bigger one, read again
    closeSource()
    load.headerLength = Math.min(load.headerLength * 2, s.size)
  }
}

// Everything to WebGL 2, else to WebGL 1: gpu stays null when neither can
function gpuStep() {
  while (load.version > 0) {
    try {
      if (gpu === null) {
        var gl = gpuContext(load.version)
        if (gl !== null) {
          gpuCreate(gl, load.version)
          gpuPlanUpload()
        }
      }
      if (gpu !== null) {
        return gpuUploadStep()
      }
    } catch (err) {
      gpuRelease()
      // eslint-disable-next-line no-console
      console.log(err)
    }
    load.version = load.version - 1
  }
  return true
}

// The whole file in one buffer (JavaScript mode), in load.whole. The header, when
// it was already read, is copied and freed: parseGGUF can read it again
function wholeStep() {
  var s = source
  if (load.whole === null) {
    load.whole = s.buffer
    if (s.buffer === null) {
      load.whole = new ArrayBuffer(s.size)
      if (load.header !== null) {
        new Uint8Array(load.whole).set(new Uint8Array(load.header))
        load.wholeAt = load.header.byteLength
      }
    }
    if (load.header !== null) {
      freeBuffer(load.header)
      load.header = null
    }
  }
  if (s.buffer !== null) {
    return true
  }
  // Small steps, to use all of every piece
  while (load.wholeAt < s.size) {
    var n = Math.min(1048576, s.size - load.wholeAt)
    if (!sourceHas(load.wholeAt, n)) {
      return false
    }
    new Uint8Array(load.whole, load.wholeAt, n).set(readSource(load.wholeAt, n))
    load.wholeAt = load.wholeAt + n
  }
  return true
}

// Config, tokenizer, weights and state from the whole file, or only from its
// header when the matrices go to the GPU
function prepareModel(arrayBuffer, onGpu) {
  // Reset vocab cache when loading a new model
  vocabHashHead = null
  vocabHashNext = null
  genScratch = null

  ggufUint8 = new Uint8Array(arrayBuffer)

  var gguf = parseGGUF(arrayBuffer)
  var meta = gguf.metadata

  var arch = meta["general.architecture"] || "llama"
  var keyPrefix = arch
  var isGemma = arch === "gemma3" || arch === "gemma2" || arch === "gemma"

  postMessage({ type: "progress" })

  // Limit context length to avoid massive KV cache allocations in browser
  var modelSeqLen = meta[keyPrefix + ".context_length"] || 2048

  config = {
    dim: meta[keyPrefix + ".embedding_length"] || 4096,
    hiddenDim: meta[keyPrefix + ".feed_forward_length"] || 11008,
    nLayers: meta[keyPrefix + ".block_count"] || 32,
    nHeads: meta[keyPrefix + ".attention.head_count"] || 32,
    nKvHeads:
      meta[keyPrefix + ".attention.head_count_kv"] ||
      meta[keyPrefix + ".attention.head_count"] ||
      32,
    vocabSize: meta[keyPrefix + ".vocab_size"] || 32000,
    seqLen: contextSize > 0 ? Math.min(modelSeqLen, contextSize) : modelSeqLen,
    ropeTheta:
      meta[keyPrefix + ".rope.freq_base"] || (isGemma ? 1000000.0 : 500000.0),
    headDim: meta[keyPrefix + ".attention.key_length"] || 0,
    isGemma: isGemma,
    rmsNormEps: meta[keyPrefix + ".attention.layer_norm_rms_epsilon"] || 1e-6,
    finalLogitSoftcapping: meta[keyPrefix + ".final_logit_softcapping"] || 0.0,
    // Sliding window attention parameters for Gemma3
    swaWindow: meta[keyPrefix + ".attention.sliding_window"] || 1 << 30,
    ropeThetaSwa: meta[keyPrefix + ".rope.freq_base_swa"] || 10000.0,
    // Linear scaling of the positions, in the layers without a window (Gemma 3 4B)
    ropeScale: meta[keyPrefix + ".rope.scaling.factor"] || 1,
    swaPattern: isGemma ? 6 : 1, // Gemma3: layers 0-4 are SWA, layer 5 is dense, etc.
  }

  if (config.headDim === 0) {
    config.headDim = (config.dim / config.nHeads) | 0
  }

  var vocabRefs = meta["tokenizer.ggml.tokens"]
  var vocabSize = 0
  var vocabOffset = 0
  var vocabMaxLen = 0
  if (vocabRefs && vocabRefs.__stringRefs) {
    vocabSize = vocabRefs.vocabCount
    vocabOffset = vocabRefs.vocabOffset
    vocabMaxLen = vocabRefs.vocabMaxLen
  }

  if (vocabSize > 0) {
    config.vocabSize = vocabSize
  }

  tokenizer = {
    // Token strings start / longest one (per-token tables: ensureVocabTables)
    vocabOffset: vocabOffset,
    vocabMaxLen: vocabMaxLen,
    vocabLengths: null,
    vocabSparseCum: null,
    vocabSize: vocabSize,
    eosToken: meta["tokenizer.ggml.eos_token_id"] || 2,
    // Tokens that end a reply (ensureVocabTables)
    endTokens: null,
    // Ids of the special tokens looked up so far (findSpecialToken)
    specialTokens: {},
  }

  weights = loadWeights(gguf, onGpu)
  state = createRunState(config, onGpu)
}

// Free the buffer of the caller now: the model is in the textures
function freeModelBuffer() {
  freeBuffer(source.buffer)
  source.buffer = null
  // Safari keeps the pages of the freed file until they are asked for again: an
  // empty buffer of the same size, freed at once, gives them back to the system
  try {
    freeBuffer(new ArrayBuffer(source.size))
  } catch (err) {
    // No room for it: the pages stay with the browser
  }
}

// Load the model of the source. chatHistory: chat to reply when it is loaded (the
// WebGL context was lost), or null
function loadSource(chatHistory) {
  // Let go of the previous model before reading this one. weights is null until
  // the load ends well
  gpuRelease()
  closeSource()
  weights = null
  state = null
  hasDate = false
  ggufData = null
  dataView = null
  ggufUint8 = new Uint8Array(0)

  var s = source
  var piece = s.file !== null ? FILE_AHEAD_BYTES : REMOTE_AHEAD_BYTES
  load = {
    // Steps: 0 the header, 1 the textures, 2 the whole file
    step: typeof OffscreenCanvas !== "undefined" ? 0 : 2,
    headerLength: s.buffer !== null ? s.size : Math.min(s.size, piece),
    header: null,
    version: 2,
    whole: null,
    wholeAt: 0,
    chatHistory: chatHistory,
  }
  continueLoad()
}

// Go on with the load until it ends or needs a piece from the page (receivePiece)
function continueLoad() {
  try {
    if (!(source.size > 0)) {
      throw readError("The size of the model is not known")
    }
    while (!loadStep()) {
      closeSource()
      if (source.isRemote) {
        postMessage({
          type: "read",
          at: source.wantAt,
          length: source.wantLength,
        })
        return
      }
      readFilePiece()
    }
  } catch (err) {
    failLoad(err)
    return
  }
  endLoad()
}

function loadStep() {
  if (load.step === 0) {
    if (!headerStep()) {
      return false
    }
    prepareModel(load.header, true)
    load.step = 1
  }
  if (load.step === 1) {
    if (!gpuStep()) {
      return false
    }
    load.step = 2
  }
  if (gpu === null) {
    if (!wholeStep()) {
      return false
    }
    prepareModel(load.whole, false)
  } else if (source.buffer !== null) {
    freeModelBuffer()
  }
  return true
}

function endLoad() {
  var chatHistory = load.chatHistory
  load = null
  closeSource()
  // A buffer can't be read again
  if (source.file === null && !source.isRemote) {
    source = null
  }
  if (chatHistory !== null) {
    llama3pure({ type: "generate", chatHistory: chatHistory })
  } else {
    postMessage({ type: "loaded" })
  }
}

// "read": the file or the download failed; "model": it can't be used
function failLoad(err) {
  var chatHistory = load.chatHistory
  load = null
  gpuRelease()
  weights = null
  closeSource()
  if (source.file === null && !source.isRemote) {
    source = null
  }
  // eslint-disable-next-line no-console
  console.log(err)
  if (chatHistory !== null) {
    failReply()
  } else {
    postMessage({ type: "error", error: err && err.reading ? "read" : "model" })
  }
}

// With onGpu only the header is in memory: the records have the position in the
// file (`at`) instead of a view
function loadWeights(gguf, onGpu) {
  var tensors = gguf.tensors
  var baseOffset = gguf.tensorDataOffset
  var w = {}
  // Int32 view over the whole file, shared by the matrices (`base` = matrix
  // start); null when the file is too big for it: one view per matrix
  var sharedView = null
  if (!onGpu && ggufData.byteLength / 4 < 2147483648) {
    sharedView = new Int32Array(ggufData, 0, Math.floor(ggufData.byteLength / 4))
  }

  function checkEnd(name, end) {
    if (end > source.size) {
      throw new Error("The file is not complete: " + name)
    }
  }

  // Norm: zero-copy F32 view, null if the model does not have it
  function loadNorm(name) {
    var t = tensors[name]
    if (!t) {
      return null
    }
    var off = baseOffset + t.offset
    if (t.type !== GGML_F32 || (off & 3) !== 0) {
      throw new Error(
        "The model could not be loaded: only Llama 3 and Gemma 3 GGUF files with Q8_0 weights are supported."
      )
    }
    checkEnd(name, off + t.nElements * 4)
    if (onGpu) {
      return { at: off, length: t.nElements }
    }
    return new Float32Array(ggufData, off, t.nElements)
  }

  // Q8_0 weight matrix, read in place
  function loadMatrix(name, rows, cols) {
    var t = tensors[name]
    if (!t) {
      throw new Error("Missing tensor: " + name)
    }
    var off = baseOffset + t.offset
    if (t.type !== GGML_Q8_0 || (cols & 63) !== 0 || (off & 3) !== 0) {
      throw new Error(
        "The model could not be loaded: only Llama 3 and Gemma 3 GGUF files with Q8_0 weights are supported."
      )
    }
    var rowWords = ((cols >> 5) * Q8_0_BLOCK_SIZE) >> 2
    checkEnd(name, off + rows * rowWords * 4)
    if (onGpu) {
      return {
        view: null,
        base: 0,
        rows: rows,
        cols: cols,
        rowWords: rowWords,
        at: off,
      }
    }
    return {
      view: sharedView || new Int32Array(ggufData, off, rows * rowWords),
      base: sharedView ? (off / 4) | 0 : 0,
      rows: rows,
      cols: cols,
      rowWords: rowWords,
    }
  }

  var dim = config.dim
  var hiddenDim = config.hiddenDim
  var kvDim = config.nKvHeads * config.headDim
  var qDim = config.nHeads * config.headDim

  w.tokenEmbedding = loadMatrix("token_embd.weight", config.vocabSize, dim)
  w.layers = []

  // Tensors of one layer; the matrices are (out_dim, in_dim) = (rows, cols)
  function loadLayer(l) {
    var blk = "blk." + l + "."
    var layer = {}
    layer.rmsAttWeight = loadNorm(blk + "attn_norm.weight")
    layer.rmsFfnWeight = loadNorm(blk + "ffn_norm.weight")
    layer.wq = loadMatrix(blk + "attn_q.weight", qDim, dim)
    layer.wk = loadMatrix(blk + "attn_k.weight", kvDim, dim)
    layer.wv = loadMatrix(blk + "attn_v.weight", kvDim, dim)
    layer.wo = loadMatrix(blk + "attn_output.weight", dim, qDim)
    layer.w1 = loadMatrix(blk + "ffn_gate.weight", hiddenDim, dim)
    layer.w2 = loadMatrix(blk + "ffn_down.weight", dim, hiddenDim)
    layer.w3 = loadMatrix(blk + "ffn_up.weight", hiddenDim, dim)
    if (config.isGemma) {
      layer.attnQNorm = loadNorm(blk + "attn_q_norm.weight")
      layer.attnKNorm = loadNorm(blk + "attn_k_norm.weight")
      layer.attnPostNorm = loadNorm(blk + "post_attention_norm.weight")
      layer.ffnPostNorm = loadNorm(blk + "post_ffw_norm.weight")
    }
    return layer
  }

  for (var l = 0; l < config.nLayers; l = l + 1) {
    w.layers.push(loadLayer(l))
  }

  w.rmsFinalWeight = loadNorm("output_norm.weight")
  // Llama 3.1 and 3.2: what divides every RoPE frequency
  w.ropeFactors = loadNorm("rope_freqs.weight")

  // Tied embeddings: the classifier is the embedding matrix itself
  w.wcls = tensors["output.weight"]
    ? loadMatrix("output.weight", config.vocabSize, dim)
    : w.tokenEmbedding

  return w
}

// RoPE frequencies of one head: 1 / theta^(2i / headSize), divided by the scale of
// the model and by its factors (null when it has none)
function ropeFrequencies(theta, headSize, scale, factors) {
  var ropeSize = headSize / 2
  var freqs = new Float32Array(ropeSize)
  for (var i = 0; i < ropeSize; i = i + 1) {
    freqs[i] =
      1.0 / Math.pow(theta, (i * 2) / headSize) / scale / (factors ? factors[i] : 1)
  }
  return freqs
}

// With onGpu, the buffers of the JavaScript pass stay null: only the tokenizer, the
// sampler and the sizes are used
function createRunState(p, onGpu) {
  var headSize = p.headDim
  var kvDim = p.nKvHeads * headSize
  var qDim = p.nHeads * headSize
  var maxDim = Math.max(p.dim, qDim)

  // RoPE frequencies (ropeSize floats); cos/sin filled per pass (fillRopeBuffers)
  var ropeSize = headSize / 2
  // With onGpu the factors arrive with the weights (gpuUploadNorm)
  var ropeFreqs = ropeFrequencies(
    p.ropeTheta,
    headSize,
    p.ropeScale,
    onGpu ? null : weights.ropeFactors
  )
  var ropeSwaFreqs = ropeFreqs
  if (p.isGemma) {
    ropeSwaFreqs = ropeFrequencies(p.ropeThetaSwa, headSize, 1, null)
  }

  var maxCols = Math.max(p.dim, qDim, p.hiddenDim)

  // generate() scratch: the largest of the hash table, the batch buffers and
  // the logits
  var hashBuckets = 256
  while (hashBuckets * 4 < p.vocabSize) {
    hashBuckets = hashBuckets << 1
  }
  var batchTokenBytes =
    (p.dim + maxDim + p.dim + qDim + kvDim + kvDim + p.hiddenDim + p.hiddenDim) * 4
  var hashBytes = (hashBuckets + p.vocabSize) * 4
  var scratchBytes = Math.max(
    hashBytes,
    maxCols * 32 + PREFILL_BATCH_SIZE * batchTokenBytes
  )
  if (onGpu) {
    // No batch buffers, and the logits come in whole lines of texels
    var logitsLine = GPU_LOGITS_WIDTH * 4
    scratchBytes = Math.max(
      hashBytes,
      Math.ceil(p.vocabSize / logitsLine) * logitsLine * 4
    )
  }
  // Bytes of it in the idle metadata (before the lengths of the tokens): all, or
  // up to a token of batchHb / batchHb2 / batchStageC, or none (WebGL: all or none)
  var hbBytes = p.hiddenDim * 8
  var room = idleBytes - p.vocabSize * (tokenizer.vocabMaxLen < 256 ? 1 : 2)
  var scratchCut = scratchBytes
  if (room < scratchBytes) {
    var hbStart = scratchBytes - PREFILL_BATCH_SIZE * hbBytes
    var hbTokens = Math.floor((room - hbStart) / hbBytes)
    scratchCut = hbStart + Math.min(PREFILL_BATCH_SIZE, hbTokens) * hbBytes
    if (onGpu || hbTokens < 1 || room < hashBytes) {
      scratchCut = 0
    }
  }

  // xb2 lives in hb and q, k, v in hb2 (never live with the FFN activations)
  var hbBuf = onGpu ? null : new Float32Array(Math.max(p.hiddenDim, 2 * p.dim))
  var hb2Buf = onGpu
    ? null
    : new Float32Array(Math.max(p.hiddenDim, qDim + kvDim + kvDim))

  var runState = {
    x: onGpu ? null : new Float32Array(p.dim),
    xb: onGpu ? null : new Float32Array(maxDim),
    xb2: onGpu ? null : new Float32Array(hbBuf.buffer, 0, p.dim),
    hb: hbBuf,
    hb2: hb2Buf,
    q: onGpu ? null : new Float32Array(hb2Buf.buffer, 0, qDim),
    k: onGpu ? null : new Float32Array(hb2Buf.buffer, qDim * 4, kvDim),
    v: onGpu ? null : new Float32Array(hb2Buf.buffer, (qDim + kvDim) * 4, kvDim),
    // Attention scores, nHeads x capacity (ensureKvCapacity)
    att: null,
    // Allocated on the first forward pass that needs it (ensureLogits)
    logits: null,
    // Float64 view over hb: staging of a dequantized embedding (embedToken)
    hb64: onGpu ? null : new Float64Array(hbBuf.buffer),
    // Sizes for lazy batch-buffer allocation (ensureBatchBuffers).
    _batchMaxDim: maxDim,
    _batchMatmulDeqCols: maxCols,
    _batchBuffersReady: false,
    scratchBytes: scratchBytes,
    scratchCut: scratchCut,
    // Q8_0 KV cache: chunks of positions, never copied (ensureKvCapacity), each
    // one [layer row][position][keys, values] with the global layers first
    kv: [],
    // First position of every chunk, and the capacity at the end
    kvStart: [0],
    // Bytes of the keys and values of a position in one layer
    kvPosBytes: (kvDim >> 4) * Q8_0_BLOCK_SIZE,
    // Layers that attend to every position
    kvGlobals: (p.nLayers / p.swaPattern) | 0,
    // Q8_0 quantized Q heads for attention scoring
    qQ8: onGpu ? null : new Int8Array((qDim >> 5) * Q8_0_BLOCK_SIZE),
    // RoPE scratch (fillRopeBuffers), [batchIdx * ropeSize + i], sized by
    // setRopeSlots(); non-Gemma: SwaAll === All
    ropeCosAll: null,
    ropeSinAll: null,
    ropeCosSwaAll: null,
    ropeSinSwaAll: null,
    ropeFreqs: ropeFreqs,
    ropeSwaFreqs: ropeSwaFreqs,
    ropeSize: ropeSize,
    // Cached constants to avoid recomputation in transformer
    headSize: headSize,
    kvDim: kvDim,
    qDim: qDim,
    kvMul: p.nHeads / p.nKvHeads,
    // Token of every cached position; generate() keeps the matching prefix
    kvTokens: new Int32Array(0),
    kvCount: 0,
    attnScale: 1.0 / Math.sqrt(headSize),
    embedScale: Math.sqrt(p.dim),
    // Cache config values to avoid property lookups in hot loops
    dim: p.dim,
    nHeads: p.nHeads,
    nKvHeads: p.nKvHeads,
    nLayers: p.nLayers,
    seqLen: p.seqLen,
    hiddenDim: p.hiddenDim,
    vocabSize: p.vocabSize,
    isGemma: p.isGemma,
    rmsNormEps: p.rmsNormEps,
    invDim: 1.0 / p.dim,
    invHeadSize: 1.0 / headSize,
    // SWA pattern for per-layer RoPE frequency selection
    swaPattern: p.swaPattern,
    // Buffers of the sampling: the best tokens (all of them when top-k is off)
    topKIndices: new Int32Array(
      topK > 0 ? Math.min(topK, p.vocabSize) : p.vocabSize
    ),
    topKValues: new Float32Array(
      topK > 0 ? Math.min(topK, p.vocabSize) : p.vocabSize
    ),
    // Batch buffers of the prefill (ensureBatchBuffers / freeBatchBuffers)
    batchX: null,
    batchXb: null,
    batchXb2: null,
    batchQ: null,
    batchK: null,
    batchV: null,
    batchHb: null,
    batchHb2: null,
    // Float64 staging views of the matmul inputs (ensureBatchBuffers)
    batchStageB: null,
    batchStageC: null,
  }
  if (!onGpu) {
    setRopeSlots(runState, 1)
  }
  return runState
}

// Allocate the logits buffer on the first forward pass that needs it (WebGL: the
// whole texture, a bit more than the vocabulary)
function ensureLogits(s) {
  if (s.logits === null) {
    s.logits = scratchView(
      Float32Array,
      0,
      gpu === null ? s.vocabSize : gpu.logits.width * gpu.logits.height * 4
    )
  }
}

// (Re)allocate the RoPE cos/sin scratch for `slots` positions per forward pass
function setRopeSlots(s, slots) {
  var n = slots * s.ropeSize
  s.ropeCosAll = new Float32Array(n)
  s.ropeSinAll = new Float32Array(n)
  if (s.isGemma) {
    s.ropeCosSwaAll = new Float32Array(n)
    s.ropeSinSwaAll = new Float32Array(n)
  } else {
    s.ropeCosSwaAll = s.ropeCosAll
    s.ropeSinSwaAll = s.ropeSinAll
  }
}

// ----------------------------------------------------------------------------
// Transformer forward pass

// View of len elements at the byte off of the generate() scratch
function scratchView(Ctor, off, len) {
  var cut = state.scratchCut
  if (off < cut) {
    return new Ctor(ggufData, idleOffset + off, len)
  }
  if (genScratch === null) {
    genScratch = new ArrayBuffer(state.scratchBytes - cut)
  }
  return new Ctor(genScratch, off - cut, len)
}

// n views of len elements, stride bytes apart from off (per-token buffers)
function tokenViews(Ctor, off, stride, len, n) {
  var views = new Array(n)
  for (var b = 0; b < n; b = b + 1) {
    views[b] = scratchView(Ctor, off + b * stride, len)
  }
  return views
}

// Allocate the prefill batch buffers (2.5 MB) on first prefill
function ensureBatchBuffers(s) {
  if (s._batchBuffersReady) {
    return
  }
  var n = PREFILL_BATCH_SIZE
  var dim = s.dim
  var maxDim = s._batchMaxDim
  var qDim = s.qDim
  var kvDim = s.kvDim
  var hiddenDim = s.hiddenDim
  var deqCols = s._batchMatmulDeqCols
  // Four dequantized weight rows, read by the batch kernel
  matmulDeqRows = tokenViews(Float64Array, 0, deqCols * 8, deqCols, 4)
  // One region per kind of buffer, tokens one after another; the regions idle
  // during a matmul hold the Float64 staging of its input: B over xb2/q/k/v
  // (w1, w3), C over hb and hb2 (QKV, wo, w2)
  var off = deqCols * 32
  s.batchX = tokenViews(Float32Array, off, dim * 4, dim, n)
  off = off + n * dim * 4
  s.batchXb = tokenViews(Float32Array, off, maxDim * 4, maxDim, n)
  off = off + n * maxDim * 4
  var offB = off
  s.batchXb2 = tokenViews(Float32Array, off, dim * 4, dim, n)
  off = off + n * dim * 4
  s.batchQ = tokenViews(Float32Array, off, qDim * 4, qDim, n)
  off = off + n * qDim * 4
  s.batchK = tokenViews(Float32Array, off, kvDim * 4, kvDim, n)
  off = off + n * kvDim * 4
  s.batchV = tokenViews(Float32Array, off, kvDim * 4, kvDim, n)
  off = off + n * kvDim * 4
  var offC = off
  s.batchHb = tokenViews(Float32Array, off, hiddenDim * 4, hiddenDim, n)
  off = off + n * hiddenDim * 4
  s.batchHb2 = tokenViews(Float32Array, off, hiddenDim * 4, hiddenDim, n)
  s.batchStageB = tokenViews(Float64Array, offB, maxDim * 8, maxDim, n)
  s.batchStageC = tokenViews(Float64Array, offC, hiddenDim * 8, hiddenDim, n)
  setRopeSlots(s, n)
  s._batchBuffersReady = true
}

// Release the prefill batch buffers once prefill is over
function freeBatchBuffers(s) {
  if (!s._batchBuffersReady) {
    return
  }
  s.batchX = null
  s.batchXb = null
  s.batchXb2 = null
  s.batchQ = null
  s.batchK = null
  s.batchV = null
  s.batchHb = null
  s.batchHb2 = null
  s.batchStageB = null
  s.batchStageC = null
  matmulDeqRows = null
  setRopeSlots(s, 1)
  s._batchBuffersReady = false
}

// Grow the KV cache with new chunks of up to 256 positions, zeroed and rounded
// up to 16 positions (64 in long chats): the positions written are not copied
function ensureKvCapacity(s, needed) {
  var cap = s.kvStart[s.kv.length]
  if (needed <= cap) {
    return
  }
  var step = needed > 64 ? 64 : 16
  var newCap = Math.min(Math.ceil(needed / step) * step, s.seqLen)
  // The chunks go last: if there is no memory for all, the ones that are ready can be
  // used, and these two have more room than needed
  var newTokens = new Int32Array(newCap)
  newTokens.set(s.kvTokens.subarray(0, newCap))
  // Scores of one position against every cached position (plain scratch)
  s.att = new Float32Array(s.nHeads * newCap)
  s.kvTokens = newTokens
  while (cap < newCap) {
    var size = Math.min(newCap - cap, 256)
    s.kv.push(new Int8Array(size * s.nLayers * s.kvPosBytes))
    cap = cap + size
    s.kvStart.push(cap)
  }
}

// Gemma: drop the sliding-window layers of the chunks that the window will not
// reach again, between the first message (a new chat can repeat it) and the last
// one (it can be edited or replied again). Returns the first position to compute:
// pos, or an earlier one when its window was dropped (another chat, or an old edit)
function trimKv(s, pos, tokens) {
  var turn = tokens[1]
  var first = tokens.indexOf(turn, 2)
  var last = tokens.lastIndexOf(turn, tokens.lastIndexOf(turn) - 1)
  var kv = s.kv
  var start = s.kvStart
  for (var c = kv.length - 1; c >= 0; c = c - 1) {
    var kept = (start[c + 1] - start[c]) * s.kvGlobals * s.kvPosBytes
    if (start[c + 1] > Math.min(pos, last) - config.swaWindow + 1) {
      if (kv[c].length === kept && start[c + 1] > pos - config.swaWindow + 1) {
        pos = Math.min(pos, start[c])
        kv.length = c
        start.length = c + 1
      }
    } else if (start[c] >= first && kv[c].length > kept) {
      kv[c] = new Int8Array(kv[c].subarray(0, kept))
    }
  }
  return pos
}

// Fill the RoPE cos/sin scratch for batchSize positions from startPos
function fillRopeBuffers(s, startPos, batchSize) {
  var ropeSize = s.ropeSize
  var freqs = s.ropeFreqs
  var cos = s.ropeCosAll
  var sin = s.ropeSinAll
  for (var b = 0; b < batchSize; b = b + 1) {
    var pos = startPos + b
    var base = b * ropeSize
    for (var i = 0; i < ropeSize; i = i + 1) {
      var v = pos * freqs[i]
      cos[base + i] = Math.cos(v)
      sin[base + i] = Math.sin(v)
    }
  }
  if (s.ropeCosSwaAll !== cos) {
    var swaFreqs = s.ropeSwaFreqs
    var swaCos = s.ropeCosSwaAll
    var swaSin = s.ropeSinSwaAll
    for (var b = 0; b < batchSize; b = b + 1) {
      var pos = startPos + b
      var base = b * ropeSize
      for (var i = 0; i < ropeSize; i = i + 1) {
        var v = pos * swaFreqs[i]
        swaCos[base + i] = Math.cos(v)
        swaSin[base + i] = Math.sin(v)
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Per-token element loops (small functions keep the transformer code small)

// SwiGLU gate: hb = silu(hb) * hb2 with silu(x) = 0.5 * x * (1 + tanh(x / 2))
function siluGate(hbArr, hb2Arr, n) {
  for (var i = 0; i < n; i = i + 1) {
    var val = hbArr[i]
    hbArr[i] = 0.5 * val * (1.0 + fastTanh(0.5 * val)) * hb2Arr[i]
  }
}
// GeGLU gate: hb = gelu(hb) * hb2 (tanh approximation)
function geluGate(hbArr, hb2Arr, n) {
  var GELU_A = 0.7978845608
  var GELU_B = 0.035677408137
  for (var i = 0; i < n; i = i + 1) {
    var xv = hbArr[i]
    hbArr[i] =
      0.5 * xv * (1.0 + fastTanh(xv * (GELU_A + GELU_B * xv * xv))) * hb2Arr[i]
  }
}
// Leave the heads of one layer and position ready for attendQ8, as Q8_0: K and V in
// the KV cache and Q, with the attention scale folded in, in qQ8. K and Q go first
// through their QK norm, if any, and RoPE (Gemma pairs the halves of a head, Llama
// its neighbours)
function storeHeads(s, l, pos, ropeBase, arr, norm, isQ, isV) {
  var headSize = s.headSize
  var count = isQ ? s.qDim : s.kvDim
  var isSwaLayer = (l + 1) % s.swaPattern !== 0
  if (!isV) {
    var half = headSize >> 1
    var ropeCos = isSwaLayer ? s.ropeCosSwaAll : s.ropeCosAll
    var ropeSin = isSwaLayer ? s.ropeSinSwaAll : s.ropeSinAll
    var scale = isQ ? s.attnScale : 1.0
    var step = s.isGemma ? 1 : 2
    var gap = s.isGemma ? half : 1
    for (var idx = 0; idx < count; idx = idx + headSize) {
      if (norm) {
        rmsnorm(arr, arr, idx, norm, headSize, s.rmsNormEps, s.invHeadSize)
      }
      for (var i = 0; i < half; i = i + 1) {
        var fcr = ropeCos[ropeBase + i]
        var fci = ropeSin[ropeBase + i]
        var a = idx + i * step
        var v0 = arr[a]
        var v1 = arr[a + gap]
        arr[a] = (v0 * fcr - v1 * fci) * scale
        arr[a + gap] = (v0 * fci + v1 * fcr) * scale
      }
    }
  }
  var dst = s.qQ8
  var off = 0
  if (!isQ) {
    var c = s.kv.length - 1
    while (s.kvStart[c] > pos) {
      c = c - 1
    }
    dst = s.kv[c]
    off = kvBase(s, c, l) + pos * s.kvPosBytes + (isV ? s.kvPosBytes >> 1 : 0)
  }
  quantizeToQ8_0Cache(arr, 0, dst, off, count)
}

// Offset in chunk c of a layer (the global ones go first), minus the positions
// before the chunk
function kvBase(s, c, l) {
  var row = (l / s.swaPattern) | 0
  if ((l + 1) % s.swaPattern !== 0) {
    row = s.nLayers - 1 - l + row
  }
  var start = s.kvStart[c]
  return (row * (s.kvStart[c + 1] - start) - start) * s.kvPosBytes
}

// GQA attention with Q8 scoring for one layer and position: the Q heads against
// the cache, softmax over the window (every position in the global layers),
// values into xbArr
function attendQ8(s, l, pos, xbArr) {
  var nHeads = s.nHeads
  var kvMul = s.kvMul
  var headSize = s.headSize
  var posBytes = s.kvPosBytes
  var valueOff = posBytes >> 1
  var headBytes = valueOff / s.nKvHeads
  var blocks = headSize >> 5
  var kv = s.kv
  var kvStart = s.kvStart
  var qQ8 = s.qQ8
  var attStride = s.kvTokens.length
  var sAtt = s.att
  var qDim = s.qDim
  for (var i = 0; i < qDim; i = i + 1) {
    xbArr[i] = 0
  }
  var startT =
    (l + 1) % s.swaPattern !== 0 ? Math.max(0, pos - config.swaWindow + 1) : 0

  // Score all Q heads against the K of every position, chunk by chunk
  for (var c = 0; kvStart[c] <= pos; c = c + 1) {
    var chunk = kv[c]
    var base = kvBase(s, c, l)
    var end = Math.min(pos + 1, kvStart[c + 1])
    for (var t = Math.max(startT, kvStart[c]); t < end; t = t + 1) {
      for (var h = 0; h < nHeads; h = h + 1) {
        var ao = (h * headBytes) | 0
        var bo = (base + t * posBytes + ((h / kvMul) | 0) * headBytes) | 0
        var sum = 0.0
        for (var i = 0; i < blocks; i = i + 1) {
          var da = fp16Table[(qQ8[ao] & 0xff) | ((qQ8[ao + 1] & 0xff) << 8)]
          var db = fp16Table[(chunk[bo] & 0xff) | ((chunk[bo + 1] & 0xff) << 8)]
          // Exact integer dot product of the 32 int8 pairs
          var isum = 0
          for (var k = 2; k < 34; k = k + 1) {
            isum = (isum + qQ8[(ao + k) | 0] * chunk[(bo + k) | 0]) | 0
          }
          sum = sum + da * db * isum
          ao = (ao + 34) | 0
          bo = (bo + 34) | 0
        }
        sAtt[h * attStride + t] = sum
      }
    }
  }

  // Softmax per Q head
  for (var h = 0; h < nHeads; h = h + 1) {
    var softmaxStart = h * attStride + startT
    var softmaxEnd = h * attStride + pos
    var maxVal = sAtt[softmaxStart]
    for (var i = softmaxStart + 1; i <= softmaxEnd; i = i + 1) {
      if (sAtt[i] > maxVal) {
        maxVal = sAtt[i]
      }
    }
    var expSum = 0.0
    for (var i = softmaxStart; i <= softmaxEnd; i = i + 1) {
      var e = Math.exp(sAtt[i] - maxVal)
      sAtt[i] = e
      expSum = expSum + e
    }
    var invSum = 1.0 / expSum
    for (var i = softmaxStart; i <= softmaxEnd; i = i + 1) {
      sAtt[i] = sAtt[i] * invSum
    }
  }

  // Value accumulation
  for (var c = 0; kvStart[c] <= pos; c = c + 1) {
    var chunk = kv[c]
    var base = kvBase(s, c, l) + valueOff
    var end = Math.min(pos + 1, kvStart[c + 1])
    for (var t = Math.max(startT, kvStart[c]); t < end; t = t + 1) {
      for (var h = 0; h < nHeads; h = h + 1) {
        var weight = sAtt[h * attStride + t]
        // Skip near-zero attention weights
        if (weight < 1e-8) {
          continue
        }
        var bo = base + t * posBytes + ((h / kvMul) | 0) * headBytes
        for (var ob = h * headSize; ob < (h + 1) * headSize; ob = ob + 32) {
          var scale =
            fp16Table[(chunk[bo] & 0xff) | ((chunk[bo + 1] & 0xff) << 8)] * weight
          bo = bo + 2
          for (var k = 0; k < 32; k = k + 1) {
            var o = (ob + k) | 0
            xbArr[o] = xbArr[o] + chunk[(bo + k) | 0] * scale
          }
          bo = bo + 32
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Forward passes: one token and prefill batch

// Gemma final logit soft-capping
function softcapLogits(logits, n, cap) {
  for (var i = 0; i < n; i = i + 1) {
    logits[i] = cap * fastTanh(logits[i] / cap)
  }
}

// Transformer forward pass, Llama and Gemma (Gemma adds QK norms, NEOX RoPE,
// sliding window, GELU, post-norms). transformer: one token at pos, single-
// token kernels, final norm and logits
function transformer(token, pos, computeLogits) {
  var w = weights
  var s = state
  ensureKvCapacity(s, pos + 1)
  var isGemma = s.isGemma
  var dim = s.dim
  var hiddenDim = s.hiddenDim
  var eps = s.rmsNormEps
  // Llama norms keep their 1e-5
  var normEps = isGemma ? eps : 1e-5
  var nLayers = s.nLayers
  var invDim = s.invDim

  var xArr = s.x
  var xbArr = s.xb
  var xb2Arr = s.xb2
  var qArr = s.q
  var kArr = s.k
  var vArr = s.v
  var hbArr = s.hb
  var hb2Arr = s.hb2

  // Embedding (Gemma: scaling fused into the first rmsnorm)
  embedToken(xArr, token)

  // Fill the RoPE scratch buffers for this position (slot 0)
  fillRopeBuffers(s, pos, 1)

  for (var l = 0; l < nLayers; l = l + 1) {
    var lw = w.layers[l]

    if (isGemma && l === 0) {
      // First layer: fused embed scale + rmsnorm
      rmsnormGemmaFusedScale(
        xbArr,
        xArr,
        lw.rmsAttWeight,
        dim,
        eps,
        invDim,
        s.embedScale
      )
    } else {
      rmsnorm(xbArr, xArr, 0, lw.rmsAttWeight, dim, normEps, invDim)
    }

    // QKV matmuls
    matmul(qArr, xbArr, lw.wq)
    matmul(kArr, xbArr, lw.wk)
    matmul(vArr, xbArr, lw.wv)

    storeHeads(s, l, pos, 0, kArr, lw.attnKNorm, false, false)
    storeHeads(s, l, pos, 0, vArr, null, false, true)
    storeHeads(s, l, pos, 0, qArr, lw.attnQNorm, true, false)
    attendQ8(s, l, pos, xbArr)

    // Attention output
    matmul(xb2Arr, xbArr, lw.wo)
    if (lw.attnPostNorm) {
      rmsnorm(xb2Arr, xb2Arr, 0, lw.attnPostNorm, dim, eps, invDim)
    }
    accum(xArr, xb2Arr, dim)

    // FFN
    rmsnorm(xbArr, xArr, 0, lw.rmsFfnWeight, dim, normEps, invDim)
    matmul(hbArr, xbArr, lw.w1)
    matmul(hb2Arr, xbArr, lw.w3)
    if (isGemma) {
      geluGate(hbArr, hb2Arr, hiddenDim)
    } else {
      siluGate(hbArr, hb2Arr, hiddenDim)
    }
    matmul(xbArr, hbArr, lw.w2)
    if (lw.ffnPostNorm) {
      rmsnorm(xbArr, xbArr, 0, lw.ffnPostNorm, dim, eps, invDim)
    }
    accum(xArr, xbArr, dim)
  }

  // Final norm
  rmsnorm(xArr, xArr, 0, w.rmsFinalWeight, dim, normEps, invDim)

  // Classifier into logits
  if (computeLogits !== false) {
    ensureLogits(s)
    matmul(s.logits, xArr, w.wcls)
    if (isGemma && config.finalLogitSoftcapping > 0) {
      softcapLogits(s.logits, s.vocabSize, config.finalLogitSoftcapping)
    }
  }

  // Note which token this pass left in the KV cache
  s.kvTokens[pos] = token
  s.kvCount = pos + 1
}

// transformerPrefill: tokens allTokens[startPos .. startPos + n - 1] in one
// batch; every matrix is read once, only the KV cache is produced
function transformerPrefill(allTokens, startPos, n) {
  var w = weights
  var s = state
  ensureBatchBuffers(s)
  var isGemma = s.isGemma
  var dim = s.dim
  var hiddenDim = s.hiddenDim
  var eps = s.rmsNormEps
  // Llama norms keep their 1e-5
  var normEps = isGemma ? eps : 1e-5
  var nLayers = s.nLayers
  var invDim = s.invDim

  // One buffer of each kind per token
  var bX = s.batchX
  var bXb = s.batchXb
  var bXb2 = s.batchXb2
  var bQ = s.batchQ
  var bK = s.batchK
  var bV = s.batchV
  var bHb = s.batchHb
  var bHb2 = s.batchHb2
  // Float64 staging views: C for QKV, wo and w2, B for w1 and w3
  var stB = s.batchStageB
  var stC = s.batchStageC

  // Embedding (Gemma: scaling fused into the first rmsnorm)
  for (var b = 0; b < n; b = b + 1) {
    embedToken(bX[b], allTokens[startPos + b])
  }

  // Fill the RoPE scratch buffers for the positions of this pass
  fillRopeBuffers(s, startPos, n)

  for (var l = 0; l < nLayers; l = l + 1) {
    var lw = w.layers[l]
    // The last layer only has to leave K and V in the cache
    var kvOnly = l === nLayers - 1

    for (var b = 0; b < n; b = b + 1) {
      if (isGemma && l === 0) {
        // First layer: fused embed scale + rmsnorm
        rmsnormGemmaFusedScale(
          bXb[b],
          bX[b],
          lw.rmsAttWeight,
          dim,
          eps,
          invDim,
          s.embedScale
        )
      } else {
        rmsnorm(bXb[b], bX[b], 0, lw.rmsAttWeight, dim, normEps, invDim)
      }
    }

    // QKV matmuls; the first one fills the staging
    if (!kvOnly) {
      matmulBatch(bQ, bXb, stC, true, lw.wq, n)
    }
    matmulBatch(bK, bXb, stC, kvOnly, lw.wk, n)
    matmulBatch(bV, bXb, stC, false, lw.wv, n)

    for (var b = 0; b < n; b = b + 1) {
      var pos = startPos + b
      var ropeBase = b * s.ropeSize
      storeHeads(s, l, pos, ropeBase, bK[b], lw.attnKNorm, false, false)
      storeHeads(s, l, pos, ropeBase, bV[b], null, false, true)
      if (!kvOnly) {
        storeHeads(s, l, pos, ropeBase, bQ[b], lw.attnQNorm, true, false)
        attendQ8(s, l, pos, bXb[b])
      }
    }

    if (kvOnly) {
      break
    }

    // Attention output
    matmulBatch(bXb2, bXb, stC, true, lw.wo, n)
    for (var b = 0; b < n; b = b + 1) {
      if (lw.attnPostNorm) {
        rmsnorm(bXb2[b], bXb2[b], 0, lw.attnPostNorm, dim, eps, invDim)
      }
      accum(bX[b], bXb2[b], dim)
    }

    // FFN
    for (var b = 0; b < n; b = b + 1) {
      rmsnorm(bXb[b], bX[b], 0, lw.rmsFfnWeight, dim, normEps, invDim)
    }
    matmulBatch(bHb, bXb, stB, true, lw.w1, n)
    matmulBatch(bHb2, bXb, stB, false, lw.w3, n)
    for (var b = 0; b < n; b = b + 1) {
      if (isGemma) {
        geluGate(bHb[b], bHb2[b], hiddenDim)
      } else {
        siluGate(bHb[b], bHb2[b], hiddenDim)
      }
    }
    // hb is consumed by its staging (w2 is its only reader)
    matmulBatch(bXb, bHb, stC, true, lw.w2, n)
    for (var b = 0; b < n; b = b + 1) {
      if (lw.ffnPostNorm) {
        rmsnorm(bXb[b], bXb[b], 0, lw.ffnPostNorm, dim, eps, invDim)
      }
      accum(bX[b], bXb[b], dim)
    }
  }

  // Note which tokens this pass left in the KV cache
  for (var b = 0; b < n; b = b + 1) {
    s.kvTokens[startPos + b] = allTokens[startPos + b]
  }
  s.kvCount = startPos + n
}

// Dequantize one token's embedding row into dst, through the idle hb as Float64
function embedToken(dst, token) {
  var emb = weights.tokenEmbedding
  var cols = emb.cols
  var stage = state.hb64
  dequantizeRow(emb.view, emb.base + token * emb.rowWords, stage, 0, cols)
  for (var j = 0; j < cols; j = j + 1) {
    dst[j] = stage[j]
  }
}

// ----------------------------------------------------------------------------
// Sampling

function sampleArgmax(logits, n) {
  var maxI = 0
  var maxP = logits[0]
  for (var i = 1; i < n; i = i + 1) {
    if (logits[i] > maxP) {
      maxI = i
      maxP = logits[i]
    }
  }
  return maxI
}

// x as a 32-bit float: top-p and min-p round like llama.cpp (Math.fround is not ES5)
function toFloat32(x) {
  convFloat[0] = x
  return convFloat[0]
}

// Put value i of a heap of n values (the lowest one first) in its place
function siftDown(vals, ids, n, i) {
  var val = vals[i]
  var id = ids[i]
  var c = 2 * i + 1
  while (c < n) {
    if (c + 1 < n && vals[c + 1] < vals[c]) {
      c = c + 1
    }
    if (vals[c] >= val) {
      break
    }
    vals[i] = vals[c]
    ids[i] = ids[c]
    i = c
    c = 2 * i + 1
  }
  vals[i] = val
  ids[i] = id
}

// Leave the k highest logits in vals, and their tokens in ids, the highest one first
function selectTop(logits, vocabSize, k, vals, ids) {
  for (var i = 0; i < k; i = i + 1) {
    vals[i] = logits[i]
    ids[i] = i
  }
  for (var i = (k >> 1) - 1; i >= 0; i = i - 1) {
    siftDown(vals, ids, k, i)
  }
  var i = k
  while (i < vocabSize) {
    var min = vals[0]
    while (i < vocabSize && !(logits[i] > min)) {
      i = i + 1
    }
    if (i < vocabSize) {
      vals[0] = logits[i]
      ids[0] = i
      siftDown(vals, ids, k, 0)
      i = i + 1
    }
  }
  // The lowest one goes to the end, and the heap gets one value shorter
  for (var i = k - 1; i > 0; i = i - 1) {
    var val = vals[i]
    var id = ids[i]
    vals[i] = vals[0]
    ids[i] = ids[0]
    vals[0] = val
    ids[0] = id
    siftDown(vals, ids, i, 0)
  }
}

// How many of the k sorted logits are left after top-p and min-p, which go before
// the temperature. sum: the one of the probabilities (the best one is 1)
function cutTopPMinP(vals, k, sum) {
  var maxV = vals[0]
  var n = k
  // Top-P: keep the first tokens that together reach it
  if (topP < 1.0) {
    var total = 0.0
    n = 0
    while (n < k && (n === 0 || total < topP)) {
      var p = toFloat32(Math.exp(toFloat32(vals[n] - maxV)))
      total = toFloat32(total + toFloat32(p / sum))
      n = n + 1
    }
  }
  // Min-P: drop the tokens whose probability is under minP times the best one
  if (minP > 0) {
    var minLogit = toFloat32(maxV + toFloat32(Math.log(minP)))
    while (n > 1 && vals[n - 1] < minLogit) {
      n = n - 1
    }
  }
  return n
}

function sample(logits, temp) {
  if (temp <= 0.0) {
    return sampleArgmax(logits, config.vocabSize)
  }

  var vocabSize = config.vocabSize
  var topKIdx = state.topKIndices
  var topKVal = state.topKValues
  // A top-k of 0 or less is no limit: the best 256 are nearly always enough for
  // top-p and min-p, and the whole vocabulary is only sorted when they are not
  var limit = topK > 0 && topK < vocabSize ? topK : vocabSize
  var k = topK > 0 ? limit : Math.min(256, limit)
  selectTop(logits, vocabSize, k, topKVal, topKIdx)
  var maxV = topKVal[0]
  var sum = 0.0
  if (topP < 1.0) {
    var values = topK > 0 ? topKVal : logits
    for (var i = 0; i < limit; i = i + 1) {
      sum = toFloat32(sum + toFloat32(Math.exp(toFloat32(values[i] - maxV))))
    }
  }
  var n = cutTopPMinP(topKVal, k, sum)
  if (n === k && k < limit) {
    selectTop(logits, vocabSize, limit, topKVal, topKIdx)
    n = cutTopPMinP(topKVal, limit, sum)
  }

  // Temperature, over the tokens that are left
  sum = 0.0
  for (var i = 0; i < n; i = i + 1) {
    topKVal[i] = Math.exp((topKVal[i] - maxV) / temp)
    sum = sum + topKVal[i]
  }

  // Sample from the filtered distribution
  var r = Math.random() * sum
  var cdf = 0.0
  for (var i = 0; i < n; i = i + 1) {
    cdf = cdf + topKVal[i]
    if (r < cdf) {
      return topKIdx[i]
    }
  }
  return topKIdx[n - 1]
}

// ----------------------------------------------------------------------------
// Tokenizer

// Vocab strings stay in the GGUF buffer; offset of token i: its checkpoint plus
// the lengths of the tokens before it in the bucket
function vocabOffsetOf(i) {
  var bucket = i >> 8
  var base = tokenizer.vocabSparseCum[bucket]
  var lengths = tokenizer.vocabLengths
  var bucketStart = bucket << 8
  for (var k = bucketStart; k < i; k = k + 1) {
    base = base + lengths[k] + 8
  }
  return base
}

function vocabString(i) {
  if (i >= tokenizer.vocabSize) {
    return ""
  }
  var off = vocabOffsetOf(i)
  return decodeUTF8(ggufUint8.subarray(off, off + tokenizer.vocabLengths[i]))
}

// Tokenizer lookup: chained hash table over the token bytes, built on the first
// bpeEncode() of a generate() call and released after the prompt (head[hash &
// mask] = highest id of the chain, next[id] = the next lower one, -1 ends)
var vocabHashHead = null
var vocabHashNext = null

// Encode a JS string to UTF-8 bytes (buffer bound: 3 bytes per code unit)
function encodeStringToUTF8(str) {
  var len = str.length
  var bytes = new Uint8Array(len * 3 + 1)
  var bi = 0
  for (var i = 0; i < len; i = i + 1) {
    var c = str.charCodeAt(i)
    // Surrogate pair: one code point
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < len) {
      var low = str.charCodeAt(i + 1)
      if (low >= 0xdc00 && low <= 0xdfff) {
        c = 0x10000 + ((c - 0xd800) << 10) + (low - 0xdc00)
        i = i + 1
      }
    }
    if (c >= 0xd800 && c <= 0xdfff) {
      // Half a pair is not a character
      c = 0xfffd
    }
    if (c < 0x80) {
      bytes[bi] = c
      bi = bi + 1
    } else if (c < 0x800) {
      bytes[bi] = 0xc0 | (c >> 6)
      bytes[bi + 1] = 0x80 | (c & 0x3f)
      bi = bi + 2
    } else if (c < 0x10000) {
      bytes[bi] = 0xe0 | (c >> 12)
      bytes[bi + 1] = 0x80 | ((c >> 6) & 0x3f)
      bytes[bi + 2] = 0x80 | (c & 0x3f)
      bi = bi + 3
    } else {
      bytes[bi] = 0xf0 | (c >> 18)
      bytes[bi + 1] = 0x80 | ((c >> 12) & 0x3f)
      bytes[bi + 2] = 0x80 | ((c >> 6) & 0x3f)
      bytes[bi + 3] = 0x80 | (c & 0x3f)
      bi = bi + 4
    }
  }
  return bytes.subarray(0, bi)
}

function buildVocabHash() {
  if (vocabHashHead) {
    return
  }
  var vocabLen = tokenizer.vocabSize
  var lengths = tokenizer.vocabLengths
  var sparseCum = tokenizer.vocabSparseCum
  var u8 = ggufUint8
  // Power-of-two bucket count, about 4 tokens per chain
  var buckets = 256
  while (buckets * 4 < vocabLen) {
    buckets = buckets << 1
  }
  var mask = buckets - 1
  var head = scratchView(Int32Array, 0, buckets)
  var next = scratchView(Int32Array, buckets * 4, vocabLen)
  for (var b = 0; b < buckets; b = b + 1) {
    head[b] = -1
  }
  // Byte offset of token i, re-anchored at every checkpoint
  var off = 0
  for (var i = 0; i < vocabLen; i = i + 1) {
    if ((i & 255) === 0) {
      off = sparseCum[i >> 8]
    }
    var li = lengths[i]
    if (li > 0) {
      var h = 0
      for (var k = 0; k < li; k = k + 1) {
        h = ((h << 5) - h + u8[off + k]) | 0
      }
      next[i] = head[h & mask]
      head[h & mask] = i
    }
    off = off + li + 8
  }
  vocabHashHead = head
  vocabHashNext = next
}

// First use of the vocabulary: per-token byte lengths, one offset checkpoint
// every 256 tokens, the tokens that end a reply
function ensureVocabTables() {
  var t = tokenizer
  if (t.vocabLengths !== null) {
    return
  }
  var n = t.vocabSize
  var Lengths = t.vocabMaxLen < 256 ? Uint8Array : Uint16Array
  // At the end of the idle metadata, or apart when the scratch isn't there
  var lengths =
    state.scratchCut > 0
      ? new Lengths(
          ggufData,
          (idleOffset + idleBytes - n * Lengths.BYTES_PER_ELEMENT) & ~1,
          n
        )
      : new Lengths(n)
  var sparseCum = new Uint32Array(((n - 1) >> 8) + 1)
  var dv = dataView
  var p = t.vocabOffset
  for (var i = 0; i < n; i = i + 1) {
    var slen = dv.getUint32(p, true)
    p = p + 8
    if ((i & 255) === 0) {
      // Checkpoint: where the bytes of token i start
      sparseCum[i >> 8] = p
    }
    lengths[i] = slen
    p = p + slen
  }
  t.vocabLengths = lengths
  t.vocabSparseCum = sparseCum
  t.endTokens = [
    t.eosToken,
    findSpecialToken(config.isGemma ? "<end_of_turn>" : "<|eot_id|>"),
    findSpecialToken(config.isGemma ? "<eos>" : "<|end_of_text|>"),
    findSpecialToken(config.isGemma ? "</s>" : "<|eom_id|>"),
  ]
}

// Id of a special token given its text (linear scan, cached per text)
function findSpecialToken(tokenStr) {
  var cache = tokenizer.specialTokens
  if (cache[tokenStr] !== undefined) {
    return cache[tokenStr]
  }
  var target = encodeStringToUTF8(tokenStr)
  var tLen = target.length
  var u8 = ggufUint8
  var dv = dataView
  var n = tokenizer.vocabSize
  var p = tokenizer.vocabOffset
  var id = -1
  for (var i = 0; i < n && id < 0; i = i + 1) {
    var li = dv.getUint32(p, true)
    p = p + 8
    if (li === tLen) {
      var k = 0
      while (k < tLen && u8[p + k] === target[k]) {
        k = k + 1
      }
      if (k === tLen) {
        id = i
      }
    }
    p = p + li
  }
  cache[tokenStr] = id
  return id
}

// Special tokens (turns, headers, unused ones): they are not part of the text of a reply
function isSpecialToken(id) {
  if (!config.isGemma) {
    return id >= 128000
  }
  // 5 is [multimodal]
  return (id <= 106 && id !== 5) || id >= 255999
}

// OpenAI's bytes_to_unicode() and its inverse, built on first use (Llama)
var tiktokenByteToUnicode = null
var tiktokenUnicodeToByte = null
// Bytes of the last Llama token returned by tokenToBytes
var tokenToBytesBuffer = new Uint8Array(256)

function buildTiktokenMaps() {
  if (tiktokenByteToUnicode) {
    return
  }
  tiktokenByteToUnicode = {}
  tiktokenUnicodeToByte = {}
  var n = 0
  for (var b = 0; b < 256; b = b + 1) {
    var code = b
    // ! to ~, ¡ to ¬ and ® to ÿ map to themselves, the others to 256, 257...
    if (b < 33 || (b > 126 && b < 161) || b === 173) {
      code = 256 + n
      n = n + 1
    }
    tiktokenByteToUnicode[b] = code
    tiktokenUnicodeToByte[code] = b
  }
}

function textToTiktoken(text) {
  buildTiktokenMaps()
  var bytes = encodeStringToUTF8(text)
  var parts = []
  for (var i = 0; i < bytes.length; i = i + 1) {
    parts.push(String.fromCharCode(tiktokenByteToUnicode[bytes[i]]))
  }
  return parts.join("")
}

function tokenToBytes(token) {
  var piece = vocabString(token)

  // Handle <0xNN> byte tokens
  if (piece.length === 6 && piece.substring(0, 3) === "<0x") {
    return new Uint8Array([parseInt(piece.substring(3, 5), 16)])
  }

  // Gemma (SentencePiece): the text of the token, with \u2581 as the space
  if (config.isGemma) {
    return encodeStringToUTF8(piece.replace(/\u2581/g, " "))
  }

  buildTiktokenMaps()
  var buf = tokenToBytesBuffer
  var len = 0
  var i = 0
  while (i < piece.length) {
    var start = i
    while (
      i < piece.length &&
      tiktokenUnicodeToByte[piece.charCodeAt(i)] === undefined
    ) {
      i = i + 1
    }
    if (i > start) {
      // Characters out of the map: their UTF-8 bytes
      var raw = encodeStringToUTF8(piece.substring(start, i))
      for (var k = 0; k < raw.length; k = k + 1) {
        buf[len] = raw[k]
        len = len + 1
      }
    } else {
      buf[len] = tiktokenUnicodeToByte[piece.charCodeAt(i)]
      len = len + 1
      i = i + 1
    }
  }
  return buf.subarray(0, len)
}

// Text is split in words before the tokens are searched. Letters and digits of the
// Llama rule: ES5 has no \p{L} and \p{N}. In base 36, how far every range starts from
// the end of the previous one, and how long it is
var TOKEN_LETTERS =
  "1t p 7 p 1c 0 b 0 5 0 6 m 2 u 2 cp 5 b f 4 8 0 2 0 3m 4 2 7 2 0 7 0 2 31 2 3u " +
  "9 5r 7 14 20 y 1a 16 10 1 2 2q 2 0 g 1 8 1 b 2 3 0 h 0 2 t u 2g c 0 p w a 1 5 " +
  "0 6 l 5 0 a 0 4 0 o o 8 13 2 5 i 15 1n 1h 4 0 j 0 8 9 g f 5 1g 4 0 h 0 e 5 f 1" +
  " b 0 9 1g w 5 k 2 h 1g 4 0 j h o 0 c 1g 4 0 v 5 g 0 i 1i n 0 1h 1g 4 0 r 9 v 0" +
  " 5 1g 4 0 w 4 g 1 i 1i 3 0 h 0 6 2 9 2 p 5 6 1t 1n 1b 2 1 d 6 1n 1b 2 1 a 9 m " +
  "10 1s 18 s 4 38 16 l 0 h 5 5 3 4 0 4 1 8 2 5 c d 0 i 2i 2 gu 12 f h 2l 4 h7 3 " +
  "g 2 p 6 22 7 w e i f h f g g 1f 10 0 5 0 1w 2s 3 x 2 38 1e 3d 1j m a 1g 2b 0 2" +
  "m 1a i 7 1j t e 1 b 17 r z 16 2 b z 3 1r 16 3 2 5 2 1 4 5h 1t cc 2 0 4 a 4 b 5" +
  " c 6 a 39 0 e 0 h c 2u 0 5 0 3 9 2 0 4 4 7 0 2 0 2 0 2 3 2 a 3 3 6 4 5 0 1h 1 " +
  "22k 6c 7 3 4 1 d 33 h 2m 29 0 d2 1 17 4 6 1 5 2d 7 2 2 2h 2 42 i v 1d f e9 533" +
  " 1t h3g 1w 19 3 7g 4 f b 1w h u 3 1x 1e 8 3 2u 3 3a 2 2 2 3 2 m u 1f f 1d 1r 5" +
  " 4 0 2 1 c r b m q s 8 1a t 0 h 4 2 9 b 1a o 2 2 7 l m 4 0 4 1d 2 0 4 1 3 4 3 " +
  "0 2 r 3 a 8 2 d 2h 2 d 7 36 u 8or 6it f1 2 9 2 3r y a2 j 3b 15 b 39 3w 11 p 7 " +
  "p c 3a" +
  " 10 6y au 28 1c v e j 2 7 7 11 b t 3 1b 1d 4d j 4z d kl b m a u 1u l b l b p 1" +
  "z 1j 7 1 1t 0 g 11 17 s 4 s 10 7 2 r s 1h b l b i e h 33 6q e z 9p 15 7 1 27 s" +
  " b u 17 h 1b k s m d 1g 1m 1 3 0 e 18 x o r z u 0 3 17 4 0 d 1b f 3 m 0 2 0 10" +
  " 17 k 1 1s 14 8 1a 13 1g 4 0 j 0 d 4 4f 1g j 3 l 28 l 1 2 0 55 1a 16 3 11 1b l" +
  " 0 1o 16 e 0 20 q 12 6j 39 1r w 1c g 0 2 0 2n 1c h 0 2 0 t 0 b 13 8 0 m 0 c 19" +
  " k 0 j 20 7c 1a i 0 1e t 35 1c m 0 q 15 f 0 94 i g 0 2 1b 3h 0 28 pl 6f 29c g " +
  "tr i 5 33u 7ku i 26 i t j 1b h 3 w m4 3l 22 6 0 1v 26 2 0 t f4p 4mf jk 2 o 2 u" +
  " 2 o 2 u 2 o 2 u 2 o 2 u 2 o 2 7 1f9 16 7a 1p 43 18 b 6 h 0 8y t j 17 dh r l1 " +
  "6c 1o 1v 8 0 xh 57 3et 1lm7"
var TOKEN_DIGITS =
  "1c 9 3d 1 6 0 3 2 142 9 3r 9 5j 9 bh 9 3b 9 5 5 31 9 3b 9 3b 9 3 5 33 c 38 9 9" +
  " 6 2w 9 2x 6 8 i 32 9 2p 9 3b 9 1z j 7h 9 1z 9 k0 j oi 2 6o p n 9 8d 9 3l a 4m" +
  " p 53 9 2f 9 3r 9 7 9 t3 0 4 5 7 9 5j 1e 3 4 k7 1n 27 l hj t 12i 0 lm 0 q 8 f " +
  "2 9k 3 3v 9 v 7 2 e x 9 14 e msh 9 59 9 8x 5 4b 9 13 9 5j 9 n 9 2f 9 bb 9 gev " +
  "9" +
  " dq 18 d 1k i 1 9i q 11 3 u 0 9 0 3r 4 5n 9 q7 7 q 6 14 8 24 4 n 5 4h 1 3 1r 1" +
  "t 8 1h 1 v 2 24 4 2x 7 p 7 16 6 97 5 1d 9a 4f 9 17 3 35 6 3r t 3l 9 1p 9 41 9 " +
  "8 j 70 9 9j 9 3b 9 af 9 2v 9 2v b bp i 2m 9 l3 s 6c 9 1z 9 br 9 2v k to 32 dte" +
  " 9 2f 9 3r h m7 m jsa 1f 31 o uu 1d 1tt 9 br 9 dz 9 r2 8 3l 9 m0 1m 2 2 2 3g 2" +
  " e qr c 25g 9"
var LLAMA_WORDS =
  /'(?:[sdmt]|re|ve|ll)|(?:[\ud800-\udbff][\udc00-\udfff]|[^\r\na-z0-9])?[a-z]+|(?:[0-9][\udc00-\udfff]?){1,3}| ?[^\sa-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gi

// Start and end of every range, one after the other
function tokenRanges(text) {
  var numbers = text.split(" ")
  var code = 0
  for (var i = 0; i < numbers.length; i = i + 1) {
    code = code + parseInt(numbers[i], 36)
    numbers[i] = code
  }
  return numbers
}

function inRanges(ranges, code) {
  var from = 0
  var to = ranges.length >> 1
  while (from < to) {
    var middle = (from + to) >> 1
    if (code > ranges[middle * 2 + 1]) {
      from = middle + 1
    } else if (code < ranges[middle * 2]) {
      to = middle
    } else {
      return true
    }
  }
  return false
}

// The text with an "a" as every letter and a "0" as every digit that is not ASCII, so
// LLAMA_WORDS only has to know the ones of ASCII. It has the same length: a letter of two
// characters is "aa", and a digit is "0" and its second character
function plainLetters(text) {
  if (!/[^\x00-\x7f]/.test(text)) {
    return text
  }
  var letters = tokenRanges(TOKEN_LETTERS)
  var digits = tokenRanges(TOKEN_DIGITS)
  var plain = ""
  for (var i = 0; i < text.length; i = i + 1) {
    var code = text.charCodeAt(i)
    var low = text.charCodeAt(i + 1)
    var second = ""
    if (code >= 0xd800 && code <= 0xdbff && low >= 0xdc00 && low <= 0xdfff) {
      code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00)
      second = text.charAt(i + 1)
    }
    if (code < 128) {
      plain = plain + text.charAt(i)
    } else if (code === 0x17f) {
      // The long s: it makes a contraction, like the s
      plain = plain + "s"
    } else if (inRanges(letters, code)) {
      plain = plain + (second ? "aa" : "a")
    } else if (inRanges(digits, code)) {
      plain = plain + "0" + second
    } else if (code === 0x85 || code === 0xfeff) {
      // \s has the second one and not the first one: it is the opposite
      plain = plain + (code === 0x85 ? "\t" : "$")
    } else {
      plain = plain + text.charAt(i) + second
    }
    i = i + second.length
  }
  return plain
}

// Gemma: runs of newlines, tabs or spaces, [multimodal] and these tags are tokens by
// themselves. The space of "> </" stays in the word: it is in the middle of a token
var GEMMA_WHOLE =
  "\\[multimodal\\]|" +
  "\\n{1,31}|\\t{1,31}| {2,31}|<\\/?(?:table|caption|thead|tbody|tfoot|tr|th|td|" +
  "h[1-6]|blockquote|strong|em|b|i|u|s|sub|sup|code|a|html|body|img|span|bbox|ul|" +
  "li|div|iframe|footer)>"
var GEMMA_WORDS = new RegExp(
  "(" +
    GEMMA_WHOLE +
    ")| ?(?:(?!" +
    GEMMA_WHOLE +
    ")(?:> (?=<\\/)(?!" +
    GEMMA_WHOLE +
    ")|[^ ]))+| ",
  "g"
)

// Token whose bytes are bytes[pos .. end), or -1
function vocabFind(bytes, pos, end) {
  var lengths = tokenizer.vocabLengths
  var len = end - pos
  var h = 0
  for (var i = pos; i < end; i = i + 1) {
    h = ((h << 5) - h + bytes[i]) | 0
  }
  var id = vocabHashHead[h & (vocabHashHead.length - 1)]
  while (id !== -1) {
    if (lengths[id] === len) {
      var off = vocabOffsetOf(id)
      var k = 0
      while (k < len && ggufUint8[off + k] === bytes[pos + k]) {
        k = k + 1
      }
      if (k === len) {
        return id
      }
    }
    id = vocabHashNext[id]
  }
  return -1
}

// Tokens of a word: starts with one symbol per character and joins the pair of
// neighbours whose token has the lowest id (both vocabularies are in the order of
// their merges) until no pair is a token
function encodeWord(bytes, tokens) {
  // Start of every symbol, and the token of symbols i and i + 1
  var starts = []
  var pairs = []
  for (var i = 0; i < bytes.length; i = i + 1) {
    if ((bytes[i] & 0xc0) !== 0x80) {
      starts.push(i)
    }
  }
  starts.push(bytes.length)
  for (var i = 0; i + 2 < starts.length; i = i + 1) {
    pairs.push(vocabFind(bytes, starts[i], starts[i + 2]))
  }
  while (true) {
    var best = -1
    for (var i = 0; i < pairs.length; i = i + 1) {
      if (pairs[i] !== -1 && (best === -1 || pairs[i] < pairs[best])) {
        best = i
      }
    }
    if (best === -1) {
      break
    }
    starts.splice(best + 1, 1)
    pairs.splice(best, 1)
    if (best > 0) {
      pairs[best - 1] = vocabFind(bytes, starts[best - 1], starts[best + 1])
    }
    if (best < pairs.length) {
      pairs[best] = vocabFind(bytes, starts[best], starts[best + 2])
    }
  }
  for (var i = 0; i + 1 < starts.length; i = i + 1) {
    var id = vocabFind(bytes, starts[i], starts[i + 1])
    if (id !== -1) {
      tokens.push(id)
    } else {
      // Character out of the Gemma vocabulary: one <0xNN> token per byte
      var byteToken = findSpecialToken("<0x00>")
      for (var k = starts[i]; k < starts[i + 1] && byteToken !== -1; k = k + 1) {
        tokens.push(byteToken + bytes[k])
      }
    }
  }
}

// Adds the tokens of text to tokens
function bpeEncode(text, tokens) {
  buildVocabHash()
  var isGemma = config.isGemma
  var regExp = isGemma ? GEMMA_WORDS : LLAMA_WORDS
  var plain = isGemma ? text : plainLetters(text)
  regExp.lastIndex = 0
  var match = regExp.exec(plain)
  while (match !== null) {
    var word = text.substr(match.index, match[0].length)
    // Single spaces are \u2581 in the Gemma vocabulary
    var bytes = encodeStringToUTF8(
      !isGemma
        ? textToTiktoken(word)
        : match[1]
          ? word
          : word.replace(/ /g, "\u2581")
    )
    var whole = !isGemma || match[1] ? vocabFind(bytes, 0, bytes.length) : -1
    if (whole !== -1) {
      tokens.push(whole)
    } else {
      encodeWord(bytes, tokens)
    }
    match = regExp.exec(plain)
  }
}

// ----------------------------------------------------------------------------
// Chat templates

// The templates remove the spaces and line breaks around a message (trim() does not
// remove the same characters)
function trimText(text) {
  return text.replace(
    /^[\t-\r\x1c- \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+|[\t-\r\x1c- \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/g,
    ""
  )
}

function encodeLlama3Chat(chatHistory, sysPrompt) {
  var tokens = []

  tokens.push(findSpecialToken("<|begin_of_text|>"))
  var startHeader = findSpecialToken("<|start_header_id|>")
  var endHeader = findSpecialToken("<|end_header_id|>")
  var eotToken = findSpecialToken("<|eot_id|>")

  // System prompt if provided (only the Llama template trims it)
  var hasSystem = sysPrompt !== null || hasDate
  sysPrompt = trimText(sysPrompt || "")
  if (hasDate) {
    var date = new Date()
    var month = date.getMonth() * 3
    sysPrompt =
      "Cutting Knowledge Date: December 2023\nToday Date: " +
      ("0" + date.getDate()).slice(-2) +
      " " +
      "JanFebMarAprMayJunJulAugSepOctNovDec".substring(month, month + 3) +
      " " +
      date.getFullYear() +
      "\n\n" +
      sysPrompt
  }
  if (hasSystem) {
    tokens.push(startHeader)
    bpeEncode("system", tokens)
    tokens.push(endHeader)

    bpeEncode("\n\n" + sysPrompt, tokens)
    tokens.push(eotToken)
  }

  for (var m = 0; m < chatHistory.length; m = m + 1) {
    var role = chatHistory[m].type
    var content = getMessageContent(chatHistory[m])

    // Llama uses "assistant" instead of "model"
    var llamaRole = role === "model" ? "assistant" : role

    tokens.push(startHeader)
    bpeEncode(llamaRole, tokens)
    tokens.push(endHeader)

    bpeEncode("\n\n" + content, tokens)
    tokens.push(eotToken)
  }

  tokens.push(startHeader)
  bpeEncode("assistant", tokens)
  tokens.push(endHeader)

  bpeEncode("\n\n", tokens)

  return tokens
}

// Returns the text of a chat history message: model messages keep it in a
// "response" array and the rest of them in "text". The chat templates of both
// models remove the spaces and line breaks around it
function getMessageContent(message) {
  if (message.type === "model") {
    return trimText(message.response.join(""))
  }

  return trimText(message.text)
}

function encodeGemma3Chat(chatHistory, sysPrompt) {
  var tokens = []

  tokens.push(findSpecialToken("<bos>"))
  var startTurn = findSpecialToken("<start_of_turn>")
  var endTurn = findSpecialToken("<end_of_turn>")

  var systemUsed = false
  for (var m = 0; m < chatHistory.length; m = m + 1) {
    var role = chatHistory[m].type
    var content = getMessageContent(chatHistory[m])

    tokens.push(startTurn)

    var roleText = role + "\n"
    // Merge system prompt into first user message
    if (!systemUsed && role === "user" && sysPrompt !== null) {
      roleText = role + "\n" + sysPrompt + "\n\n"
      systemUsed = true
    }

    bpeEncode(roleText + content, tokens)

    tokens.push(endTurn)

    bpeEncode("\n", tokens)
  }

  tokens.push(startTurn)

  bpeEncode("model\n", tokens)

  return tokens
}

// ----------------------------------------------------------------------------
// WebGL inference
//
// The whole forward pass (embedding, attention, KV cache, FFN and logits) runs in
// fragment shaders, in WebGL 2 or, without it, in WebGL 1, both with float render
// targets. The weights go from the file to textures in pieces, so the file is never
// whole in RAM. Without WebGL, or when it fails, the JavaScript kernels run it

// Everything of the WebGL model, or null when the JavaScript kernels are used
var gpu = null
// Most rows of a KV cache texture, a power of two (gpuModelFits)
var gpuRowsBits = 13
// Texels per row of the logits texture, and of a line of attention scores
var GPU_LOGITS_WIDTH = 1024
// Largest texture of the vocabulary matrices, in bytes (log2)
var GPU_PIECE_BITS = 25
// Layers of a batch sent to the GPU at once
var GPU_BATCH_LAYERS = 4

function gpuShader(type, code) {
  var gl = gpu.gl
  var shader = gl.createShader(type)
  gl.shaderSource(shader, code)
  gl.compileShader(shader)
  return shader
}

function gpuDefines(defines) {
  var text = ""
  for (var name in defines) {
    text = text + "#define " + name + " " + defines[name] + "\n"
  }
  return text
}

// Program with its uniform locations; the samplers take units 0, 1, 2...
function gpuLink(vertex, fragment, samplers) {
  var gl = gpu.gl
  var id = gl.createProgram()
  var vs = gpuShader(gl.VERTEX_SHADER, vertex)
  var fs = gpuShader(gl.FRAGMENT_SHADER, fragment)
  gl.attachShader(id, vs)
  gl.attachShader(id, fs)
  if (gpu.version === 1) {
    gl.bindAttribLocation(id, 0, "aAt")
  }
  gl.linkProgram(id)
  if (!gl.getProgramParameter(id, gl.LINK_STATUS)) {
    throw new Error(
      "WebGL: " +
        gl.getProgramInfoLog(id) +
        gl.getShaderInfoLog(vs) +
        gl.getShaderInfoLog(fs)
    )
  }
  gl.deleteShader(vs)
  gl.deleteShader(fs)
  var u = {}
  var n = gl.getProgramParameter(id, gl.ACTIVE_UNIFORMS)
  for (var i = 0; i < n; i = i + 1) {
    var key = gl.getActiveUniform(id, i).name
    u[key] = gl.getUniformLocation(id, key)
  }
  gl.useProgram(id)
  for (var i = 0; i < samplers.length; i = i + 1) {
    gl.uniform1i(u[samplers[i]], i)
  }
  return { id: id, u: u, sizes: null }
}

function gpuTexture(format, width, height) {
  var gl = gpu.gl
  var t = gl.createTexture()
  gl.activeTexture(gl.TEXTURE0)
  gl.bindTexture(gl.TEXTURE_2D, t)
  if (gpu.version === 1) {
    // In WebGL 1 `format` is the type of the RGBA values
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, format, null)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    t.gpuWidth = width
    t.gpuHeight = height
  } else {
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, width, height)
  }
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
  return t
}

// Chrome keeps a WebGL 1 texture apart from its final copy until it is first
// read: reading a texel makes the copy now and lets the first one go
function gpuSettle(texture) {
  var gl = gpu.gl
  var canvas = { fb: null, width: 1, height: 1 }
  var u = gpuPass(gpu.programs.copy, canvas, [texture])
  gl.uniform2i(u.uFrom, 1, 1)
  gpuDraw(1)
}

function gpuFramebuffer(textures) {
  var gl = gpu.gl
  var fb = gl.createFramebuffer()
  var points = []
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb)
  for (var i = 0; i < textures.length; i = i + 1) {
    points.push(gl.COLOR_ATTACHMENT0 + i)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, points[i], gl.TEXTURE_2D, textures[i], 0)
  }
  if (gpu.version === 2) {
    gl.drawBuffers(points)
  }
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    for (i = 0; i < textures.length; i = i + 1) {
      gl.deleteTexture(textures[i])
    }
    throw new Error("WebGL: framebuffer not supported")
  }
  return fb
}

// Target over one or two textures of the same size: one framebuffer, or one per
// texture in WebGL 1 (fb2 is the one of the second texture)
function gpuTarget(textures, width, height) {
  var split = gpu.version === 1 && textures.length > 1
  if (gpu.version === 1) {
    for (var i = 0; i < textures.length; i = i + 1) {
      gpuSettle(textures[i])
    }
  }
  return {
    fb: gpuFramebuffer(split ? [textures[0]] : textures),
    fb2: split ? gpuFramebuffer([textures[1]]) : null,
    tex: textures[0],
    tex2: textures[1],
    width: width,
    height: height,
  }
}

function gpuDeleteTarget(target) {
  var gl = gpu.gl
  gl.deleteFramebuffer(target.fb)
  gl.deleteTexture(target.tex)
  if (target.tex2) {
    gl.deleteTexture(target.tex2)
  }
  if (target.fb2 !== null) {
    gl.deleteFramebuffer(target.fb2)
  }
}

// Target of `count` textures of vectors, two texels of a vector per column
function gpuVectorTarget(texels, lines, count) {
  var width = (texels + 1) >> 1
  var textures = []
  for (var i = 0; i < count; i = i + 1) {
    textures.push(gpuTexture(gpu.float32, width, lines))
  }
  return gpuTarget(textures, width, lines)
}

// Start a pass: program, target and input textures (in the order of samplers).
// No invalidateFramebuffer() here: it makes Safari 7 times slower
function gpuPass(program, target, inputs) {
  var gl = gpu.gl
  gl.useProgram(program.id)
  gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb)
  gl.viewport(0, 0, target.width, target.height)
  gl.uniform2i(program.u.uSize, target.width, target.height)
  for (var i = 0; i < inputs.length; i = i + 1) {
    gl.activeTexture(gl.TEXTURE0 + i)
    gl.bindTexture(gl.TEXTURE_2D, inputs[i])
    if (program.sizes !== null) {
      gl.uniform2f(program.sizes[i], 1 / inputs[i].gpuWidth, 1 / inputs[i].gpuHeight)
    }
  }
  return program.u
}

function gpuDraw(instances) {
  var gl = gpu.gl
  if (gpu.version === 1) {
    gl.drawArrays(gl.TRIANGLES, 0, 6 * instances)
  } else {
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, instances)
  }
}

// Draw a pass with two outputs: at once, or one after the other in WebGL 1
function gpuDrawPair(u, target, instances) {
  var gl = gpu.gl
  if (gpu.version === 1) {
    gl.uniform1i(u.uPick, 0)
    gpuDraw(instances)
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.fb2)
    gl.uniform1i(u.uPick, 1)
  }
  gpuDraw(instances)
}

// Vertices of the rectangles of WebGL 1: corner and number of the instance
function gpuCreateVertices(instances) {
  var gl = gpu.gl
  var corners = [0, 1, 2, 2, 1, 3]
  var data = new Float32Array(instances * 12)
  for (var i = 0; i < instances * 6; i = i + 1) {
    data[i * 2] = corners[i % 6]
    data[i * 2 + 1] = Math.floor(i / 6)
  }
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW)
  gl.enableVertexAttribArray(0)
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
}

// Every matrix of the model
// True when a float pixel can be drawn and read back, and half floats can be drawn:
// some browsers have the extensions and fail here
function gpuDrawsFloats(gl, version) {
  var id = gl.createProgram()
  var sources = [
    "void main(){gl_Position=vec4(0.,0.,0.,1.);gl_PointSize=1.;}",
    "precision highp float;void main(){gl_FragColor=vec4(-70000.25,.5,3.,1.);}",
  ]
  for (var i = 0; i < 2; i = i + 1) {
    var shader = gl.createShader(i === 0 ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER)
    gl.shaderSource(shader, sources[i])
    gl.compileShader(shader)
    gl.attachShader(id, shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(id)
  if (!gl.getProgramParameter(id, gl.LINK_STATUS)) {
    return false
  }

  // The half float target first: the pixel is drawn in the other one
  var formats = [gl.RGBA, gl.RGBA]
  var types = [0x8d61, gl.FLOAT]
  if (version === 2) {
    formats = [gl.RGBA16F, gl.RGBA32F]
    types[0] = gl.HALF_FLOAT
  }
  var fb = gl.createFramebuffer()
  var textures = []
  var complete = true
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb)
  for (var i = 0; i < 2; i = i + 1) {
    textures.push(gl.createTexture())
    gl.bindTexture(gl.TEXTURE_2D, textures[i])
    gl.texImage2D(gl.TEXTURE_2D, 0, formats[i], 1, 1, 0, gl.RGBA, types[i], null)
    gl.framebufferTexture2D(
      gl.FRAMEBUFFER,
      gl.COLOR_ATTACHMENT0,
      gl.TEXTURE_2D,
      textures[i],
      0
    )
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
      complete = false
    }
  }
  var pixel = new Float32Array(4)
  if (complete) {
    gl.disable(gl.DITHER)
    gl.viewport(0, 0, 1, 1)
    gl.useProgram(id)
    gl.drawArrays(gl.POINTS, 0, 1)
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pixel)
  }
  gl.deleteFramebuffer(fb)
  gl.deleteTexture(textures[0])
  gl.deleteTexture(textures[1])
  gl.deleteProgram(id)
  return pixel[0] === -70000.25 && pixel[1] === 0.5 && gl.getError() === gl.NO_ERROR
}

// Extensions of the version; false when one that is needed is missing
function gpuExtensions(gl, version) {
  if (version === 1) {
    return !!(
      gl.getExtension("OES_texture_float") &&
      gl.getExtension("OES_texture_half_float") &&
      gl.getExtension("WEBGL_color_buffer_float") &&
      gl.getExtension("EXT_color_buffer_half_float") &&
      gl.getParameter(gl.MAX_VERTEX_TEXTURE_IMAGE_UNITS) >= 3 &&
      gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT).precision >= 23
    )
  }
  if (!gl.getExtension("EXT_color_buffer_float")) {
    return false
  }
  // The flat values are the same in every vertex. With the convention of the first
  // one, Chrome does not rebuild the vertex order of each draw with a compute
  // pass, which makes the GPU driver hold another 80 MB
  var provoking = gl.getExtension("WEBGL_provoking_vertex")
  if (provoking) {
    provoking.provokingVertexWEBGL(provoking.FIRST_VERTEX_CONVENTION_WEBGL)
  }
  return true
}

// True when the textures of the model fit in the largest one of the browser
function gpuModelFits(gl, version) {
  var s = state
  var maxSize = gl.getParameter(gl.MAX_TEXTURE_SIZE)
  // Rows and columns of every kind of texture: the layers are all the same, wq, wk
  // and wv go together, and the vocabulary goes in pieces
  var piece = Math.max(GPU_LOGITS_WIDTH * 4, (1 << GPU_PIECE_BITS) / s.dim)
  var sizes = [
    [Math.min(s.vocabSize, piece), s.dim],
    [s.qDim + s.kvDim * 2, s.dim],
    [s.dim, s.qDim],
    [s.hiddenDim, s.dim],
    [s.dim, s.hiddenDim],
  ]
  for (var i = 0; i < sizes.length; i = i + 1) {
    var texels = sizes[i][1] >> (version === 2 ? 4 : 2)
    if (Math.ceil(sizes[i][0] / maxSize) * texels > maxSize) {
      return false
    }
  }
  gpuRowsBits = maxSize < 16384 ? 13 : 14
  var columns = ((s.seqLen - 1) >> gpuRowsBits) + 1
  return (
    maxSize >= 1 << gpuRowsBits &&
    (s.headSize & 31) === 0 &&
    (s.dim & 31) === 0 &&
    (s.nLayers * s.kvDim * columns) >> 2 <= maxSize
  )
}

// WebGL context of the version (2 or 1) able to run this model, or null. Nothing of
// the weights is read here
function gpuContext(version) {
  var gl = null
  try {
    gl = new OffscreenCanvas(1, 1).getContext(version === 2 ? "webgl2" : "webgl", {
      alpha: false,
      antialias: false,
      depth: false,
      powerPreference: "high-performance",
      failIfMajorPerformanceCaveat: true,
    })
    if (
      gl &&
      gpuExtensions(gl, version) &&
      gpuModelFits(gl, version) &&
      gpuDrawsFloats(gl, version)
    ) {
      return gl
    }
  } catch (err) {
    // A canvas of a Worker without WebGL: the same as no context
  }
  if (gl) {
    gpuLoseContext(gl)
  }
  return null
}

// Free the GPU memory of a context now, without the garbage collector
function gpuLoseContext(gl) {
  var lose = gl.getExtension("WEBGL_lose_context")
  if (lose) {
    lose.loseContext()
  }
}

function gpuRelease() {
  if (gpu !== null) {
    gpuLoseContext(gpu.gl)
    gpu = null
  }
}

// Wait until the GPU has run everything sent so far
function gpuWait() {
  var gl = gpu.gl
  gl.bindFramebuffer(gl.FRAMEBUFFER, gpu.sync.fb)
  gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, gpu.syncPixel)
}

// Free the memory of a buffer at once, without the garbage collector. Chrome keeps
// the bytes of a request or a file after transfer(), not after sending them
function freeBuffer(buffer) {
  if (typeof MessageChannel !== "undefined") {
    var channel = new MessageChannel()
    channel.port2.close()
    channel.port1.postMessage(null, [buffer])
    channel.port1.close()
  }
}

// ----------------------------------------------------------------------------
// WebGL 2 shaders

// Vectors: 4 values per texel, texel i of token b at (i >> 1, 2b + (i & 1)), so
// the 2x2 pixel quads of the GPU are always full
var GPU_HEAD =
  "#version 300 es\nprecision highp float;precision highp int;" +
  "precision highp sampler2D;precision highp usampler2D;\n" +
  "#define AT(T,i,b) texelFetch(T,ivec2((i)>>1,((b)<<1)|((i)&1)),0)\n"

var GPU_VERTEX =
  "uniform ivec2 uSize;\n" +
  "void rect(int x,int y,int w,int h){" +
  "vec2 p=vec2(x+(gl_VertexID&1)*w,y+(gl_VertexID>>1)*h);" +
  "gl_Position=vec4(p/vec2(uSize)*2.-1.,0.,1.);}\n"

// Sum of the squares of n texels of a vector
var GPU_SQUARES =
  "float squares(sampler2D T,int from,int n,int b){float s=0.;int y=b<<1;" +
  "for(int x=from>>1;x<(from+n)>>1;x+=4){" +
  "mat4 u=mat4(texelFetch(T,ivec2(x,y),0),texelFetch(T,ivec2(x+1,y),0)," +
  "texelFetch(T,ivec2(x+2,y),0),texelFetch(T,ivec2(x+3,y),0))," +
  "v=mat4(texelFetch(T,ivec2(x,y+1),0),texelFetch(T,ivec2(x+1,y+1),0)," +
  "texelFetch(T,ivec2(x+2,y+1),0),texelFetch(T,ivec2(x+3,y+1),0));" +
  "s+=dot(u[0],u[0])+dot(u[1],u[1])+dot(u[2],u[2])+dot(u[3],u[3])" +
  "+dot(v[0],v[0])+dot(v[1],v[1])+dot(v[2],v[2])+dot(v[3],v[3]);}return s;}\n"

// Four int8 weights of a 32-bit word
var GPU_UNPACK = "vec4 q8(uint v){return vec4(ivec4(v<<24,v<<16,v<<8,v)>>24);}\n"

// The same approximation of tanh() as fastTanh()
var GPU_TANH =
  "vec4 ftanh(vec4 v){vec4 x=clamp(v,-4.97,4.97);vec4 y=x*x;" +
  "vec4 r=(x*(135135.+y*(17325.+y*(378.+y))))/(135135.+y*(62370.+y*(3150.+28.*y)));" +
  "return mix(r,sign(v),greaterThan(abs(v),vec4(4.97)));}\n"

// Rotation of one texel of a Q or K head: from = first texel of the head in the
// raw vector, j = texel inside the head, k = scale of the head
var GPU_ROPE =
  "uniform sampler2D uRaw,uRope,uHeadNorm;uniform int uLocal,uNormRow;\n" +
  "vec4 raw(int from,int j,int b,float k){vec4 v=AT(uRaw,from+j,b)*k;\n" +
  "#ifdef GEMMA\nv*=texelFetch(uHeadNorm,ivec2(j,uNormRow),0);\n#endif\nreturn v;}\n" +
  "vec4 rotated(int from,int j,int b,float k){int y=b*2+uLocal;\n" +
  "#ifdef GEMMA\n" +
  "int f=j%HALF4;vec4 c=texelFetch(uRope,ivec2(f,y),0),s=texelFetch(uRope,ivec2(f+HALF4,y),0);" +
  "vec4 v0=raw(from,f,b,k),v1=raw(from,f+HALF4,b,k);" +
  "return j<HALF4?v0*c-v1*s:v0*s+v1*c;\n" +
  "#else\n" +
  "vec4 c4=texelFetch(uRope,ivec2(j>>1,y),0),s4=texelFetch(uRope,ivec2((j>>1)+HALF4,y),0);" +
  "vec2 c=(j&1)==0?c4.xy:c4.zw,s=(j&1)==0?s4.xy:s4.zw;vec4 v=raw(from,j,b,k);" +
  "return vec4(v.x*c.x-v.y*s.x,v.x*s.x+v.y*c.x,v.z*c.y-v.w*s.y,v.z*s.y+v.w*c.y);\n" +
  "#endif\n}\n"

// Place of a position in the KV cache textures
var GPU_CACHE =
  "ivec2 cell(int x,int t){return ivec2(x+(t>>ROWS_BITS)*CACHE_WIDTH,t&((1<<ROWS_BITS)-1));}\n"

// Place of texel g (positions 4g to 4g + 3) in the lines of scores of a head
var GPU_SCORE_CELL =
  "ivec2 scoreCell(int g,int y){return ivec2((g>>1)&1023,y+((g>>11)<<1)+(g&1));}\n"

function gpuProgram(defines, vertex, fragment, samplers) {
  var head = GPU_HEAD + gpuDefines(defines)
  return gpuLink(head + GPU_VERTEX + vertex, head + fragment, samplers)
}

// Dot products of 4 rows of a Q8_0 matrix (textures W and S, first row r) with
// the vector of token b, blocks [from, to) of the row
function gpuDotSource(name, W, S) {
  var src =
    "vec4 " +
    name +
    "(int r,int b,int from,int to){vec4 acc=vec4(0.);" +
    "int px=(r>>PANEL_BITS)*(NB*2),ps=(r>>PANEL_BITS)*((NB+3)>>2),y=b<<1;" +
    "r&=(1<<PANEL_BITS)-1;for(int k=from;k<to;k++){int c=k<<2,q=px+(k<<1);" +
    "mat4 x0=mat4(IN(c,y),IN(c,y+1),IN(c+1,y),IN(c+1,y+1))," +
    "x1=mat4(IN(c+2,y),IN(c+2,y+1),IN(c+3,y),IN(c+3,y+1));vec4 a,d;uvec4 w,z;\n"
  for (var i = 0; i < 4; i = i + 1) {
    src =
      src +
      "w=texelFetch(" +
      W +
      ",ivec2(q,r+" +
      i +
      "),0);z=texelFetch(" +
      W +
      ",ivec2(q+1,r+" +
      i +
      "),0);a[" +
      i +
      "]=dot(q8(w.x),x0[0])+dot(q8(w.y),x0[1])+dot(q8(w.z),x0[2])+dot(q8(w.w),x0[3])" +
      "+dot(q8(z.x),x1[0])+dot(q8(z.y),x1[1])+dot(q8(z.z),x1[2])+dot(q8(z.w),x1[3]);d[" +
      i +
      "]=texelFetch(" +
      S +
      ",ivec2(ps+(k>>2),r+" +
      i +
      "),0)[k&3];\n"
  }
  return src + "acc+=a*d;}return acc;}\n"
}

// Matrix product. norm: the input still needs the scale of its RMS norm (read
// from uX); gate: two matrices and the activation (parts: both products apart, by
// column segments); logits: one token, output in reading order, and rows is the
// size of a piece (the last one can have fewer: the rest is past the vocabulary)
function gpuMatrixProgram(cols, rows, norm, gate, logits, parts) {
  var s = state
  var defines = {
    NB: cols >> 5,
    OUT_WIDTH: (rows + 7) >> 3,
    D4: s.dim >> 2,
    PANEL_BITS: gpuPanelBits(rows, cols),
    EPS: (s.isGemma ? s.rmsNormEps : 1e-5).toExponential(),
    CAP: (config.finalLogitSoftcapping || 0).toExponential(),
    PIECE: gpu.pieceRows,
  }
  if (parts) {
    defines.PARTS = 1
  } else if (gate) {
    defines[s.isGemma ? "GELU" : "SILU"] = 1
  }
  if (s.isGemma && config.finalLogitSoftcapping > 0) {
    defines.SOFTCAP = 1
  }
  var samplers = ["uW", "uS", "uIn"]
  if (norm) {
    defines.NORM = 1
    samplers.push("uX")
  }
  if (gate) {
    samplers.push("uW2", "uS2")
  }
  if (logits) {
    defines.LOGITS = 1
  }
  return gpuProgram(
    defines,
    GPU_SQUARES +
      "uniform sampler2D uX;uniform int uTokens,uGap,uToken,uSegments;" +
      "flat out ivec4 vAt;flat out float vNorm;\nvoid main(){\n" +
      "#ifdef LOGITS\nint b=uToken,s=0;rect(0,0,uSize.x,uSize.y);\n" +
      "#else\nint b=gl_InstanceID%uTokens,s=gl_InstanceID/uTokens;" +
      "rect(0,s*uGap+b*2,OUT_WIDTH,2);\n#endif\n" +
      "vAt=ivec4(b,NB*s/uSegments,NB*(s+1)/uSegments,0);\n" +
      "#ifdef NORM\nvNorm=inversesqrt(squares(uX,0,D4,b)/float(D4*4)+EPS);\n" +
      "#else\nvNorm=1.;\n#endif\n}",
    "#define IN(x,y) texelFetch(uIn,ivec2(x,y),0)\n" +
      "uniform usampler2D uW,uW2;uniform sampler2D uS,uS2,uIn;" +
      "flat in ivec4 vAt;flat in float vNorm;layout(location=0) out vec4 o;\n" +
      "#ifdef PARTS\nlayout(location=1) out vec4 o2;\n#endif\n" +
      GPU_UNPACK +
      GPU_TANH +
      gpuDotSource("dot1", "uW", "uS") +
      (gate ? gpuDotSource("dot2", "uW2", "uS2") : "") +
      "void main(){ivec2 g=ivec2(gl_FragCoord.xy);\n" +
      "#ifdef LOGITS\nint r=(g.y*" +
      GPU_LOGITS_WIDTH +
      "+g.x)<<2;r&=PIECE-1;\n#else\nint r=((g.x<<1)|(g.y&1))<<2;\n#endif\n" +
      "vec4 v=dot1(r,vAt.x,vAt.y,vAt.z)*vNorm;\n" +
      "#ifdef GELU\n" +
      "v=.5*v*(1.+ftanh(v*(.7978845608+.035677408137*v*v)))*(dot2(r,vAt.x,vAt.y,vAt.z)*vNorm);\n" +
      "#endif\n#ifdef SILU\n" +
      "v=.5*v*(1.+ftanh(.5*v))*(dot2(r,vAt.x,vAt.y,vAt.z)*vNorm);\n#endif\n" +
      "#ifdef PARTS\no2=dot2(r,vAt.x,vAt.y,vAt.z)*vNorm;\n#endif\n" +
      "#if defined(LOGITS)&&defined(SOFTCAP)\nv=CAP*ftanh(v/CAP);\n#endif\no=v;}",
    samplers
  )
}

// A matrix is cut in panels of 2^bits rows, side by side. The GPU stores textures
// in blocks of 32 x 32 texels (64 x 32 for the scales, 64 x 64 for the bytes of
// WebGL 1): the cut that wastes less
function gpuPanelBits(rows, cols) {
  var maxSize = gpu.gl.getParameter(gpu.gl.MAX_TEXTURE_SIZE)
  var best = -1
  var bits = 0
  for (var i = 5; 1 << i <= maxSize; i = i + 1) {
    var panels = ((rows - 1) >> i) + 1
    var width = panels * (cols >> gpu.texelBits)
    var scaleWidth = panels * ((cols + 127) >> 7)
    var edge = gpu.version === 2 ? 31 : 63
    var height = (Math.min(rows, 1 << i) + edge) & ~edge
    var bytes =
      height *
      ((((width + edge) & ~edge) << gpu.texelBits) + ((scaleWidth + 63) & ~63) * 8)
    if (width <= maxSize && (best < 0 || bytes < best)) {
      best = bytes
      bits = i
    }
  }
  return bits
}

// Programs of WebGL 2, one per kind of pass
function gpuCreatePrograms() {
  var s = state
  var p = {}
  var headTexels = s.headSize >> 2
  var defines = {
    D4: s.dim >> 2,
    ROWS_BITS: gpuRowsBits,
    NB: s.dim >> 5,
    PANEL_BITS: gpuPanelBits(gpu.pieceRows, s.dim),
    EPS: s.rmsNormEps.toExponential(),
    HEADS: s.nHeads,
    KV_HEADS: s.nKvHeads,
    KV_MUL: s.kvMul,
    H4: headTexels,
    HALF4: headTexels >> 1,
    Q4: s.qDim >> 2,
    KV4: s.kvDim >> 2,
    CACHE_WIDTH: (s.nLayers * s.kvDim) >> 2,
    BATCH: PREFILL_BATCH_SIZE,
  }
  if (s.isGemma) {
    defines.GEMMA = 1
  }

  // Embedding rows of the tokens, and the same times the first norm weights. One
  // pass per piece of the vocabulary: uIds has the row of the token in the piece, or
  // -1 (nothing is drawn) when it is in another one
  p.embed = gpuProgram(
    defines,
    "uniform int uIds[BATCH];flat out ivec2 vAt;void main(){int b=gl_InstanceID;" +
      "vAt=ivec2(uIds[b],b);if(uIds[b]<0)rect(0,0,0,0);else rect(0,b*2,(D4+1)>>1,2);}",
    GPU_UNPACK +
      "uniform usampler2D uW;uniform sampler2D uS,uNorms;uniform float uScale;" +
      "uniform int uNext;flat in ivec2 vAt;layout(location=0) out vec4 o;" +
      "layout(location=1) out vec4 o2;void main(){ivec2 g=ivec2(gl_FragCoord.xy);" +
      "int n=(g.x<<1)|(g.y&1),c=vAt.x>>PANEL_BITS,r=vAt.x&((1<<PANEL_BITS)-1);" +
      "vec4 v=q8(texelFetch(uW,ivec2(c*NB*2+(n>>2),r),0)[n&3])*" +
      "texelFetch(uS,ivec2(c*((NB+3)>>2)+(n>>5),r),0)[(n>>3)&3]*uScale;" +
      "o=v;o2=v*texelFetch(uNorms,ivec2(n,uNext),0);}",
    ["uW", "uS", "uNorms"]
  )

  // One row of cosines and sines: uniforms, because an upload to a texture makes
  // the GPU driver hold another 80 MB while tokens are generated
  p.rope = gpuProgram(
    defines,
    "uniform int uRow;void main(){rect(0,uRow,H4,1);}",
    "uniform vec4 uValues[H4];out vec4 o;void main(){o=uValues[int(gl_FragCoord.x)];}",
    []
  )

  // Sum of the column segments of a matrix product
  var sum =
    "uniform sampler2D uIn,uIn2;uniform int uSegments,uGap;out vec4 o;" +
    "vec4 total(sampler2D T){ivec2 g=ivec2(gl_FragCoord.xy);vec4 v=vec4(0.);" +
    "for(int s=0;s<uSegments;s++)v+=texelFetch(T,ivec2(g.x,g.y+s*uGap),0);return v;}\n"
  p.activate = gpuProgram(
    defines,
    "uniform int uTokens;void main(){rect(0,0,uSize.x,uTokens*2);}",
    sum +
      GPU_TANH +
      "void main(){vec4 v=total(uIn);\n#ifdef GEMMA\n" +
      "v=.5*v*(1.+ftanh(v*(.7978845608+.035677408137*v*v)));\n#else\n" +
      "v=.5*v*(1.+ftanh(.5*v));\n#endif\no=v*total(uIn2);}",
    ["uIn", "uIn2"]
  )
  p.sum = gpuProgram(
    defines,
    "uniform int uTokens;void main(){rect(0,0,uSize.x,uTokens*2);}",
    sum + "void main(){o=total(uIn);}",
    ["uIn"]
  )

  // x + output of the block (with its norm in Gemma), and the same times the
  // weights of the next norm
  p.residual = gpuProgram(
    defines,
    GPU_SQUARES +
      "uniform sampler2D uOut;uniform int uPost;flat out float vNorm;void main(){" +
      "int b=gl_InstanceID;rect(0,b*2,(D4+1)>>1,2);" +
      "vNorm=uPost<0?1.:inversesqrt(squares(uOut,0,D4,b)/float(D4*4)+EPS);}",
    "uniform sampler2D uOut,uX,uNorms;uniform int uPost,uNext;flat in float vNorm;" +
      "layout(location=0) out vec4 o;layout(location=1) out vec4 o2;void main(){" +
      "ivec2 g=ivec2(gl_FragCoord.xy);int n=(g.x<<1)|(g.y&1);" +
      "vec4 v=texelFetch(uOut,g,0)*vNorm;" +
      "if(uPost>=0)v*=texelFetch(uNorms,ivec2(n,uPost),0);" +
      "v+=texelFetch(uX,g,0);o=v;o2=v*texelFetch(uNorms,ivec2(n,uNext),0);}",
    ["uOut", "uX", "uNorms"]
  )

  // Scale of the norm of a head (Gemma)
  var headScale =
    "uniform sampler2D uRaw;float headScale(int from,int b){\n#ifdef GEMMA\n" +
    "return inversesqrt(squares(uRaw,from,H4,b)/float(H4*4)+EPS);\n" +
    "#else\nreturn 1.;\n#endif\n}\n"

  // Q heads: norm, rotation and attention scale
  p.query = gpuProgram(
    defines,
    GPU_SQUARES +
      headScale +
      "uniform float uScale;flat out ivec2 vAt;flat out float vNorm;void main(){" +
      "int b=gl_InstanceID/HEADS,h=gl_InstanceID%HEADS;rect(h*HALF4,b*2,HALF4,2);" +
      "vAt=ivec2(b,h*H4);vNorm=headScale(h*H4,b)*uScale;}",
    GPU_ROPE +
      "flat in ivec2 vAt;flat in float vNorm;out vec4 o;void main(){" +
      "ivec2 g=ivec2(gl_FragCoord.xy);" +
      "o=rotated(vAt.y,((g.x<<1)|(g.y&1))-vAt.y,vAt.x,vNorm);}",
    ["uRaw", "uRope", "uHeadNorm"]
  )

  // K (norm and rotation) and V heads into the cache
  p.cache = gpuProgram(
    defines,
    GPU_SQUARES +
      headScale +
      GPU_CACHE +
      "uniform int uPos,uLayer;flat out ivec3 vAt;flat out float vNorm;void main(){" +
      "int b=gl_InstanceID/KV_HEADS,h=gl_InstanceID%KV_HEADS;" +
      "ivec2 c=cell((uLayer*KV_HEADS+h)*H4,uPos+b);rect(c.x,c.y,H4,1);" +
      "vAt=ivec3(b,Q4+h*H4,c.x);vNorm=headScale(Q4+h*H4,b);}",
    GPU_ROPE +
      "flat in ivec3 vAt;flat in float vNorm;layout(location=0) out vec4 o;" +
      "layout(location=1) out vec4 o2;void main(){int j=int(gl_FragCoord.x)-vAt.z;" +
      "o=rotated(vAt.y,j,vAt.x,vNorm);o2=AT(uRaw,vAt.y+KV4+j,vAt.x);}",
    ["uRaw", "uRope", "uHeadNorm"]
  )

  // Scores of every head against the cached keys, 4 positions per texel
  // of the window (uWindow can be 1 << 30: no window)
  var range =
    "uniform int uPos,uWindow,uLines,uLayer;flat out ivec4 vAt;flat out ivec2 vRange;\n"
  p.scores = gpuProgram(
    defines,
    range +
      "void main(){int b=gl_InstanceID/HEADS,h=gl_InstanceID%HEADS,p=uPos+b;" +
      "int from=max(0,p-uWindow+1),y=gl_InstanceID*uLines,x=uLines==2?from>>3:0;" +
      "rect(x,y,uLines==2?(p>>3)-x+1:uSize.x,uLines);" +
      "vAt=ivec4(b,h*H4,(uLayer*KV_HEADS+h/KV_MUL)*H4,y);vRange=ivec2(from,p);}",
    GPU_CACHE +
      "uniform sampler2D uQ,uK;flat in ivec4 vAt;flat in ivec2 vRange;out vec4 o;" +
      "void main(){ivec2 g=ivec2(gl_FragCoord.xy);int y=g.y-vAt.w;" +
      "int t=(((y>>1)<<11)|(g.x<<1)|(y&1))<<2;vec4 s=vec4(0.);" +
      "if(t<=vRange.y&&t+3>=vRange.x){ivec2 c=cell(vAt.z,t);" +
      "for(int j=0;j<H4;j++){vec4 q=AT(uQ,vAt.y+j,vAt.x);" +
      "s+=vec4(dot(q,texelFetch(uK,c,0)),dot(q,texelFetch(uK,c+ivec2(0,1),0))," +
      "dot(q,texelFetch(uK,c+ivec2(0,2),0)),dot(q,texelFetch(uK,c+ivec2(0,3),0)));" +
      "c.x++;}}ivec4 p=t+ivec4(0,1,2,3);" +
      "o=mix(vec4(-1e30),s,equal(ivec4(greaterThanEqual(p,ivec4(vRange.x)))*" +
      "ivec4(lessThanEqual(p,ivec4(vRange.y))),ivec4(1)));}",
    ["uQ", "uK"]
  )

  // Softmax of the scores and weighted sum of the cached values
  p.values = gpuProgram(
    defines,
    GPU_SCORE_CELL +
      range +
      "uniform sampler2D uScores;flat out float vMax;" +
      "void main(){int b=gl_InstanceID/HEADS,h=gl_InstanceID%HEADS,p=uPos+b;" +
      "int from=max(0,p-uWindow+1),y=gl_InstanceID*uLines;rect(h*HALF4,b*2,HALF4,2);" +
      "vAt=ivec4(b,h*H4,(uLayer*KV_HEADS+h/KV_MUL)*H4,y);vRange=ivec2(from,p);" +
      "vec4 m=vec4(-1e30);for(int g=from>>2;g<=p>>2;g++)" +
      "m=max(m,texelFetch(uScores,scoreCell(g,y),0));" +
      "vMax=max(max(m.x,m.y),max(m.z,m.w));}",
    GPU_CACHE +
      GPU_SCORE_CELL +
      "uniform sampler2D uScores,uV;flat in ivec4 vAt;flat in ivec2 vRange;" +
      "flat in float vMax;out vec4 o;void main(){ivec2 f=ivec2(gl_FragCoord.xy);" +
      "int x=vAt.z+((f.x<<1)|(f.y&1))-vAt.y;vec4 v=vec4(0.);float sum=0.;" +
      "for(int g=vRange.x>>2;g<=vRange.y>>2;g++){" +
      "vec4 e=exp(texelFetch(uScores,scoreCell(g,vAt.w),0)-vMax);sum+=dot(e,vec4(1.));" +
      "ivec2 c=cell(x,g<<2);" +
      "v+=mat4(texelFetch(uV,c,0),texelFetch(uV,c+ivec2(0,1),0)," +
      "texelFetch(uV,c+ivec2(0,2),0),texelFetch(uV,c+ivec2(0,3),0))*e;}o=v/sum;}",
    ["uScores", "uV"]
  )

  p.qkv = gpuMatrixProgram(
    s.dim,
    s.qDim + s.kvDim + s.kvDim,
    true,
    false,
    false,
    false
  )
  p.attOut = gpuMatrixProgram(s.qDim, s.dim, false, false, false, false)
  p.gate = gpuMatrixProgram(s.dim, s.hiddenDim, true, true, false, false)
  p.gateParts = gpuMatrixProgram(s.dim, s.hiddenDim, true, true, false, true)
  p.down = gpuMatrixProgram(s.hiddenDim, s.dim, false, false, false, false)
  p.logits = gpuMatrixProgram(s.dim, gpu.pieceRows, true, false, true, false)
  return p
}

// ----------------------------------------------------------------------------
// WebGL 1 shaders: the same passes in GLSL ES 1.00, which has no integer
// textures, bit operations, instances, several outputs or variable loops. The
// weights are RGBA bytes (plus 128) and the passes with two outputs draw twice,
// with uPick 0 and 1

// Sampler with its readers: get_ by texel, at_ by texel i of the vector of token b
function gpuSampler1(name) {
  return (
    "uniform sampler2D " +
    name +
    ";uniform vec2 " +
    name +
    "Size;vec4 get_" +
    name +
    "(float x,float y){return texture2D(" +
    name +
    ",(vec2(x,y)+.5)*" +
    name +
    "Size);}vec4 at_" +
    name +
    "(float i,float b){return get_" +
    name +
    "(floor(i*.5),b*2.+mod(i,2.));}\n"
  )
}

// Sum of the squares of the `count` texels of a vector from texel `from`
function gpuSquares1(name, count) {
  return (
    "float squares(float from,float b){float s=0.;for(int i=0;i<" +
    count +
    ";i++){vec4 v=at_" +
    name +
    "(from+float(i),b);s+=dot(v,v);}return s;}\n"
  )
}

var GPU_HEAD1 =
  "precision highp float;precision highp int;precision highp sampler2D;\n"

// aAt: corner of the rectangle and number of the instance
var GPU_VERTEX1 =
  "attribute vec2 aAt;uniform ivec2 uSize;\n" +
  "void rect(float x,float y,float w,float h){" +
  "vec2 p=vec2(x,y)+vec2(mod(aAt.x,2.),floor(aAt.x*.5))*vec2(w,h);" +
  "gl_Position=vec4(p/vec2(uSize)*2.-1.,0.,1.);}\n"

// Pixel, texel of the folded vector, and the component c of a texel as a mask
var GPU_FRAGMENT1 =
  "vec2 pixel(){return floor(gl_FragCoord.xy);}\n" +
  "float folded(){vec2 g=pixel();return g.x*2.+mod(g.y,2.);}\n" +
  "vec4 mask(float c){return vec4(equal(vec4(0.,1.,2.,3.),vec4(c)));}\n"

var GPU_TANH1 =
  "vec4 ftanh(vec4 v){vec4 x=clamp(v,-4.97,4.97);vec4 y=x*x;" +
  "vec4 r=(x*(135135.+y*(17325.+y*(378.+y))))/(135135.+y*(62370.+y*(3150.+28.*y)));" +
  "return mix(r,sign(v),step(4.97,abs(v)));}\n"

var GPU_ROPE1 =
  "uniform int uLocal,uNormRow;\n" +
  "vec4 raw(float from,float j,float b,float k){vec4 v=at_uRaw(from+j,b)*k;\n" +
  "#ifdef GEMMA\nv*=get_uHeadNorm(j,float(uNormRow));\n#endif\nreturn v;}\n" +
  "vec4 rotated(float from,float j,float b,float k){float y=b*2.+float(uLocal);\n" +
  "#ifdef GEMMA\n" +
  "float f=mod(j,HALF4);vec4 c=get_uRope(f,y),s=get_uRope(f+HALF4,y);" +
  "vec4 v0=raw(from,f,b,k),v1=raw(from,f+HALF4,b,k);" +
  "return j<HALF4?v0*c-v1*s:v0*s+v1*c;\n" +
  "#else\n" +
  "float f=floor(j*.5),odd=mod(j,2.);" +
  "vec4 c4=get_uRope(f,y),s4=get_uRope(f+HALF4,y);" +
  "vec2 c=mix(c4.xy,c4.zw,odd),s=mix(s4.xy,s4.zw,odd);vec4 v=raw(from,j,b,k);" +
  "return vec4(v.x*c.x-v.y*s.x,v.x*s.x+v.y*c.x,v.z*c.y-v.w*s.y,v.z*s.y+v.w*c.y);\n" +
  "#endif\n}\n"

var GPU_CACHE1 =
  "vec2 cell(float x,float t){return vec2(x+floor(t/ROWS)*CACHE_WIDTH,mod(t,ROWS));}\n"

var GPU_SCORE_CELL1 =
  "vec2 scoreCell(float g,float y){return vec2(mod(floor(g*.5),1024.)," +
  "y+floor(g/2048.)*2.+mod(g,2.));}\n"

// Program of WebGL 1; the samplers can be read by both shaders
function gpuProgram1(defines, vertex, fragment, samplers) {
  var readers = ""
  for (var i = 0; i < samplers.length; i = i + 1) {
    readers = readers + gpuSampler1(samplers[i])
  }
  var program = gpuLink(
    GPU_HEAD1 + gpuDefines(defines) + readers + GPU_VERTEX1 + vertex,
    GPU_HEAD1 + gpuDefines(defines) + readers + GPU_FRAGMENT1 + fragment,
    samplers
  )
  // Where the size of every input goes (gpuPass)
  program.sizes = []
  for (var i = 0; i < samplers.length; i = i + 1) {
    program.sizes.push(program.u[samplers[i] + "Size"])
  }
  return program
}

// Matrix product by column segments; norm and logits as in gpuMatrixProgram
function gpuMatrixProgram1(cols, rows, norm, logits) {
  var s = state
  var defines = {
    NB: gpuFloat(cols >> 5),
    BLOCKS: cols >> 5,
    OUT_WIDTH: gpuFloat((rows + 7) >> 3),
    NORM_SIZE: gpuFloat(s.dim),
    PANEL: gpuFloat(Math.pow(2, gpuPanelBits(rows, cols))),
    SCALE_WIDTH: gpuFloat((cols + 127) >> 7),
    EPS: (s.isGemma ? s.rmsNormEps : 1e-5).toExponential(),
    CAP: (config.finalLogitSoftcapping || 0).toExponential(),
    PIECE: gpuFloat(gpu.pieceRows),
  }
  if (s.isGemma && config.finalLogitSoftcapping > 0) {
    defines.SOFTCAP = 1
  }
  if (logits) {
    defines.LOGITS = 1
  }
  if (norm) {
    defines.NORM = 1
  }
  // The 8 texels of a block of 32 weights against the input, for 4 rows
  var block = ""
  for (var j = 0; j < 8; j = j + 1) {
    block =
      block +
      "x=get_uIn(c+" +
      gpuFloat(j >> 1) +
      ",y+" +
      gpuFloat(j & 1) +
      ");a+=vec4("
    for (var i = 0; i < 4; i = i + 1) {
      block =
        block +
        (i > 0 ? "," : "") +
        "dot(get_uW(q+" +
        gpuFloat(j) +
        ",r+" +
        gpuFloat(i) +
        ")-ZERO,x)"
    }
    block = block + ");\n"
  }
  return gpuProgram1(
    defines,
    (norm ? gpuSquares1("uX", s.dim >> 2) : "") +
      "uniform int uTokens,uGap,uToken,uSegments;varying vec4 vAt;void main(){\n" +
      "#ifdef LOGITS\nfloat b=float(uToken),s=0.;" +
      "rect(0.,0.,float(uSize.x),float(uSize.y));\n" +
      "#else\nfloat n=float(uTokens),s=floor((aAt.y+.5)/n),b=aAt.y-s*n;" +
      "rect(0.,s*float(uGap)+b*2.,OUT_WIDTH,2.);\n#endif\n" +
      "float parts=float(uSegments),k=1.;\n" +
      "#ifdef NORM\nk=inversesqrt(squares(0.,b)/NORM_SIZE+EPS);\n#endif\n" +
      "vAt=vec4(b,floor((NB*s+.5)/parts),floor((NB*(s+1.)+.5)/parts),k);}",
    "#define ZERO .50196078431\nvarying vec4 vAt;\n" +
      GPU_TANH1 +
      "void main(){\n" +
      "#ifdef LOGITS\nvec2 g=pixel();float r=(g.y*" +
      gpuFloat(GPU_LOGITS_WIDTH) +
      "+g.x)*4.;r=mod(r,PIECE);\n#else\nfloat r=folded()*4.;\n#endif\n" +
      "vec3 at=floor(vAt.xyz+.5);float y=at.x*2.,panel=floor(r/PANEL);" +
      "r-=panel*PANEL;float px=panel*NB*8.,ps=panel*SCALE_WIDTH;vec4 acc=vec4(0.);" +
      "for(int i=0;i<BLOCKS;i++){float k=at.y+float(i);if(k>=at.z)break;" +
      "float c=k*4.,q=px+k*8.,e=ps+floor(k*.25);vec4 x,a=vec4(0.),m=mask(mod(k,4.));\n" +
      block +
      "acc+=a*vec4(dot(get_uS(e,r),m),dot(get_uS(e,r+1.),m)," +
      "dot(get_uS(e,r+2.),m),dot(get_uS(e,r+3.),m));}\n" +
      "vec4 v=acc*255.*vAt.w;\n" +
      "#if defined(LOGITS)&&defined(SOFTCAP)\nv=CAP*ftanh(v/CAP);\n#endif\n" +
      "gl_FragColor=v;}",
    norm ? ["uW", "uS", "uIn", "uX"] : ["uW", "uS", "uIn"]
  )
}

// Number as a GLSL ES 1.00 float
function gpuFloat(n) {
  return n + "."
}

function gpuCreatePrograms1() {
  var s = state
  var p = {}
  var d4 = s.dim >> 2
  var h4 = s.headSize >> 2
  var defines = {
    D4: gpuFloat(d4),
    ROWS: gpuFloat(Math.pow(2, gpuRowsBits)),
    PANEL: gpuFloat(Math.pow(2, gpuPanelBits(gpu.pieceRows, s.dim))),
    SCALE_WIDTH: gpuFloat((s.dim + 127) >> 7),
    EPS: s.rmsNormEps.toExponential(),
    HEADS: gpuFloat(s.nHeads),
    KV_HEADS: gpuFloat(s.nKvHeads),
    KV_MUL: gpuFloat(s.kvMul),
    H4: gpuFloat(h4),
    HALF4: gpuFloat(h4 >> 1),
    HEAD_TEXELS: h4,
    Q4: gpuFloat(s.qDim >> 2),
    KV4: gpuFloat(s.kvDim >> 2),
    CACHE_WIDTH: gpuFloat((s.nLayers * s.kvDim) >> 2),
    BATCH: PREFILL_BATCH_SIZE,
    // Longest loops over the positions (4 per step) and over the segments: only a
    // bound for the compiler, they end with a break
    GROUPS: (s.seqLen >> 2) + 2,
    SEGMENTS: gpu.maxSegments,
  }
  if (s.isGemma) {
    defines.GEMMA = 1
  }

  p.embed = gpuProgram1(
    defines,
    "uniform int uIds[BATCH];varying float vId;void main(){vId=float(uIds[int(aAt.y)]);" +
      "if(vId<0.)rect(0.,0.,0.,0.);else rect(0.,aAt.y*2.,ceil(D4*.5),2.);}",
    "uniform float uScale;uniform int uNext,uPick;varying float vId;void main(){" +
      "float n=folded(),id=floor(vId+.5),c=floor(id/PANEL),r=id-c*PANEL,k=floor(n/8.);" +
      "vec4 v=floor(get_uW(c*D4+n,r)*255.+.5)-128.;" +
      "v*=dot(get_uS(c*SCALE_WIDTH+floor(k*.25),r),mask(mod(k,4.)))*uScale;" +
      "gl_FragColor=uPick==0?v:v*get_uNorms(n,float(uNext));}",
    ["uW", "uS", "uNorms"]
  )

  var total =
    "uniform int uSegments,uGap;\n#define TOTAL(GET) vec2 g=pixel();" +
    "for(int s=0;s<SEGMENTS;s++){if(s>=uSegments)break;GET;}\n"
  var whole =
    "uniform int uTokens;void main(){rect(0.,0.,float(uSize.x),float(uTokens)*2.);}"
  p.activate = gpuProgram1(
    defines,
    whole,
    total +
      GPU_TANH1 +
      "void main(){vec4 v=vec4(0.),w=vec4(0.);float y;" +
      "TOTAL(y=g.y+float(s*uGap);v+=get_uIn(g.x,y);w+=get_uIn2(g.x,y))\n" +
      "#ifdef GEMMA\n" +
      "v=.5*v*(1.+ftanh(v*(.7978845608+.035677408137*v*v)));\n" +
      "#else\nv=.5*v*(1.+ftanh(.5*v));\n#endif\ngl_FragColor=v*w;}",
    ["uIn", "uIn2"]
  )
  p.sum = gpuProgram1(
    defines,
    whole,
    total +
      "void main(){vec4 v=vec4(0.);TOTAL(v+=get_uIn(g.x,g.y+float(s*uGap)))" +
      "gl_FragColor=v;}",
    ["uIn"]
  )

  // One row of cosines and sines, a rectangle per texel
  p.rope = gpuProgram1(
    defines,
    "uniform vec4 uValues[HEAD_TEXELS];uniform int uRow;varying vec4 vValue;" +
      "void main(){vValue=uValues[int(aAt.y)];rect(aAt.y,float(uRow),1.,1.);}",
    "varying vec4 vValue;void main(){gl_FragColor=vValue;}",
    []
  )

  // Copy of a texture (the KV cache when it grows)
  p.copy = gpuProgram1(
    defines,
    "uniform ivec2 uFrom;void main(){rect(0.,0.,float(uFrom.x),float(uFrom.y));}",
    "void main(){vec2 g=pixel();gl_FragColor=get_uIn(g.x,g.y);}",
    ["uIn"]
  )

  p.residual = gpuProgram1(
    defines,
    gpuSquares1("uOut", d4) +
      "uniform int uPost;varying float vNorm;void main(){" +
      "rect(0.,aAt.y*2.,ceil(D4*.5),2.);" +
      "vNorm=uPost<0?1.:inversesqrt(squares(0.,aAt.y)/(D4*4.)+EPS);}",
    "uniform int uPost,uNext,uPick;varying float vNorm;void main(){" +
      "vec2 g=pixel();float n=folded();vec4 v=get_uOut(g.x,g.y)*vNorm;" +
      "if(uPost>=0)v*=get_uNorms(n,float(uPost));v+=get_uX(g.x,g.y);" +
      "gl_FragColor=uPick==0?v:v*get_uNorms(n,float(uNext));}",
    ["uOut", "uX", "uNorms"]
  )

  // Token and head of the instance
  var owner =
    "vec2 owner(float heads){float b=floor((aAt.y+.5)/heads);" +
    "return vec2(b,aAt.y-b*heads);}\n"
  var headScale =
    gpuSquares1("uRaw", h4) +
    "float headScale(float from,float b){\n#ifdef GEMMA\n" +
    "return inversesqrt(squares(from,b)/(H4*4.)+EPS);\n" +
    "#else\nreturn 1.;\n#endif\n}\n"
  p.query = gpuProgram1(
    defines,
    owner +
      headScale +
      "uniform float uScale;varying vec3 vAt;void main(){vec2 o=owner(HEADS);" +
      "rect(o.y*HALF4,o.x*2.,HALF4,2.);" +
      "vAt=vec3(o.x,o.y*H4,headScale(o.y*H4,o.x)*uScale);}",
    GPU_ROPE1 +
      "varying vec3 vAt;void main(){vec2 at=floor(vAt.xy+.5);" +
      "gl_FragColor=rotated(at.y,folded()-at.y,at.x,vAt.z);}",
    ["uRaw", "uRope", "uHeadNorm"]
  )
  p.cache = gpuProgram1(
    defines,
    owner +
      headScale +
      GPU_CACHE1 +
      "uniform int uPos,uLayer;varying vec4 vAt;void main(){vec2 o=owner(KV_HEADS);" +
      "vec2 c=cell((float(uLayer)*KV_HEADS+o.y)*H4,float(uPos)+o.x);" +
      "rect(c.x,c.y,H4,1.);float from=Q4+o.y*H4;" +
      "vAt=vec4(o.x,from,c.x,headScale(from,o.x));}",
    GPU_ROPE1 +
      "uniform int uPick;varying vec4 vAt;void main(){vec3 at=floor(vAt.xyz+.5);" +
      "float j=pixel().x-at.z;gl_FragColor=uPick==0?rotated(at.y,j,at.x,vAt.w):" +
      "at_uRaw(at.y+KV4+j,at.x);}",
    ["uRaw", "uRope", "uHeadNorm"]
  )

  // vAt: token, first texel of the head in Q, the same in the cache, first line
  // of its scores; vRange: first and last position
  var range =
    "uniform int uPos,uWindow,uLines,uLayer;varying vec4 vAt;varying vec3 vRange;\n"
  var place =
    "vec2 o=owner(HEADS);float p=float(uPos)+o.x,from=max(0.,p-float(uWindow)+1.)," +
    "lines=float(uLines),y=aAt.y*lines;vAt=vec4(o.x,o.y*H4," +
    "(float(uLayer)*KV_HEADS+floor((o.y+.5)/KV_MUL))*H4,y);vRange=vec3(from,p,0.);\n"
  p.scores = gpuProgram1(
    defines,
    owner +
      range +
      "void main(){" +
      place +
      "float x=uLines==2?floor(from/8.):0.;" +
      "rect(x,y,uLines==2?floor(p/8.)-x+1.:float(uSize.x),lines);}",
    GPU_CACHE1 +
      "varying vec4 vAt;varying vec3 vRange;void main(){vec2 g=pixel();" +
      "vec4 at=floor(vAt+.5);vec2 lim=floor(vRange.xy+.5);float y=g.y-at.w;" +
      "float t=(floor(y*.5)*2048.+g.x*2.+mod(y,2.))*4.;vec4 s=vec4(0.);" +
      "if(t<=lim.y&&t+3.>=lim.x){vec2 c=cell(at.z,t);" +
      "for(int i=0;i<HEAD_TEXELS;i++){float j=float(i);vec4 q=at_uQ(at.y+j,at.x);" +
      "s+=vec4(dot(q,get_uK(c.x+j,c.y)),dot(q,get_uK(c.x+j,c.y+1.))," +
      "dot(q,get_uK(c.x+j,c.y+2.)),dot(q,get_uK(c.x+j,c.y+3.)));}}" +
      "vec4 p=t+vec4(0.,1.,2.,3.);" +
      "vec4 on=step(lim.x,p)*step(p,vec4(lim.y));" +
      "gl_FragColor=vec4(on.x>.5?s.x:-1e30,on.y>.5?s.y:-1e30," +
      "on.z>.5?s.z:-1e30,on.w>.5?s.w:-1e30);}",
    ["uQ", "uK"]
  )
  p.values = gpuProgram1(
    defines,
    owner +
      GPU_SCORE_CELL1 +
      range +
      "void main(){" +
      place +
      "rect(o.y*HALF4,o.x*2.,HALF4,2.);vec4 m=vec4(-1e30);" +
      "float first=floor(from/4.),last=floor(p/4.);for(int i=0;i<GROUPS;i++){" +
      "float g=first+float(i);if(g>last)break;vec2 c=scoreCell(g,y);" +
      "m=max(m,get_uScores(c.x,c.y));}vRange.z=max(max(m.x,m.y),max(m.z,m.w));}",
    GPU_CACHE1 +
      GPU_SCORE_CELL1 +
      "varying vec4 vAt;varying vec3 vRange;void main(){vec4 at=floor(vAt+.5);" +
      "vec2 lim=floor(vRange.xy+.5);float x=at.z+folded()-at.y,sum=0.;" +
      "vec4 v=vec4(0.);float first=floor(lim.x/4.),last=floor(lim.y/4.);" +
      "for(int i=0;i<GROUPS;i++){float g=first+float(i);if(g>last)break;" +
      "vec2 c=scoreCell(g,at.w);vec4 e=exp(get_uScores(c.x,c.y)-vRange.z);" +
      "sum+=dot(e,vec4(1.));c=cell(x,g*4.);" +
      "v+=get_uV(c.x,c.y)*e.x+get_uV(c.x,c.y+1.)*e.y+get_uV(c.x,c.y+2.)*e.z" +
      "+get_uV(c.x,c.y+3.)*e.w;}gl_FragColor=v/sum;}",
    ["uScores", "uV"]
  )

  p.qkv = gpuMatrixProgram1(s.dim, s.qDim + s.kvDim + s.kvDim, true, false)
  p.attOut = gpuMatrixProgram1(s.qDim, s.dim, false, false)
  p.gate = gpuMatrixProgram1(s.dim, s.hiddenDim, true, false)
  p.down = gpuMatrixProgram1(s.hiddenDim, s.dim, false, false)
  p.logits = gpuMatrixProgram1(s.dim, gpu.pieceRows, true, true)
  return p
}

// ----------------------------------------------------------------------------
// WebGL: textures of the model. The file is read once, forward only, and no more
// than a piece of it is in RAM

// Rows of each piece of a vocabulary matrix: a power of two, whole lines of
// logits. The driver can hold a second copy of a texture for some seconds: with
// pieces, only the one of a piece
function gpuPieceRows(rows, cols) {
  var n = GPU_LOGITS_WIDTH * 4
  while (n < rows && n * 2 * cols <= 1 << GPU_PIECE_BITS) {
    n = n * 2
  }
  return n
}

// Create the textures for the weights and the block scales of the matrix `t`
// (gpuPlanMatrix), in panels of 2^bits rows
function gpuMatrixTextures(t) {
  var gl = gpu.gl
  var panels = ((t.rows - 1) >> t.bits) + 1
  var height = Math.min(t.rows, 1 << t.bits)
  t.w = gpuTexture(
    gpu.version === 2 ? gl.RGBA32UI : gl.UNSIGNED_BYTE,
    panels * (t.cols >> gpu.texelBits),
    height
  )
  t.s = gpuTexture(gpu.float16, panels * ((t.cols + 127) >> 7), height)
}

// Programs, targets and sizes to run the model of `state` in this context. The
// weights come later (gpuUpload)
function gpuCreate(gl, version) {
  var s = state
  var dim4 = s.dim >> 2
  var raw4 = (s.qDim + s.kvDim + s.kvDim) >> 2
  var batch = PREFILL_BATCH_SIZE
  gpu = {
    gl: gl,
    version: version,
    // Formats of the textures (their types in WebGL 1), weights per texel (log2)
    float32: version === 2 ? gl.RGBA32F : gl.FLOAT,
    float16: version === 2 ? gl.RGBA16F : 0x8d61,
    texelBits: version === 2 ? 4 : 2,
    pieceRows: gpuPieceRows(s.vocabSize, s.dim),
    embedding: null,
    classifier: null,
    layers: [],
    // KV cache and scores (gpuEnsureCapacity)
    capacity: 0,
    batch: batch,
    lines: 0,
    keys: null,
    scores: null,
    // Matrices and norms to copy (gpuPlanUpload), the one in progress, the buffers
    // of the upload and bytes sent since the last wait
    jobs: null,
    job: 0,
    stage: null,
    stageBytes: null,
    stageScales: null,
    fileStage: null,
    sent: 0,
  }
  gl.disable(gl.DITHER)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1)
  // Column segments of the long products: one per screen tile for one token
  // (that is what spreads the work over the GPU), fewer for a batch
  gpu.downSegments = Math.max(1, Math.round(s.hiddenDim / 288))
  gpu.downSegmentsBatch = Math.max(1, Math.round(s.hiddenDim / 864))
  gpu.attSegments = Math.max(1, Math.round(s.qDim / 288))
  gpu.normSegments = Math.max(1, Math.round(s.dim / 288))
  gpu.maxSegments = Math.max(gpu.downSegments, gpu.attSegments, gpu.normSegments)
  if (version === 2) {
    gpu.programs = gpuCreatePrograms()
  } else {
    gpu.programs = gpuCreatePrograms1()
    gpuCreateVertices(
      Math.max(batch * Math.max(s.nHeads, gpu.maxSegments), s.headSize >> 2)
    )
  }
  var lines = Math.max(
    32 * Math.max(gpu.downSegments, gpu.attSegments),
    gpu.downSegmentsBatch * batch * 2
  )
  gpu.x = [gpuVectorTarget(dim4, batch * 2, 2), gpuVectorTarget(dim4, batch * 2, 2)]
  gpu.raw = gpuVectorTarget(raw4, batch * 2, 1)
  gpu.q = gpuVectorTarget(s.qDim >> 2, batch * 2, 1)
  gpu.att = gpuVectorTarget(s.qDim >> 2, batch * 2, 1)
  gpu.hidden = gpuVectorTarget(s.hiddenDim >> 2, batch * 2, 1)
  gpu.parts = gpuVectorTarget(Math.max(dim4, raw4), lines, 1)
  gpu.gateParts = gpuVectorTarget(
    s.hiddenDim >> 2,
    Math.max(32 * gpu.normSegments, batch * 2),
    2
  )
  gpu.out = gpuVectorTarget(dim4, batch * 2, 1)
  var logitsHeight = Math.ceil(s.vocabSize / 4 / GPU_LOGITS_WIDTH)
  gpu.logits = gpuTarget(
    [gpuTexture(gpu.float32, GPU_LOGITS_WIDTH, logitsHeight)],
    GPU_LOGITS_WIDTH,
    logitsHeight
  )
  gpu.sync = gpu.out
  gpu.syncPixel = new Float32Array(4)
  gpu.ids = new Int32Array(batch)
  gpu.rope = gpuTarget(
    [gpuTexture(gpu.float32, s.headSize >> 2, batch * 2)],
    s.headSize >> 2,
    batch * 2
  )
  gpu.ropeData = new Float32Array(s.headSize)
  // A vector per row; the rows of the missing ones stay at 0
  gpu.norms = gpuTexture(gpu.float32, dim4, s.nLayers * 4 + 1)
  gpu.headNorms = gpuTexture(gpu.float32, s.headSize >> 2, s.nLayers * 2)
}

// Plan the copy of the weights to the textures, in the order of the file
function gpuPlanUpload() {
  var w = weights
  var jobs = []
  gpu.embedding = gpuPlanPieces(jobs, w.tokenEmbedding)
  gpu.classifier = gpu.embedding
  if (w.wcls !== w.tokenEmbedding) {
    gpu.classifier = gpuPlanPieces(jobs, w.wcls)
  }
  for (var l = 0; l < w.layers.length; l = l + 1) {
    var lw = w.layers[l]
    // Rows of the norms: attention, after attention, FFN, after FFN
    gpuPlanNorm(jobs, lw.rmsAttWeight, gpu.norms, l * 4)
    gpuPlanNorm(jobs, lw.attnPostNorm, gpu.norms, l * 4 + 1)
    gpuPlanNorm(jobs, lw.rmsFfnWeight, gpu.norms, l * 4 + 2)
    gpuPlanNorm(jobs, lw.ffnPostNorm, gpu.norms, l * 4 + 3)
    gpuPlanNorm(jobs, lw.attnQNorm, gpu.headNorms, l * 2)
    gpuPlanNorm(jobs, lw.attnKNorm, gpu.headNorms, l * 2 + 1)
    gpu.layers.push({
      qkv: gpuPlanMatrix(jobs, [lw.wq, lw.wk, lw.wv]),
      wo: gpuPlanMatrix(jobs, [lw.wo]),
      w1: gpuPlanMatrix(jobs, [lw.w1]),
      w2: gpuPlanMatrix(jobs, [lw.w2]),
      w3: gpuPlanMatrix(jobs, [lw.w3]),
      post: lw.attnPostNorm ? 1 : 0,
    })
  }
  gpuPlanNorm(jobs, w.rmsFinalWeight, gpu.norms, w.layers.length * 4)
  // Not for a texture: the RoPE table is made in JavaScript
  gpuPlanNorm(jobs, w.ropeFactors, null, 0)
  jobs.sort(gpuCompareJobs)
  gpu.jobs = jobs
  gpu.job = 0

  // Small calls: with more bytes on the way the browser grows its transfer buffer
  // from 2 to 16 MB, in two processes, and never shrinks it
  gpu.stage = new Uint32Array(65536)
  gpu.stageBytes = new Uint8Array(gpu.stage.buffer)
  gpu.stageScales = new Uint16Array(8192)
}

// Copy the weights that are in memory; true when all of them are in the textures
function gpuUploadStep() {
  var gl = gpu.gl
  while (gpu.job < gpu.jobs.length) {
    var job = gpu.jobs[gpu.job]
    if (job.matrix === null ? !gpuUploadNorm(job) : !gpuUploadMatrix(job)) {
      return false
    }
    gpu.job = gpu.job + 1
  }
  gpu.jobs = null
  freeBuffer(gpu.stage.buffer)
  freeBuffer(gpu.stageScales.buffer)
  if (gpu.fileStage !== null) {
    freeBuffer(gpu.fileStage.buffer)
  }
  gpu.stage = null
  gpu.stageBytes = null
  gpu.stageScales = null
  gpu.fileStage = null
  gpuDrain()
  if (gl.getError() !== gl.NO_ERROR || gl.isContextLost()) {
    throw new Error("WebGL: the model could not be copied to the GPU")
  }
  return true
}

function gpuCompareJobs(a, b) {
  return a.at - b.at
}

// Plan a norm for the row `row` of a texture; the model may not have it
function gpuPlanNorm(jobs, norm, texture, row) {
  if (norm) {
    jobs.push({
      at: norm.at,
      matrix: null,
      texture: texture,
      row: row,
      length: norm.length,
    })
  }
}

// Plan the textures with the rows of one or more matrices, one after the other.
// They can come apart in the file: the textures (w and s) are created with the
// first part that arrives and settled with the last one (`left` parts to come)
function gpuPlanMatrix(jobs, matrices) {
  var cols = matrices[0].cols
  var t = { bits: 0, w: null, s: null, rows: 0, cols: cols, left: matrices.length }
  for (var i = 0; i < matrices.length; i = i + 1) {
    var m = matrices[i]
    jobs.push({
      at: m.at,
      matrix: m,
      textures: t,
      first: t.rows,
      count: m.rows,
      row: 0,
    })
    t.rows = t.rows + m.rows
  }
  t.bits = gpuPanelBits(t.rows, cols)
  return t
}

// Plan the textures of the pieces of a vocabulary matrix
function gpuPlanPieces(jobs, m) {
  var pieces = []
  var bits = gpuPanelBits(gpu.pieceRows, m.cols)
  for (var from = 0; from < m.rows; from = from + gpu.pieceRows) {
    var rows = Math.min(gpu.pieceRows, m.rows - from)
    var t = { bits: bits, w: null, s: null, rows: rows, cols: m.cols, left: 1 }
    jobs.push({
      at: m.at + from * m.rowWords * 4,
      matrix: m,
      textures: t,
      first: 0,
      count: rows,
      row: 0,
    })
    pieces.push(t)
  }
  return pieces
}

// Bytes of the file as a view of 32-bit values (Ctor), valid until the next
// read; only the ones that are not aligned in memory are copied
function gpuReadWords(Ctor, at, length) {
  var bytes = readSource(at, length)
  if ((bytes.byteOffset & 3) === 0) {
    return new Ctor(bytes.buffer, bytes.byteOffset, length >> 2)
  }
  if (gpu.fileStage === null || gpu.fileStage.length < length) {
    gpu.fileStage = new Uint8Array(Math.max(length, 278528))
  }
  gpu.fileStage.set(bytes)
  return new Ctor(gpu.fileStage.buffer, 0, length >> 2)
}

function gpuUploadNorm(job) {
  var gl = gpu.gl
  if (!sourceHas(job.at, job.length * 4)) {
    return false
  }
  var values = gpuReadWords(Float32Array, job.at, job.length * 4)
  if (job.texture === null) {
    state.ropeFreqs = ropeFrequencies(
      config.ropeTheta,
      state.headSize,
      config.ropeScale,
      values
    )
    return true
  }
  gl.activeTexture(gl.TEXTURE0)
  gl.bindTexture(gl.TEXTURE_2D, job.texture)
  gl.texSubImage2D(
    gl.TEXTURE_2D,
    0,
    0,
    job.row,
    job.length >> 2,
    1,
    gl.RGBA,
    gl.FLOAT,
    values
  )
  gpuSent(job.length * 4)
  return true
}

// Copy the rows of a Q8_0 matrix to the row job.first and the next ones of its
// textures, splitting the 34-byte blocks in weights and scales through the stage
function gpuUploadMatrix(job) {
  var gl = gpu.gl
  var textures = job.textures
  var cols = textures.cols
  var count = job.count
  var rowBytes = job.matrix.rowWords * 4
  var pairs = cols >> 6
  var texels = cols >> gpu.texelBits
  var scaleTexels = (cols + 127) >> 7
  var panelRows = 1 << textures.bits
  var dst = gpu.stage
  var scales = gpu.stageScales
  var maxRows = Math.min(
    Math.floor(dst.length / (cols >> 2)),
    Math.floor(scales.length / (scaleTexels * 4))
  )
  // WebGL 1 has no signed bytes: 128 is added to every weight
  var flip = gpu.version === 2 ? 0 : 0x80808080 | 0
  if (textures.w === null) {
    gpuMatrixTextures(textures)
  }
  // Rows done: the job goes on from here after every piece of the file
  var row = job.row
  while (row < count) {
    var to = job.first + row
    var n = Math.min(maxRows, count - row, panelRows - (to & (panelRows - 1)))
    if (!sourceHas(job.at + row * rowBytes, n * rowBytes)) {
      job.row = row
      return false
    }
    var src = gpuReadWords(Int32Array, job.at + row * rowBytes, n * rowBytes)
    var p = 0
    var d = 0
    for (var r = 0; r < n; r = r + 1) {
      var e = r * scaleTexels * 4
      for (var b = 0; b < pairs; b = b + 1) {
        var v = src[p]
        scales[e] = v
        for (var k = 1; k < 9; k = k + 1) {
          var next = src[(p + k) | 0]
          dst[(d + k - 1) | 0] = ((v >>> 16) | (next << 16)) ^ flip
          v = next
        }
        scales[e + 1] = v >>> 16
        for (var k = 8; k < 16; k = k + 1) {
          dst[(d + k) | 0] = src[(p + k + 1) | 0] ^ flip
        }
        e = e + 2
        d = d + 16
        p = p + 17
      }
    }
    var panel = to >> textures.bits
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, textures.w)
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      panel * texels,
      to & (panelRows - 1),
      texels,
      n,
      gpu.version === 2 ? gl.RGBA_INTEGER : gl.RGBA,
      gpu.version === 2 ? gl.UNSIGNED_INT : gl.UNSIGNED_BYTE,
      gpu.version === 2 ? dst : gpu.stageBytes
    )
    gl.bindTexture(gl.TEXTURE_2D, textures.s)
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      panel * scaleTexels,
      to & (panelRows - 1),
      scaleTexels,
      n,
      gl.RGBA,
      gpu.version === 2 ? gl.HALF_FLOAT : gpu.float16,
      scales
    )
    gpuSent(n * cols)
    row = row + n
  }
  textures.left = textures.left - 1
  if (textures.left === 0) {
    if (gpu.version === 1) {
      gpuSettle(textures.w)
      gpuSettle(textures.s)
    }
    gpuDrain()
  }
  return true
}

// Count the bytes on the way to the GPU: never much more than 2 MB
function gpuSent(bytes) {
  gpu.sent = gpu.sent + bytes
  if (gpu.sent >= 2097152) {
    gpuDrain()
  }
}

// The copies stay in RAM until the GPU makes them: finish() frees them, and only
// reading a pixel lets the transfer buffer be used again
function gpuDrain() {
  gpu.gl.finish()
  gpuWait()
  gpu.sent = 0
}

// Keep what the KV cache has when it grows
function gpuCopyCache(old, next) {
  var gl = gpu.gl
  var from = [old.tex, old.tex2]
  var to = [next.tex, next.tex2]
  for (var i = 0; i < 2; i = i + 1) {
    if (gpu.version === 1) {
      var u = gpuPass(gpu.programs.copy, next, [from[i]])
      if (i === 1) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, next.fb2)
      }
      gl.uniform2i(u.uFrom, old.width, old.height)
      gpuDraw(1)
    } else {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, old.fb)
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + i)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, to[i])
      gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, old.width, old.height)
    }
  }
}

// Room for `needed` positions in the KV cache. Without memory for it, the cache is
// left empty, so the next prompt starts from nothing
function gpuEnsureCapacity(needed) {
  if (needed <= gpu.capacity) {
    return
  }
  try {
    gpuGrowCache(needed)
  } catch (err) {
    if (gpu.keys !== null) {
      gpuDeleteTarget(gpu.keys)
    }
    if (gpu.scores !== null) {
      gpuDeleteTarget(gpu.scores)
    }
    gpu.keys = null
    gpu.scores = null
    gpu.capacity = 0
    state.kvCount = 0
    state.kvTokens = new Int32Array(0)
    // Or the GPU process died: then nothing can be read (gpuForward)
    gpu.syncPixel[0] = NaN
    gpuWait()
    if (gpu.syncPixel[0] !== gpu.syncPixel[0]) {
      gpuRelease()
    }
    throw err
  }
}

// The cache (half floats) with room for `needed` positions, keeping what it has. It
// also sets gpu.batch, the most tokens of a gpuForward()
function gpuGrowCache(needed) {
  var s = state
  var gl = gpu.gl
  // Short steps, to not reserve what a chat may never use. Texels hold 4
  // positions of scores: whole groups of 4
  var step = needed > 2048 ? 512 : 256
  var cap = Math.min(Math.ceil(needed / step) * step, (s.seqLen + 3) & ~3)
  var width = (((cap - 1) >> gpuRowsBits) + 1) * ((s.nLayers * s.kvDim) >> 2)
  var height = Math.min(cap, 1 << gpuRowsBits)
  var next = gpuTarget(
    [gpuTexture(gpu.float16, width, height), gpuTexture(gpu.float16, width, height)],
    width,
    height
  )
  var old = gpu.keys
  if (old !== null) {
    gpuCopyCache(old, next)
    gpuDeleteTarget(old)
    gpuDeleteTarget(gpu.scores)
  }
  gpu.keys = next

  // Lines of scores of a head: pairs of 8192 positions
  gpu.lines = (((cap - 1) >> 13) + 1) * 2
  var maxLines = gl.getParameter(gl.MAX_TEXTURE_SIZE)
  gpu.batch = Math.min(
    PREFILL_BATCH_SIZE,
    Math.floor(maxLines / (gpu.lines * s.nHeads))
  )
  var scoreWidth = Math.min(1024, (cap + 7) >> 3)
  var scoreLines = gpu.batch * s.nHeads * gpu.lines
  gpu.scores = gpuTarget(
    [gpuTexture(gpu.float32, scoreWidth, scoreLines)],
    scoreWidth,
    scoreLines
  )
  var tokens = new Int32Array(cap)
  tokens.set(s.kvTokens)
  s.kvTokens = tokens
  gpu.capacity = cap
}

// Cosines and sines of n positions, both frequency sets, one row per draw
function gpuFillRope(start, n) {
  var gl = gpu.gl
  var s = state
  var size = s.ropeSize
  var data = gpu.ropeData
  var freqs = s.ropeFreqs
  var u = gpuPass(gpu.programs.rope, gpu.rope, [])
  for (var set = 0; set < 2; set = set + 1) {
    for (var b = 0; b < n; b = b + 1) {
      for (var i = 0; i < size; i = i + 1) {
        var v = (start + b) * freqs[i]
        data[i] = Math.cos(v)
        data[size + i] = Math.sin(v)
      }
      gl.uniform4fv(u["uValues[0]"], data)
      gl.uniform1i(u.uRow, b * 2 + set)
      gpuDraw(gpu.version === 1 ? size >> 1 : 1)
    }
    freqs = s.ropeSwaFreqs
  }
}

// Matrix product of n vectors into target; with segments > 1, first the column
// segments into parts and then their sum with the program `total`
function gpuProduct(program, inputs, n, segments, target, parts, total) {
  var gl = gpu.gl
  var gap = n === 1 ? 32 : n * 2
  var u = gpuPass(program, segments === 1 ? target : parts, inputs)
  gl.uniform1i(u.uTokens, n)
  gl.uniform1i(u.uSegments, segments)
  gl.uniform1i(u.uGap, gap)
  gpuDraw(n * segments)
  if (segments > 1) {
    u = gpuPass(total, target, parts.tex2 ? [parts.tex, parts.tex2] : [parts.tex])
    gl.uniform1i(u.uTokens, n)
    gl.uniform1i(u.uSegments, segments)
    gl.uniform1i(u.uGap, gap)
    gpuDraw(1)
  }
}

// Gate and up products of the FFN in WebGL 1: one matrix after the other, by
// column segments, and then the activation
function gpuGate1(layer, x, n) {
  var gl = gpu.gl
  var parts = gpu.gateParts
  var segments = n === 1 ? gpu.normSegments : 1
  var gap = n === 1 ? 32 : n * 2
  var matrices = [layer.w1, layer.w3]
  var u
  for (var i = 0; i < 2; i = i + 1) {
    u = gpuPass(gpu.programs.gate, parts, [
      matrices[i].w,
      matrices[i].s,
      x.tex2,
      x.tex,
    ])
    if (i === 1) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, parts.fb2)
    }
    gl.uniform1i(u.uTokens, n)
    gl.uniform1i(u.uSegments, segments)
    gl.uniform1i(u.uGap, gap)
    gpuDraw(n * segments)
  }
  u = gpuPass(gpu.programs.activate, gpu.hidden, [parts.tex, parts.tex2])
  gl.uniform1i(u.uTokens, n)
  gl.uniform1i(u.uSegments, segments)
  gl.uniform1i(u.uGap, gap)
  gpuDraw(1)
}

// x = x + gpu.out, with the norm rows of the texture of norms
function gpuResidual(n, x, post, next) {
  var gl = gpu.gl
  var u = gpuPass(gpu.programs.residual, gpu.x[1 - x], [
    gpu.out.tex,
    gpu.x[x].tex,
    gpu.norms,
  ])
  gl.uniform1i(u.uPost, post)
  gl.uniform1i(u.uNext, next)
  gpuDrawPair(u, gpu.x[1 - x], n)
  return 1 - x
}

// Embedding rows of n tokens into gpu.x[0], one pass per piece that has any
function gpuEmbed(tokens, first, n) {
  var gl = gpu.gl
  var s = state
  for (var i = 0; i < gpu.embedding.length; i = i + 1) {
    var found = false
    for (var b = 0; b < n; b = b + 1) {
      var id = tokens[first + b] - i * gpu.pieceRows
      gpu.ids[b] = id >= 0 && id < gpu.pieceRows ? id : -1
      found = found || gpu.ids[b] >= 0
    }
    if (found) {
      var piece = gpu.embedding[i]
      var u = gpuPass(gpu.programs.embed, gpu.x[0], [piece.w, piece.s, gpu.norms])
      gl.uniform1iv(u["uIds[0]"], gpu.ids)
      gl.uniform1f(u.uScale, s.isGemma ? s.embedScale : 1)
      gl.uniform1i(u.uNext, 0)
      gpuDrawPair(u, gpu.x[0], n)
    }
  }
}

// Forward pass of tokens[first .. first + n - 1] at position start. With logits, the ones of the
// last token are left in state.logits
function gpuForward(tokens, first, start, n, wantLogits) {
  var gl = gpu.gl
  var s = state
  var p = gpu.programs
  var u
  gpuEnsureCapacity(start + n)
  for (var b = 0; b < n; b = b + 1) {
    s.kvTokens[start + b] = tokens[first + b]
  }
  gpuFillRope(start, n)

  gpuEmbed(tokens, first, n)

  var x = 0
  for (var l = 0; l < s.nLayers; l = l + 1) {
    var layer = gpu.layers[l]
    var local = (l + 1) % s.swaPattern !== 0 ? 1 : 0
    var window = local === 1 ? config.swaWindow : s.seqLen

    gpuProduct(
      p.qkv,
      [layer.qkv.w, layer.qkv.s, gpu.x[x].tex2, gpu.x[x].tex],
      n,
      n === 1 ? gpu.normSegments : 1,
      gpu.raw,
      gpu.parts,
      p.sum
    )

    u = gpuPass(p.cache, gpu.keys, [gpu.raw.tex, gpu.rope.tex, gpu.headNorms])
    gl.uniform1i(u.uPos, start)
    gl.uniform1i(u.uLayer, l)
    gl.uniform1i(u.uLocal, local)
    gl.uniform1i(u.uNormRow, l * 2 + 1)
    gpuDrawPair(u, gpu.keys, n * s.nKvHeads)

    // The last layer only has to leave K and V in the cache
    if (l === s.nLayers - 1 && !wantLogits) {
      break
    }

    u = gpuPass(p.query, gpu.q, [gpu.raw.tex, gpu.rope.tex, gpu.headNorms])
    gl.uniform1f(u.uScale, s.attnScale)
    gl.uniform1i(u.uLocal, local)
    gl.uniform1i(u.uNormRow, l * 2)
    gpuDraw(n * s.nHeads)

    u = gpuPass(p.scores, gpu.scores, [gpu.q.tex, gpu.keys.tex])
    gl.uniform1i(u.uPos, start)
    gl.uniform1i(u.uWindow, window)
    gl.uniform1i(u.uLines, gpu.lines)
    gl.uniform1i(u.uLayer, l)
    gpuDraw(n * s.nHeads)

    u = gpuPass(p.values, gpu.att, [gpu.scores.tex, gpu.keys.tex2])
    gl.uniform1i(u.uPos, start)
    gl.uniform1i(u.uWindow, window)
    gl.uniform1i(u.uLines, gpu.lines)
    gl.uniform1i(u.uLayer, l)
    gpuDraw(n * s.nHeads)

    gpuProduct(
      p.attOut,
      [layer.wo.w, layer.wo.s, gpu.att.tex],
      n,
      n === 1 ? gpu.attSegments : 1,
      gpu.out,
      gpu.parts,
      p.sum
    )
    x = gpuResidual(n, x, layer.post ? l * 4 + 1 : -1, l * 4 + 2)

    if (gpu.version === 1) {
      gpuGate1(layer, gpu.x[x], n)
    } else {
      gpuProduct(
        n === 1 && gpu.normSegments > 1 ? p.gateParts : p.gate,
        [
          layer.w1.w,
          layer.w1.s,
          gpu.x[x].tex2,
          gpu.x[x].tex,
          layer.w3.w,
          layer.w3.s,
        ],
        n,
        n === 1 ? gpu.normSegments : 1,
        gpu.hidden,
        gpu.gateParts,
        p.activate
      )
    }

    gpuProduct(
      p.down,
      [layer.w2.w, layer.w2.s, gpu.hidden.tex],
      n,
      n === 1 ? gpu.downSegments : gpu.downSegmentsBatch,
      gpu.out,
      gpu.parts,
      p.sum
    )
    x = gpuResidual(n, x, layer.post ? l * 4 + 3 : -1, l * 4 + 4)

    // Batches go to the GPU in short pieces, waiting for each one: with a long
    // queue the page and its videos could not draw until it ends. One token waits
    // once, in the middle: the driver holds about 2 MB for every 16 passes in the
    // queue, and more waits make the GPU lower its speed
    var wait = l === (s.nLayers >> 1) - 1
    if (n > 1) {
      wait = l % GPU_BATCH_LAYERS === GPU_BATCH_LAYERS - 1
    }
    if (wait) {
      gpuWait()
    }
  }

  if (wantLogits) {
    ensureLogits(s)
    // When the GPU process dies, readPixels writes nothing, and the browser may not
    // say that the context is lost until this message ends
    s.logits[0] = NaN
    // Every piece draws its own lines of logits
    var lines = gpu.pieceRows / 4 / GPU_LOGITS_WIDTH
    for (var i = 0; i < gpu.classifier.length; i = i + 1) {
      var piece = gpu.classifier[i]
      u = gpuPass(p.logits, gpu.logits, [
        piece.w,
        piece.s,
        gpu.x[x].tex2,
        gpu.x[x].tex,
      ])
      gl.viewport(0, i * lines, gpu.logits.width, lines)
      gl.uniform1i(u.uToken, n - 1)
      gl.uniform1i(u.uSegments, 1)
      gpuDraw(1)
    }
    gl.readPixels(
      0,
      0,
      gpu.logits.width,
      gpu.logits.height,
      gl.RGBA,
      gl.FLOAT,
      s.logits
    )
  } else {
    gpuWait()
  }
  if (gl.isContextLost() || (wantLogits && s.logits[0] !== s.logits[0])) {
    gpuRelease()
    throw new Error("WebGL: the graphics context was lost")
  }
  s.kvCount = start + n
}

// ----------------------------------------------------------------------------
// Generation

// A state without buffers for JavaScript needs its WebGL context, and the browser can
// take it away (gpu is null if that was already seen)
function isModelLost() {
  return (
    state === null || (state.x === null && (gpu === null || gpu.gl.isContextLost()))
  )
}

function generate(chatHistory) {
  // The model is loaded again when its WebGL context was lost
  if (isModelLost()) {
    if (source === null) {
      throw new Error("No model loaded or WebGL context lost")
    }
    loadSource(chatHistory)
    return null
  }
  if (gpu === null) {
    ensureFp16Table()
  }
  ensureVocabTables()

  // The system prompt is read from the "system" message of the chat history.
  // Without one, the system prompt given when loading the model is used (an empty one
  // is no system prompt)
  var sysPrompt = systemPrompt || null
  var messages = []
  for (var m = 0; m < chatHistory.length; m = m + 1) {
    if (chatHistory[m].type === "system") {
      sysPrompt = chatHistory[m].text || ""
    } else {
      messages.push(chatHistory[m])
    }
  }

  var promptTokens
  if (config.isGemma) {
    promptTokens = encodeGemma3Chat(messages, sysPrompt)
  } else {
    promptTokens = encodeLlama3Chat(messages, sysPrompt)
  }

  // Release the vocabulary lookup table (only needed to encode the prompt)
  vocabHashHead = null
  vocabHashNext = null

  var pos = 0
  var numPromptTokens = promptTokens.length
  // The reply: its tokens (also for the repeat detection), its text, the newlines not
  // sent yet and the UTF-8 decoder (a character can be cut in several tokens). A reply
  // that was cut goes on after its tokens
  var reply = unfinished
  if (reply === null) {
    reply = {
      tokens: [],
      output: "",
      newlines: "",
      decoder: createStreamingUTF8Decoder(),
      isRetried: false,
      isStopped: false,
      // Where writeReply goes on
      chatHistory: chatHistory,
      pos: 0,
      token: 0,
      limit: 0,
    }
    unfinished = reply
  }

  var effectiveMaxTokens = maxTokens
  if (effectiveMaxTokens <= 0 || effectiveMaxTokens > config.seqLen) {
    effectiveMaxTokens = config.seqLen
  }

  // A prompt that fills the context leaves no position to reply in: nothing
  // is computed and the reply is null, with both token counts for the caller
  if (numPromptTokens >= effectiveMaxTokens) {
    genScratch = null
    unfinished = null
    postMessage({
      type: "complete",
      output: null,
      promptTokens: numPromptTokens,
      tokenLimit: effectiveMaxTokens,
    })
    return null
  }

  promptTokens = promptTokens.concat(reply.tokens)
  numPromptTokens = promptTokens.length

  // Reuse the KV cache of the previous call: positions whose tokens match the
  // start of this prompt stay (the last prompt token always runs again)
  var kvTokens = state.kvTokens
  var reuse = Math.min(state.kvCount, numPromptTokens - 1)
  while (pos < reuse && kvTokens[pos] === promptTokens[pos]) {
    pos = pos + 1
  }
  // Nothing can be dropped, nor was, in a cache that fits in the window
  if (gpu === null && kvTokens.length > config.swaWindow) {
    pos = trimKv(state, pos, promptTokens)
  }
  state.kvCount = pos

  if (gpu !== null) {
    // WebGL: the whole prompt in batches, the last token with its logits
    gpuEnsureCapacity(numPromptTokens)
    while (pos < numPromptTokens) {
      var count = Math.min(gpu.batch, numPromptTokens - pos)
      gpuForward(promptTokens, pos, pos, count, pos + count === numPromptTokens)
      pos = pos + count
    }
    pos = numPromptTokens - 1
  } else {
    // Room for the whole prompt at once, not doubling batch by batch
    ensureKvCapacity(state, numPromptTokens)

    // Batched prefill: process all prompt tokens except the last in batches
    var prefillEnd = numPromptTokens - 1
    while (pos < prefillEnd) {
      var bs = Math.min(PREFILL_BATCH_SIZE, prefillEnd - pos)
      transformerPrefill(promptTokens, pos, bs)
      pos = pos + bs
    }

    // The batch buffers are only for the prefill
    freeBatchBuffers(state)
    if (state.scratchCut > 0) {
      genScratch = null
    }
  }

  reply.pos = pos
  reply.token = promptTokens[pos]
  reply.limit = effectiveMaxTokens
  return writeReply()
}

// Write the reply until it ends. In a Worker, only its next token: the following one
// is asked with a message, so a "stop" that arrived before it is read
function writeReply() {
  var reply = unfinished
  var generatedTokens = reply.tokens
  var token = reply.token

  // The limit counts the prompt and the reply
  for (
    var pos = reply.pos;
    pos < reply.limit - 1 && !reply.isStopped;
    pos = pos + 1
  ) {
    if (stepPort !== null && pos > reply.pos) {
      reply.pos = pos
      reply.token = token
      stepPort.postMessage({ type: "step" })
      return null
    }

    // With WebGL, the prefill already left the logits of the last prompt token
    if (gpu === null) {
      transformer(token, pos, true)
    } else if (pos >= state.kvCount) {
      gpuForward([token], 0, pos, 1, true)
    }
    token = sample(state.logits, temperature)

    // End of the sequence or of the turn
    if (tokenizer.endTokens.indexOf(token) >= 0) {
      break
    }

    // Track generated tokens for repeat detection
    generatedTokens.push(token)
    if (isSpecialToken(token)) {
      continue
    }

    var decoded = reply.decoder.decode(tokenToBytes(token), true)

    // Buffer newlines - only output if followed by non-end token
    if (decoded === "\n") {
      reply.newlines = reply.newlines + decoded
    } else {
      if (decoded.length > 0) {
        decoded = reply.newlines + decoded
        reply.newlines = ""
        reply.output = reply.output + decoded
        postMessage({ type: "token", token: decoded })
      }

      // Stop if the model is stuck: the last 10 tokens, 7 times in a row (check
      // every 10 steps)
      var last = generatedTokens.length - 1
      if (last >= 69 && pos % 10 === 0) {
        var r = 0
        while (
          r < 60 &&
          generatedTokens[last - r] === generatedTokens[last - r - 10]
        ) {
          r = r + 1
        }
        if (r === 60) {
          break
        }
      }
    }
  }

  // Flush any remaining bytes in the decoder
  var remaining = reply.decoder.decode()
  if (remaining.length > 0) {
    reply.output = reply.output + remaining
    postMessage({ type: "token", token: remaining })
  }

  state.logits = null
  if (gpu !== null && genScratch !== null) {
    freeBuffer(genScratch)
  }
  genScratch = null

  unfinished = null
  postMessage({ type: "complete", output: reply.output })

  return reply.output
}

// ----------------------------------------------------------------------------
// Message handler

var cbRender

function postMessage(message) {
  if (typeof self !== "undefined" && typeof self.postMessage === "function") {
    self.postMessage(message)
  }
  if (message.type === "token" && cbRender) {
    cbRender(message.token)
  }
}

// A reply that fails is ended anyway, so the chat doesn't wait for it forever: a
// space (in case it failed before sending any text) and then the end of the reply
function failReply() {
  unfinished = null
  postMessage({ type: "token", token: " " })
  postMessage({ type: "complete", output: " " })
}

function option(value, byDefault) {
  return value === undefined ? byDefault : value
}

function llama3pure(data) {
  try {
    switch (data.type) {
      case "load":
        // An option that is not given gets its default, not the one of the model
        // loaded before
        maxTokens = option(data.maxTokens, -1)
        contextSize = option(data.contextSize, 0)
        systemPrompt = option(data.systemPrompt, "You are a helpful assistant.")
        temperature = option(data.temperature, 0.8)
        topP = toFloat32(option(data.topP, 0.95))
        minP = toFloat32(option(data.minP, 0.05))
        topK = Math.floor(option(data.topK, 40))
        if (typeof data.cbRender === "function") {
          cbRender = data.cbRender
        }
        if (data.model instanceof ArrayBuffer || data.file || data.isRemote) {
          // It answers "loaded" or "error"
          unfinished = null
          openSource(data)
          loadSource(null)
        } else {
          // eslint-disable-next-line no-console
          console.log("The model parameter is required and must be an ArrayBuffer.")
        }
        break

      case "piece":
        receivePiece(data.buffer)
        break

      case "generate":
        if (ggufUint8) {
          generate(data.chatHistory)
        }
        break

      case "step":
        if (unfinished !== null) {
          writeReply()
        }
        break

      case "stop":
        if (unfinished !== null) {
          unfinished.isStopped = true
        }
        break

      default:
        break
    }
  } catch (err) {
    // eslint-disable-next-line no-console
    console.log(err)

    if (data.type === "generate" || data.type === "step") {
      // The WebGL context was lost: once per reply, the model is loaded again and the
      // reply goes on
      if (
        source !== null &&
        unfinished !== null &&
        !unfinished.isRetried &&
        isModelLost()
      ) {
        unfinished.isRetried = true
        genScratch = null
        loadSource(unfinished.chatHistory)
      } else {
        failReply()
      }
    }
  }
}

// Web Worker mode
if (typeof self !== "undefined" && typeof self.postMessage === "function") {
  self.onmessage = function (e) {
    llama3pure(e.data)
  }
  var steps = new MessageChannel()
  steps.port1.onmessage = self.onmessage
  stepPort = steps.port2
}

if (typeof module !== "undefined") {
  module.exports = llama3pure
}
