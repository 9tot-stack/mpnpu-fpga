// SPDX-License-Identifier: Apache-2.0
// JavaScript port of sw/golden.py: the bit-exact integer model of the FPGA inference.
// It decodes the same packed memory images the RTL loads, so for any input image it returns the same
// class, the same 256 region counts and the same winning logit as the hardware.
// sw/web_check.mjs checks this against the RTL test vectors in CI.

const field = (d, lo, n) => Number((d >> BigInt(lo)) & ((1n << BigInt(n)) - 1n));
const u32 = (h) => parseInt(h, 16) >>> 0;
const s32 = (h) => parseInt(h, 16) | 0;

export class Mpnpu {
  constructor(model) {
    this.lo = model.wmem0.map(u32);
    this.hi = model.wmem1.map(u32);
    this.thr = model.thr.map((h) => parseInt(h, 16));
    this.bias = model.bias.map(s32);
    this.layers = [];
    for (const h of model.layers) {
      const d = BigInt("0x" + h);
      const L = {
        mode: field(d, 0, 1), src: field(d, 1, 1), pix16: field(d, 2, 1), sink: field(d, 3, 1),
        in_w: field(d, 4, 5), pout_w: field(d, 9, 4), pout_h: field(d, 13, 4), out_c: field(d, 17, 7),
        nchunk: field(d, 24, 6), wbase: field(d, 30, 10), tbase: field(d, 40, 8), last: field(d, 48, 1),
      };
      this.layers.push(L);
      if (L.last) break;
    }
    if (this.layers.length !== 3) throw new Error("expected conv-conv-dense layer table");
    this.convW = this.layers.slice(0, 2).map((L) => this.#convLanes(L));
    this.denseW = this.#denseW(this.layers[2]);
  }

  // bit i of 64-bit weight word w
  #bit(w, i) { return i < 32 ? (this.lo[w] >>> i) & 1 : (this.hi[w] >>> (i - 32)) & 1; }

  #convLanes(L) {
    const n = L.nchunk * 64;
    return Array.from({ length: L.out_c }, (_, oc) => {
      const lanes = new Uint8Array(n);
      for (let ch = 0; ch < L.nchunk; ch++) {
        const w = L.wbase + oc * L.nchunk + ch;
        for (let i = 0; i < 64; i++) lanes[ch * 64 + i] = this.#bit(w, i);
      }
      return lanes;
    });
  }

  #denseW(L) {
    return Array.from({ length: L.out_c }, (_, j) => {
      const row = new Int32Array(L.nchunk * 8);
      for (let k = 0; k < L.nchunk; k++) {
        const w = L.wbase + j * L.nchunk + k;
        for (let i = 0; i < 8; i++) {
          const b = i < 4 ? (this.lo[w] >>> (8 * i)) & 0xff : (this.hi[w] >>> (8 * (i - 4))) & 0xff;
          row[8 * k + i] = b >= 128 ? b - 256 : b;
        }
      }
      return row;
    });
  }

  // act: {h, w, c, data: Uint8Array h*w*c (row-major, channel last)} -> pooled bits, same shape convention
  #convPool(act, lanesW, L) {
    const { h: H, w: W, c: C, data } = act;
    const oh = H - 2, ow = W - 2, nl = L.nchunk * 64, oc = L.out_c;
    const win = new Uint8Array(nl);
    const bits = new Uint8Array(oh * ow * oc);
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      win.fill(0);                                   // pad lanes: activation 0
      for (let kr = 0; kr < 3; kr++) for (let kc = 0; kc < 3; kc++) {
        const p = kr * 3 + kc, src = ((y + kr) * W + (x + kc)) * C;
        for (let c = 0; c < C; c++) win[p * C + c] = data[src + c];
      }
      for (let o = 0; o < oc; o++) {
        const wl = lanesW[o];
        let m = 0;                                   // XNOR + popcount
        for (let i = 0; i < nl; i++) m += win[i] === wl[i] ? 1 : 0;
        bits[(y * ow + x) * oc + o] = m >= this.thr[L.tbase + o] ? 1 : 0;
      }
    }
    const ph = L.pout_h, pw = L.pout_w, out = new Uint8Array(ph * pw * oc);
    for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) for (let o = 0; o < oc; o++) {
      let v = 0;                                     // binary max-pool = OR
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) v |= bits[((2 * y + dy) * ow + 2 * x + dx) * oc + o];
      out[(y * pw + x) * oc + o] = v;
    }
    return { h: ph, w: pw, c: oc, data: out };
  }

  // img: Uint8Array(784) of 0/1, row-major. Returns every intermediate the UI shows.
  infer(img) {
    const [l1, l2, l3] = this.layers;
    const a0 = { h: 28, w: 28, c: 1, data: Uint8Array.from(img) };
    const a1 = this.#convPool(a0, this.convW[0], l1);
    const a2 = this.#convPool(a1, this.convW[1], l2);
    const sr = l2.pout_h >> 1, sc = l2.pout_w >> 1;
    const rows = [[0, sr + 1], [sr, l2.pout_h]], cols = [[0, sc + 1], [sc, l2.pout_w]];
    const counts = new Int32Array(4 * a2.c);
    let r = 0;
    for (const [r0, r1] of rows) for (const [c0, c1] of cols) {
      for (let y = r0; y < r1; y++) for (let x = c0; x < c1; x++)
        for (let c = 0; c < a2.c; c++) counts[r * a2.c + c] += a2.data[(y * a2.w + x) * a2.c + c];
      r++;
    }
    const logits = this.denseW.map((row, j) => row.reduce((s, w, k) => s + w * counts[k], 0) + this.bias[j]);
    let cls = 0;
    for (let j = 1; j < logits.length; j++) if (logits[j] > logits[cls]) cls = j;   // first max wins, like the RTL
    return { cls, logits, counts, a1, a2, best: logits[cls] };
  }
}

// 98-byte packed image (pixel i = bit i%8 of byte i/8) <-> 784 bits
export function unpack(bytes) {
  const img = new Uint8Array(784);
  for (let i = 0; i < 784; i++) img[i] = (bytes[i >> 3] >> (i & 7)) & 1;
  return img;
}
export function pack(img) {
  const b = new Uint8Array(98);
  for (let i = 0; i < 784; i++) if (img[i]) b[i >> 3] |= 1 << (i & 7);
  return b;
}
export function hexToBytes(s) {
  return Uint8Array.from(s.match(/../g), (h) => parseInt(h, 16));
}
