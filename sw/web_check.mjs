// SPDX-License-Identifier: Apache-2.0
// Checks the browser demo's JavaScript model (docs/mpnpu.js) against the RTL test vectors
// (tb/vectors/*.hex, produced by the Python golden model that the RTL matches bit for bit).
// Run from the project root: node sw/web_check.mjs
import { readFileSync } from "node:fs";
import { MODEL } from "../docs/model.js";
import { Mpnpu, unpack, hexToBytes } from "../docs/mpnpu.js";

const hex = (p) => readFileSync(p, "utf8").split(/\s+/).filter(Boolean);
const cls = hex("tb/vectors/tv_class.hex").map((h) => parseInt(h, 16));
const best = hex("tb/vectors/tv_best.hex").map((h) => parseInt(h, 16) | 0);
const cnt = hex("tb/vectors/tv_cnt.hex").map((h) => parseInt(h, 16));

const npu = new Mpnpu(MODEL);
let errors = 0, correct = 0;
MODEL.samples.images.forEach((s, n) => {
  const r = npu.infer(unpack(hexToBytes(s)));
  let cd = 0;
  for (let c = 0; c < 256; c++) if (r.counts[c] !== cnt[n * 256 + c]) cd++;
  if (r.cls !== cls[n] || r.best !== best[n] || cd) {
    errors++;
    console.log(`img ${n} MISMATCH: class ${r.cls} (exp ${cls[n]}) best ${r.best} (exp ${best[n]}) count-diffs ${cd}`);
  }
  if (r.cls === MODEL.samples.labels[n]) correct++;
});
const N = MODEL.samples.images.length;
console.log(`web model: ${N} images, errors vs golden: ${errors}, accuracy vs labels: ${correct}/${N}`);
console.log(errors === 0 && N > 0 ? "PASS" : "FAIL");
process.exit(errors === 0 && N > 0 ? 0 : 1);
