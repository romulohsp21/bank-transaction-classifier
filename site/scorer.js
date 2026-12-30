// Compact TF-IDF + logistic-regression scorer: the same algorithm as btc/export.py:score_compact.
// M = exported model {classes, T, intercept, word:{ngram:[idf,k,w,k,w,...]}, char:{...}}.
function btcPre(s) { return s.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase(); }
function btcWords(t) {
  const toks = btcPre(t).match(/\b\w\w+\b/g) || [], out = [];
  for (let n = 1; n <= 2; n++) for (let i = 0; i + n <= toks.length; i++) out.push(toks.slice(i, i + n).join(" "));
  return out;
}
function btcChars(t) {
  const out = [];
  for (let w of btcPre(t).replace(/\s\s+/g, " ").split(/\s+/).filter(Boolean)) {
    w = " " + w + " ";
    for (let n = 3; n <= 5; n++) {
      let off = 0;
      out.push(w.slice(off, off + n));
      while (off + n < w.length) { off++; out.push(w.slice(off, off + n)); }
      if (off === 0) break;
    }
  }
  return out;
}
function btcScore(text, M) {
  const z = M.intercept.slice();
  for (const [grams, tab] of [[btcWords(text), M.word], [btcChars(text), M.char]]) {
    const cnt = new Map();
    for (const g of grams) if (Object.prototype.hasOwnProperty.call(tab, g)) cnt.set(g, (cnt.get(g) || 0) + 1);
    let norm = 0;
    const v = [];
    for (const [g, c] of cnt) { const x = c * tab[g][0]; v.push([g, x]); norm += x * x; }
    norm = Math.sqrt(norm);
    if (norm === 0) continue;
    for (const [g, x] of v) { const e = tab[g]; for (let i = 1; i < e.length; i += 2) z[e[i]] += e[i + 1] * x / norm; }
  }
  return z;
}
function btcProbs(z, T) {
  const m = Math.max(...z.map(v => v / T)), ex = z.map(v => Math.exp(v / T - m)), s = ex.reduce((a, b) => a + b, 0);
  return ex.map(v => v / s);
}
if (typeof module !== "undefined") module.exports = { btcScore, btcProbs, btcWords, btcChars };
