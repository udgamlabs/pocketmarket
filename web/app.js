// PocketMarket demo (CMO redesign, 11 Dec 2026). The simulation engine (init + 21-day step ONNX models, the Gaussian
// comparison, the portfolio statistics) is the R&D playground's code from 3 Dec, with the same maths and seeds; only the
// interface around it is new. Model files load from Hugging Face first, so downloads are counted there, then fall back
// to this folder. Loads and runs are counted at mcp.udgamlabs.com/count (model, outcome; no inputs).
// The ONNX runtime loads after the device check (11 Dec 2026, for phones): a real GPU gets the WebGPU build (4.8 MB
// engine), everything else the smaller CPU-only build (3.2 MB). The engine file downloads at the same time as the model,
// with progress shown in the answer box.
const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const ORT_BUILDS = {
  // size = the engine's unpacked size (pinned version, so fixed); mb = what actually crosses the network.
  webgpu: { mod: "ort.all.bundle.min.mjs", wasm: "ort-wasm-simd-threaded.jsep.wasm", size: 29520971, mb: 4.8, proxy: false },
  // CPU: the engine runs in a background worker, so the page stays responsive while it starts (slow phones).
  wasm: { mod: "ort.wasm.min.mjs", wasm: "ort-wasm-simd-threaded.wasm", size: 14848852, mb: 2.8, proxy: true },
};
let ort = null;
async function loadOrt(build, wasmBinary) {
  ort = await import(ORT_CDN + build.mod);
  ort.env.wasm.wasmPaths = ORT_CDN;
  if (wasmBinary) ort.env.wasm.wasmBinary = wasmBinary;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = !!build.proxy;
  ort.env.logLevel = "error";
}
// In worker mode the runtime moves input buffers to the worker, which empties them here; the simulation reuses some
// inputs across steps, so each run gets copies.
async function makeSession(buf, ep) {
  const sess = await ort.InferenceSession.create(buf, { executionProviders: [ep], logSeverityLevel: 3 });
  if (!ort.env.wasm.proxy) return sess;
  const run = sess.run.bind(sess);
  sess.run = (feeds, ...rest) => {
    const f = {};
    for (const k in feeds) { const t = feeds[k]; f[k] = new ort.Tensor(t.type, t.data.slice(), t.dims); }
    return run(f, ...rest);
  };
  return sess;
}

const HF_REPO = "https://huggingface.co/udgamlabs/PocketMarket";
const LOCAL = ["localhost", "127.0.0.1"].includes(location.hostname);
const MODEL_SOURCES = [`${HF_REPO}/resolve/main/`, "./models/"];
const params = new URLSearchParams(location.search);
if (params.get("mode") === "embed") document.body.classList.add("embed");

function countUse(action, ok, from) {
  try {
    const test = LOCAL || location.search.includes("count=test");
    const body = { model: "pocketmarket", lang: "en", action, outcome: ok ? "ok" : "error", channel: location.hostname.endsWith("hf.space") ? "space-web" : "site", ...(from ? { from } : {}), ...(test ? { test: true } : {}) };
    fetch("https://mcp.udgamlabs.com/count", { method: "POST", headers: { "content-type": "text/plain" }, body: JSON.stringify(body), keepalive: true, credentials: "omit" }).catch(() => {});
  } catch (_) { /* counting never breaks the demo */ }
}

// ---------- Words ----------
const ASSET_NAMES = {
  US_EQ: "US stocks (S&P 500)", US_SMALL: "US small and mid caps", INTL_EQ: "International stocks",
  US_AGG_BOND: "US bonds", UST_10Y_TR: "10-year US Treasuries", UST_2Y_TR: "2-year US Treasuries",
  BRENT_OIL: "Oil (Brent)", USD_BROAD: "US dollar", EUR_USD: "Euro", JPY_USD: "Japanese yen",
};
const ASSET_COLOURS = ["#8a4f2a", "#f5c3a5", "#fbe4d6", "#345c9e", "#9db9e6", "#dfe8f7", "#1C1B18", "#5E5C57", "#8f5e10", "#f2bd57"];

const PORTFOLIOS = [
  { id: "p6040", t: "Balanced", d: "60% US stocks, 40% US bonds. The classic mix.", w: { US_EQ: 60, US_AGG_BOND: 40 } },
  { id: "sp500", t: "All US stocks", d: "100% in the S&P 500.", w: { US_EQ: 100 } },
  { id: "growth", t: "Global stocks", d: "Half US large companies, a quarter smaller ones, a quarter international.", w: { US_EQ: 50, US_SMALL: 25, INTL_EQ: 25 } },
  { id: "allweather", t: "All-weather", d: "Stocks, long Treasuries, bonds, oil and the dollar, spread out.", w: { US_EQ: 25, UST_10Y_TR: 35, US_AGG_BOND: 20, BRENT_OIL: 10, USD_BROAD: 10 } },
  { id: "inflation", t: "Inflation-aware", d: "Stocks, short Treasuries, oil and the dollar.", w: { US_EQ: 30, UST_2Y_TR: 25, BRENT_OIL: 25, USD_BROAD: 20 } },
];

// Shock order matches the model: rate, credit, volatility, equity crash, inflation (in standard deviations).
const SCENARIOS = [
  { id: "baseline", t: "Nothing special", d: "Normal ups and downs from the starting market.", v: [0, 0, 0, 0, 0] },
  { id: "inflation", t: "Inflation and rate hikes", d: "Prices and interest rates jump, as in 2022. Stocks and bonds can fall together.", v: [2.5, 0.5, 1.0, 1.0, 2.5] },
  { id: "freeze", t: "Credit freeze", d: "Lending seizes up and fear spreads, as in late 2008. Government bonds tend to rise.", v: [-2.0, 3.0, 3.0, 2.5, -1.5] },
  { id: "vix", t: "Fear spike", d: "Markets suddenly get much jumpier.", v: [0, 1.5, 3.0, 1.5, 0] },
  { id: "eqcrash", t: "Stock crash", d: "Stocks drop sharply and the stress spreads.", v: [-1.0, 2.0, 2.5, 3.0, -0.5] },
];
const SLIDERS = [
  ["s_rate", "Interest rates (2-year yield)", -3, 3],
  ["s_cred", "Credit and funding stress", -3, 3],
  ["s_vol", "Fear and volatility", -3, 3],
  ["s_eq", "Stock crash strength", -3, 3],
  ["s_inf", "Inflation surprise", -3, 3],
];
const ANCHOR_NAMES = {
  "2026-11-30": ["Today's market", "30 Nov 2026, the latest data in the model. Stocks have been jumpy lately."],
  "2024-06-14": ["Calm times", "June 2024: low swings, steady markets."],
  "2022-06-15": ["Peak of the 2022 inflation scare", "June 2022: stocks and bonds both falling, rates rising fast."],
  "2022-01-04": ["Start of 2022", "January 2022: rates near zero, inflation about to bite."],
  "2020-03-16": ["COVID crash", "16 March 2020: one of the wildest days on record."],
  "2020-02-19": ["Just before COVID", "19 February 2020: markets at a high, calm."],
  "2013-05-22": ["Taper tantrum", "May 2013: bond markets jolted by talk of less Fed support."],
  "2008-10-15": ["Lehman panic", "15 October 2008: the depth of the financial crisis."],
};
const HORIZON_WORDS = { 21: "1 month", 63: "3 months", 126: "6 months", 252: "1 year" };

// ---------- State ----------
let anchorsPayload = null, modelMeta = null, sInit = null, sStep = null, epName = "webgpu", modelBufs = null;

// A run whose paths are all zero or not numbers came from a GPU that cannot run the model properly.
function flatResult(arr) {
  let big = 0;
  for (let i = 0; i < arr.length; i += 7) { const v = arr[i]; if (!Number.isFinite(v)) return true; const a = Math.abs(v); if (a > big) big = a; }
  return big === 0;
}
let lastSimPM = null, lastSimGauss = null, lastHorizon = 63;
let horizon = 63, portfolio = "p6040", scenario = "baseline", running = false, pending = false;
const $ = (id) => document.getElementById(id);

// ---------- Engine (from the R&D playground, unchanged maths) ----------
function mulberry32(a) {
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function fillNormals(arr, seed) {
  const rand = mulberry32(seed);
  for (let i = 0; i < arr.length; i += 2) {
    const u1 = Math.max(1e-7, rand()), u2 = rand();
    const r = Math.sqrt(-2.0 * Math.log(u1)), th = 2.0 * Math.PI * u2;
    arr[i] = r * Math.cos(th);
    if (i + 1 < arr.length) arr[i + 1] = r * Math.sin(th);
  }
}
function broadcastVec(vec, B) {
  const D = vec.length, out = new Float32Array(B * D);
  for (let b = 0; b < B; b++) out.set(vec, b * D);
  return out;
}
function broadcastMat(mat, B) {
  const D = mat.length, out = new Float32Array(B * D * D);
  for (let b = 0; b < B; b++) {
    const off = b * D * D;
    for (let i = 0; i < D; i++) for (let j = 0; j < D; j++) out[off + i * D + j] = mat[i][j];
  }
  return out;
}
function getWeights() {
  const D = anchorsPayload.assets.length, w = new Float64Array(D);
  let s = 0;
  anchorsPayload.assets.forEach((a, i) => { const v = Math.max(0, parseFloat($("w_" + a).value) || 0); w[i] = v; s += v; });
  if (s <= 1e-9) { w[0] = 1.0; return w; }
  for (let i = 0; i < D; i++) w[i] /= s;
  return w;
}
function getShockVec() {
  const vals = SLIDERS.map(([id]) => parseFloat($(id).value));
  const active = vals.some((v) => Math.abs(v) > 1e-6) ? 1.0 : 0.0;
  return [active, ...vals];
}
function computeGaussianPaths(anchor, mode, zgFull, B, H, D) {
  const mu = mode === "static" ? anchorsPayload.gauss_static_mu : anchor.gauss_roll252_mu;
  const chol = mode === "static" ? anchorsPayload.gauss_static_chol : anchor.gauss_roll252_chol;
  const out = new Float32Array(B * H * D);
  for (let b = 0; b < B; b++) for (let t = 0; t < H; t++) {
    const zBase = (b * H + t) * D;
    for (let i = 0; i < D; i++) { let acc = mu[i]; for (let j = 0; j <= i; j++) acc += chol[i][j] * zgFull[zBase + j]; out[zBase + i] = acc; }
  }
  return out;
}
function computePortfolioStats(simData, B, H, D, weights) {
  const eqI = anchorsPayload.assets.indexOf("US_EQ"), bdI = anchorsPayload.assets.indexOf("US_AGG_BOND");
  const wealth = new Float64Array(B * (H + 1)), termRet = new Float64Array(B), ret21 = new Float64Array(B);
  const mdds = new Float64Array(B), dailyPort = new Float64Array(B * H);
  let sEq = 0, sBd = 0, sEq2 = 0, sBd2 = 0, sEB = 0;
  const N = B * H, h21 = Math.min(21, H);
  for (let b = 0; b < B; b++) {
    let wCur = 100.0, peak = 100.0, maxDD = 0.0;
    wealth[b * (H + 1)] = 100.0;
    for (let t = 0; t < H; t++) {
      const base = (b * H + t) * D;
      let pr = 0.0;
      for (let j = 0; j < D; j++) if (weights[j] > 0) pr += weights[j] * (Math.exp(simData[base + j]) - 1.0);
      dailyPort[b * H + t] = pr;
      wCur = wCur * Math.max(0.01, 1.0 + pr);
      wealth[b * (H + 1) + t + 1] = wCur;
      if (wCur > peak) peak = wCur;
      const dd = 1.0 - wCur / peak;
      if (dd > maxDD) maxDD = dd;
      if (t + 1 === h21) ret21[b] = wCur / 100.0 - 1.0;
      const re = simData[base + eqI], rb = simData[base + bdI];
      sEq += re; sBd += rb; sEq2 += re * re; sBd2 += rb * rb; sEB += re * rb;
    }
    termRet[b] = wCur / 100.0 - 1.0;
    mdds[b] = maxDD;
  }
  const fan = { p1: [], p5: [], p25: [], p50: [], p75: [], p95: [], samples: [] };
  const col = new Float64Array(B);
  for (let t = 0; t <= H; t++) {
    for (let b = 0; b < B; b++) col[b] = wealth[b * (H + 1) + t];
    col.sort();
    fan.p1.push(col[Math.floor(0.01 * (B - 1))]); fan.p5.push(col[Math.floor(0.05 * (B - 1))]);
    fan.p25.push(col[Math.floor(0.25 * (B - 1))]); fan.p50.push(col[Math.floor(0.5 * (B - 1))]);
    fan.p75.push(col[Math.floor(0.75 * (B - 1))]); fan.p95.push(col[Math.floor(0.95 * (B - 1))]);
  }
  for (let k = 0; k < 8; k++) { const s = []; for (let t = 0; t <= H; t++) s.push(wealth[k * (H + 1) + t]); fan.samples.push(s); }
  function tailSummary(arr, alpha) {
    const sorted = Float64Array.from(arr).sort();
    const k = Math.max(1, Math.floor(alpha * sorted.length));
    let esSum = 0; for (let i = 0; i < k; i++) esSum += sorted[i];
    return { varVal: sorted[k - 1], esVal: esSum / k, med: sorted[Math.floor(0.5 * sorted.length)] };
  }
  const t5 = tailSummary(termRet, 0.05), t1 = tailSummary(termRet, 0.01), m21 = tailSummary(ret21, 0.05);
  const mddSorted = Float64Array.from(mdds).sort();
  const mdd95 = mddSorted[Math.floor(0.95 * (B - 1))], mdd99 = mddSorted[Math.floor(0.99 * (B - 1))];
  let meanP = 0; for (let i = 0; i < N; i++) meanP += dailyPort[i]; meanP /= N;
  let m2 = 0, m4 = 0; for (let i = 0; i < N; i++) { const d = dailyPort[i] - meanP, d2 = d * d; m2 += d2; m4 += d2 * d2; }
  const exKurt = m4 / N / Math.pow(m2 / N + 1e-12, 2) - 3.0;
  const annVol = Math.sqrt((m2 / N) * 252.0);
  const corrEB = (N * sEB - sEq * sBd) / Math.sqrt(Math.max(1e-12, (N * sEq2 - sEq * sEq) * (N * sBd2 - sBd * sBd)));
  return { fan, termRet, t5, t1, m21, mdd95, mdd99, exKurt, annVol, corrEB };
}

async function simulate() {
  const anchor = anchorsPayload.anchors[$("anchorSelect").selectedIndex];
  const H = horizon, gaussMode = $("gaussSelect").value, BH = modelMeta.block_horizon, nBlocks = Math.round(H / BH);
  const B = 1000, D = anchorsPayload.assets.length, S = anchor.state.length;
  const shockVec = getShockVec(), isShocked = shockVec[0] > 0.5;
  const zgFull = new Float32Array(B * H * D), zcFull = new Float32Array(B * H);
  fillNormals(zgFull, 202612); fillNormals(zcFull, 991234);
  const t0 = performance.now();
  const tFeeds = {
    state: new ort.Tensor("float32", broadcastVec(anchor.state, B), [B, S]),
    shock: new ort.Tensor("float32", broadcastVec(shockVec, B), [B, 6]),
    v_fast: new ort.Tensor("float32", broadcastVec(anchor.v_fast, B), [B, D]),
    R_fast: new ort.Tensor("float32", broadcastMat(anchor.R_fast, B), [B, D, D]),
    v_slow: new ort.Tensor("float32", broadcastVec(anchor.v_slow, B), [B, D]),
    R_slow: new ort.Tensor("float32", broadcastMat(anchor.R_slow, B), [B, D, D]),
    init_v: new ort.Tensor("float32", broadcastVec(anchor.init_v, B), [B, D]),
    init_Q: new ort.Tensor("float32", broadcastMat(anchor.init_Q, B), [B, D, D]),
  };
  const ir = await sInit.run(tFeeds);
  Object.values(tFeeds).forEach((t) => t.dispose?.());
  const driftBase = await ir.drift.getData(), omegaBase = await ir.omega.getData();
  const RReg = ir.R_reg, nu = ir.nu;
  let cv = ir.v0, cQ = ir.Q0;
  let ce = new ort.Tensor("float32", broadcastVec(anchor.init_e, B), [B, D]);
  let cy = new ort.Tensor("float32", broadcastVec(anchor.init_y, B), [B, D]);
  const pmOut = new Float32Array(B * H * D);
  const retScale = anchorsPayload.ret_scale, omegaLR = anchorsPayload.omega_lr, muNorm = anchorsPayload.mu_train_norm;
  for (let blk = 0; blk < nBlocks; blk++) {
    // Slow variance mean reversion after the first quarter (blocks >= 3) on unshocked runs, as in the playground
    const dStep = new Float32Array(driftBase.length), oStep = new Float32Array(omegaBase.length);
    const alphaLR = !isShocked && blk >= 3 ? Math.pow(0.5, ((blk - 2) * BH) / 63.0) : 1.0;
    for (let b = 0; b < B; b++) for (let j = 0; j < D; j++) {
      const idx = b * D + j;
      oStep[idx] = alphaLR * omegaBase[idx] + (1.0 - alphaLR) * omegaLR[j];
      dStep[idx] = driftBase[idx] + (1.0 - alphaLR) * muNorm[j];
    }
    const zgBlk = new Float32Array(B * BH * D), zcBlk = new Float32Array(B * BH), tOff = blk * BH;
    for (let b = 0; b < B; b++) {
      const srcStart = (b * H + tOff) * D;
      zgBlk.set(zgFull.subarray(srcStart, srcStart + BH * D), b * BH * D);
      const cStart = b * H + tOff;
      zcBlk.set(zcFull.subarray(cStart, cStart + BH), b * BH);
    }
    const tDrift = new ort.Tensor("float32", dStep, [B, D]), tOmega = new ort.Tensor("float32", oStep, [B, D]);
    const tZG = new ort.Tensor("float32", zgBlk, [B, BH, D]), tZC = new ort.Tensor("float32", zcBlk, [B, BH, 1]);
    const sr = await sStep.run({ drift: tDrift, omega: tOmega, R_reg: RReg, nu, cur_v: cv, cur_e: ce, cur_y: cy, cur_Q: cQ, z_gauss: tZG, z_chi: tZC });
    tDrift.dispose?.(); tOmega.dispose?.(); tZG.dispose?.(); tZC.dispose?.();
    cv.dispose?.(); ce.dispose?.(); cy.dispose?.(); cQ.dispose?.();
    const blkData = await sr.sim_blk.getData();
    sr.sim_blk.dispose?.();
    for (let b = 0; b < B; b++) for (let t = 0; t < BH; t++) {
      const src = (b * BH + t) * D, dst = (b * H + tOff + t) * D;
      for (let j = 0; j < D; j++) pmOut[dst + j] = blkData[src + j] * retScale[j];
    }
    cv = sr.next_v; ce = sr.next_e; cy = sr.next_y; cQ = sr.next_Q;
  }
  cv.dispose?.(); ce.dispose?.(); cy.dispose?.(); cQ.dispose?.();
  ir.drift.dispose?.(); ir.omega.dispose?.(); RReg.dispose?.(); nu.dispose?.();
  const ms = Math.round(performance.now() - t0);
  lastSimPM = pmOut;
  lastSimGauss = computeGaussianPaths(anchor, gaussMode, zgFull, B, H, D);
  lastHorizon = H;
  return ms;
}

// Runs one simulation at a time; a change during a run queues one more run with the latest choices.
async function run() {
  if (!sInit || !sStep) return;
  if (running) { pending = true; return; }
  running = true;
  setStatus("busy", "Playing out 1,000 futures…");
  try {
    let ms = await simulate();
    if (epName === "webgpu" && flatResult(lastSimPM) && modelBufs) {
      // Safety net: rerun on the CPU, and stay there.
      epName = "wasm";
      setStatus("busy", "Switching to your CPU…");
      sInit = await makeSession(modelBufs[0], "wasm");
      sStep = await makeSession(modelBufs[1], "wasm");
      ms = await simulate();
    }
    setStatus("ready", `1,000 futures in ${ms} ms on your device (${epName === "webgpu" ? "WebGPU" : "CPU"})`);
    $("factMs").textContent = ms < 1000 ? `${(ms / 1000).toFixed(2)} s` : `${(ms / 1000).toFixed(1)} s`;
    render();
    countUse("run", true);
  } catch (e) {
    console.error(e);
    setStatus("", "Something went wrong running the model. Try reloading the page.");
    countUse("run", false);
  } finally {
    running = false;
    if (pending) { pending = false; run(); }
  }
}

// ---------- Display ----------
function amount() { const v = parseFloat(String($("amount").value).replace(/[^0-9.]/g, "")); return v > 0 ? v : 10000; }
function money(x) {
  const a = Math.abs(x);
  const s = a >= 1e6 ? (a / 1e6).toFixed(2) + "M" : Math.round(a).toLocaleString("en-US");
  return (x < 0 ? "−$" : "$") + s;
}
const pctTxt = (v, d = 1) => (v >= 0 ? "+" : "−") + Math.abs(v * 100).toFixed(d) + "%";

function render() {
  if (!lastSimPM) return;
  const B = 1000, H = lastHorizon, D = anchorsPayload.assets.length, w = getWeights(), A = amount();
  const pm = computePortfolioStats(lastSimPM, B, H, D, w);
  const g = computePortfolioStats(lastSimGauss, B, H, D, w);
  const anchor = anchorsPayload.anchors[$("anchorSelect").selectedIndex];
  const startName = (ANCHOR_NAMES[anchor.id] || [anchor.label])[0];
  const sc = SCENARIOS.find((s) => s.id === scenario);
  $("answerKicker").textContent = `After ${HORIZON_WORDS[H]}, starting from ${startName.toLowerCase().startsWith("today") ? "today's market" : startName}${sc && scenario !== "baseline" ? `, with ${sc.t.toLowerCase()}` : scenario === "baseline" ? "" : ", with your own shock"}`;
  document.querySelector(".row.bad .label").innerHTML = `In a bad case <i>(1 in 20 futures)</i>, your ${money(A)} ends below`;
  $("vBad").textContent = money(A * (1 + pm.t5.varVal));
  $("vWorst").textContent = money(A * (1 + pm.t5.esVal));
  $("vMid").textContent = money(A * (1 + pm.t5.med));
  $("vDip").textContent = "−" + (pm.mdd95 * 100).toFixed(1) + "%";
  const gap = (g.t5.varVal - pm.t5.varVal) * A;
  const gName = $("gaussSelect").value === "static" ? "a bell-curve model fitted to 2003–2019" : "a bell-curve model fitted to the past year";
  $("compare").innerHTML = Math.abs(gap) < A * 0.002
    ? `Here the AI model and ${gName} roughly agree on the bad case (${money(A * (1 + g.t5.varVal))}).`
    : gap > 0
      ? `For comparison, ${gName} puts the bad case at <b>${money(A * (1 + g.t5.varVal))}</b>. The AI model's bad case is <b>${money(gap)} lower</b>, because it expects the bigger, clustered moves real markets have.`
      : `For comparison, ${gName} puts the bad case at <b>${money(A * (1 + g.t5.varVal))}</b>, ${money(-gap)} lower than the AI model's.`;
  drawFan(pm, g, H, A);
  drawHist(pm, g);
  const rows = [
    [`${H}-day median return`, pctTxt(pm.t5.med, 2), pctTxt(g.t5.med, 2)],
    [`${H}-day 5% VaR`, pctTxt(pm.t5.varVal, 2), pctTxt(g.t5.varVal, 2)],
    [`${H}-day 5% expected shortfall`, pctTxt(pm.t5.esVal, 2), pctTxt(g.t5.esVal, 2)],
    [`${H}-day 1% expected shortfall`, pctTxt(pm.t1.esVal, 2), pctTxt(g.t1.esVal, 2)],
    ["21-day 5% VaR", pctTxt(pm.m21.varVal, 2), pctTxt(g.m21.varVal, 2)],
    ["21-day 5% expected shortfall", pctTxt(pm.m21.esVal, 2), pctTxt(g.m21.esVal, 2)],
    ["95th percentile max drawdown", (pm.mdd95 * 100).toFixed(2) + "%", (g.mdd95 * 100).toFixed(2) + "%"],
    ["99th percentile max drawdown", (pm.mdd99 * 100).toFixed(2) + "%", (g.mdd99 * 100).toFixed(2) + "%"],
    ["Annualised volatility", (pm.annVol * 100).toFixed(2) + "%", (g.annVol * 100).toFixed(2) + "%"],
    ["Daily excess kurtosis", pm.exKurt.toFixed(2), g.exKurt.toFixed(2)],
    ["Corr(US stocks, US bonds)", pm.corrEB.toFixed(3), g.corrEB.toFixed(3)],
  ];
  $("gHead").textContent = $("gaussSelect").selectedOptions[0].textContent;
  $("proRows").innerHTML = rows.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("");
  // First result: the loading panel gives way to the answer. On phones, each choice panel shows the live answer.
  const ans = $("answer");
  if (ans.classList.contains("loading")) { ans.classList.remove("loading", "starting"); }
  document.querySelectorAll(".jump").forEach((j) => {
    j.hidden = false; j.classList.remove("busy");
    j.innerHTML = `<span>Bad case after ${HORIZON_WORDS[H]}: <b>${money(A * (1 + pm.t5.varVal))}</b></span><span>See the answer ↑</span>`;
  });
  postHeight();
}
function jumpToAnswer() {
  const a = $("answer");
  a.scrollIntoView({ behavior: "smooth", block: "start" });
  a.classList.remove("flash"); void a.offsetWidth; a.classList.add("flash");
}

function setupCanvas(c) {
  const dpr = window.devicePixelRatio || 1, r = c.getBoundingClientRect();
  c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
  const ctx = c.getContext("2d"); ctx.scale(dpr, dpr);
  return { ctx, W: r.width, C: r.height };
}
const COL = { deep: "#8a4f2a", base: "#f5c3a5", tint: "#fbe4d6", ink: "#1C1B18", graphite: "#5E5C57", rule: "#E6E3DC", muted: "#8F8A7E" };

function drawFan(pm, g, H, A) {
  const { ctx, W, C } = setupCanvas($("fan"));
  const padL = 64, padR = 12, padT = 10, padB = 26;
  const all = [...pm.fan.p5, ...pm.fan.p95, ...g.fan.p5, ...g.fan.p95, ...pm.fan.samples.flat()];
  let lo = Math.min(...all), hi = Math.max(...all);
  const span = hi - lo; lo -= span * 0.06; hi += span * 0.06;
  const x = (t) => padL + (t / H) * (W - padL - padR);
  const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (C - padT - padB);
  ctx.font = "12px Figtree, sans-serif"; ctx.fillStyle = COL.graphite; ctx.strokeStyle = COL.rule; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = lo + (i / 4) * (hi - lo), yy = y(v);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillText(money((A * v) / 100), 4, yy + 4);
  }
  ctx.strokeStyle = COL.muted; ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(padL, y(100)); ctx.lineTo(W - padR, y(100)); ctx.stroke(); ctx.setLineDash([]);
  const band = (a, b, colr) => { ctx.fillStyle = colr; ctx.beginPath(); for (let t = 0; t <= H; t++) t ? ctx.lineTo(x(t), y(b[t])) : ctx.moveTo(x(t), y(b[t])); for (let t = H; t >= 0; t--) ctx.lineTo(x(t), y(a[t])); ctx.closePath(); ctx.fill(); };
  const line = (arr, colr, w, dash = []) => { ctx.strokeStyle = colr; ctx.lineWidth = w; ctx.setLineDash(dash); ctx.beginPath(); for (let t = 0; t <= H; t++) t ? ctx.lineTo(x(t), y(arr[t])) : ctx.moveTo(x(t), y(arr[t])); ctx.stroke(); ctx.setLineDash([]); };
  band(pm.fan.p5, pm.fan.p95, "rgba(245,195,165,0.55)");
  band(pm.fan.p25, pm.fan.p75, "rgba(245,195,165,0.75)");
  pm.fan.samples.forEach((s) => line(s, "rgba(138,79,42,0.28)", 1));
  line(g.fan.p5, COL.graphite, 1.5, [5, 4]); line(g.fan.p95, COL.graphite, 1.5, [5, 4]);
  line(pm.fan.p50, COL.ink, 2.5);
  line(pm.fan.p5, COL.deep, 2.5);
  ctx.fillStyle = COL.graphite;
  const ticks = H === 21 ? [0, 5, 10, 15, 21] : [0, Math.round(H / 3), Math.round((2 * H) / 3), H];
  ticks.forEach((t) => { const lab = t === 0 ? "start" : W < 560 ? `day ${t}` : `${t} trading days`; const tw = ctx.measureText(lab).width; ctx.fillText(lab, Math.min(W - padR - tw, Math.max(padL, x(t) - tw / 2)), C - 6); });
}

function drawHist(pm, g) {
  const { ctx, W, C } = setupCanvas($("hist"));
  const padL = 12, padR = 12, padT = 8, padB = 24;
  let rMin = Math.min(...pm.termRet, ...g.termRet), rMax = Math.max(...pm.termRet, ...g.termRet);
  rMin = Math.max(-0.65, rMin * 1.05); rMax = Math.min(0.65, rMax * 1.05);
  if (rMax - rMin < 0.08) { rMin = -0.1; rMax = 0.1; }
  const bins = 40, pH = new Float64Array(bins), gH = new Float64Array(bins), bw = (rMax - rMin) / bins;
  const put = (h, r) => { h[Math.min(bins - 1, Math.max(0, Math.floor((r - rMin) / bw)))]++; };
  pm.termRet.forEach((r) => put(pH, r)); g.termRet.forEach((r) => put(gH, r));
  const peak = Math.max(...pH, ...gH, 1), barW = (W - padL - padR) / bins;
  const xOf = (r) => padL + ((r - rMin) / (rMax - rMin)) * (W - padL - padR);
  for (let i = 0; i < bins; i++) {
    const h = (pH[i] / peak) * (C - padT - padB);
    ctx.fillStyle = rMin + (i + 1) * bw <= pm.t5.varVal ? COL.deep : COL.base;
    ctx.fillRect(padL + i * barW + 1, C - padB - h, Math.max(1, barW - 2), h);
  }
  ctx.strokeStyle = COL.graphite; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.beginPath();
  for (let i = 0; i < bins; i++) { const xx = padL + (i + 0.5) * barW, yy = C - padB - (gH[i] / peak) * (C - padT - padB); i ? ctx.lineTo(xx, yy) : ctx.moveTo(xx, yy); }
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = COL.graphite; ctx.font = "12px Figtree, sans-serif";
  for (let i = 0; i <= 4; i++) { const r = rMin + (i / 4) * (rMax - rMin), lab = pctTxt(r, 0), tw = ctx.measureText(lab).width; ctx.fillText(lab, Math.min(W - padR - tw, Math.max(padL, xOf(r) - tw / 2)), C - 6); }
}

function setStatus(kind, text) {
  $("status").className = "status " + kind; $("statusText").textContent = text;
  $("runline").textContent = text;
  const busy = kind === "busy" && !$("answer").classList.contains("loading");
  $("answer").classList.toggle("busy", busy);
  document.querySelectorAll(".jump").forEach((j) => { j.classList.toggle("busy", busy); if (busy && !j.hidden) j.innerHTML = "<span>Playing out 1,000 futures…</span>"; });
}
function postHeight() { if (window.parent !== window) window.parent.postMessage({ type: "pocketmarket-height", h: document.documentElement.scrollHeight }, location.origin); }

// ---------- Controls ----------
function buildControls() {
  const assets = anchorsPayload.assets;
  // Portfolio cards with a small mix bar
  $("portfolioCards").innerHTML = PORTFOLIOS.map((p) => {
    const bar = assets.map((a, i) => (p.w[a] ? `<span style="width:${p.w[a]}%;background:${ASSET_COLOURS[i]}"></span>` : "")).join("");
    return `<button class="card${p.id === portfolio ? " on" : ""}" data-p="${p.id}"><span class="t">${p.t}</span><span class="d">${p.d}</span><span class="mixbar">${bar}</span></button>`;
  }).join("");
  // Own mix
  $("mix").innerHTML = assets.map((a, i) => `<label for="w_${a}"><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${ASSET_COLOURS[i]};margin-right:6px"></span>${ASSET_NAMES[a] || a}</label><input id="w_${a}" type="range" min="0" max="100" step="5" value="0" /><span class="pct" id="wp_${a}">0%</span>`).join("");
  setPortfolio(portfolio, false);
  $("portfolioCards").addEventListener("click", (e) => { const b = e.target.closest(".card"); if (b) { setPortfolio(b.dataset.p, true); } });
  assets.forEach((a) => $("w_" + a).addEventListener("input", () => { portfolio = "custom"; markCards(); showPcts(); render(); }));

  // Scenarios
  $("scenarioCards").innerHTML = SCENARIOS.map((s) => `<button class="card${s.id === scenario ? " on" : ""}" data-s="${s.id}"><span class="t">${s.t}</span><span class="d">${s.d}</span></button>`).join("");
  $("sliders").innerHTML = SLIDERS.map(([id, label, mn, mx]) => `<div class="slider"><label for="${id}">${label}</label><span class="v" id="${id}_v">0</span><input id="${id}" type="range" min="${mn}" max="${mx}" step="0.25" value="0" /></div>`).join("");
  $("scenarioCards").addEventListener("click", (e) => { const b = e.target.closest(".card"); if (b) setScenario(b.dataset.s); });
  SLIDERS.forEach(([id]) => {
    $(id).addEventListener("input", () => showSliders());
    $(id).addEventListener("change", () => { scenario = "custom"; markCards(); run(); });
  });

  // Start date and horizon
  const sel = $("anchorSelect");
  anchorsPayload.anchors.forEach((a) => { const o = document.createElement("option"); const n = ANCHOR_NAMES[a.id]; o.value = a.id; o.textContent = n ? `${n[0]} (${a.date})` : a.label; sel.appendChild(o); });
  const want = params.get("start"); if (want) { const i = anchorsPayload.anchors.findIndex((a) => a.id === want); if (i >= 0) sel.selectedIndex = i; }
  showAnchorNote();
  sel.addEventListener("change", () => { showAnchorNote(); run(); });
  $("horizonSeg").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    horizon = parseInt(b.dataset.h, 10);
    document.querySelectorAll("#horizonSeg button").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b); });
    run();
  });
  $("gaussSelect").addEventListener("change", run);
  document.querySelectorAll(".jump").forEach((j) => j.addEventListener("click", jumpToAnswer));
  $("amount").addEventListener("change", () => { $("amount").value = Math.round(amount()).toLocaleString("en-US"); render(); });
  window.addEventListener("resize", () => render());
}
function markCards() {
  document.querySelectorAll("#portfolioCards .card").forEach((c) => c.classList.toggle("on", c.dataset.p === portfolio));
  document.querySelectorAll("#scenarioCards .card").forEach((c) => c.classList.toggle("on", c.dataset.s === scenario));
}
function showPcts() { const w = getWeights(); anchorsPayload.assets.forEach((a, i) => { $("wp_" + a).textContent = Math.round(w[i] * 100) + "%"; }); }
function showSliders() { SLIDERS.forEach(([id]) => { const v = parseFloat($(id).value); $(id + "_v").textContent = v === 0 ? "0" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2).replace(/\.?0+$/, "") + "×"; }); }
function setPortfolio(id, rerender) {
  portfolio = id;
  const p = PORTFOLIOS.find((x) => x.id === id);
  anchorsPayload.assets.forEach((a) => { $("w_" + a).value = p.w[a] || 0; });
  markCards(); showPcts();
  if (rerender) render();
}
function setScenario(id) {
  scenario = id;
  const s = SCENARIOS.find((x) => x.id === id);
  SLIDERS.forEach(([sid], i) => { $(sid).value = s.v[i]; });
  showSliders(); markCards(); run();
}
function showAnchorNote() { const a = anchorsPayload.anchors[$("anchorSelect").selectedIndex]; $("anchorNote").textContent = (ANCHOR_NAMES[a.id] || [, ""])[1]; }

// ---------- Start ----------
// Fetch with progress: each download reports its bytes so the answer box can show one bar for all of them.
const progress = {};
function showProgress() {
  let got = 0, total = 0;
  Object.values(progress).forEach((p) => { got += p.got * p.scale; total += p.total * p.scale; });
  const pct = total ? Math.min(100, Math.round((got / total) * 100)) : 0;
  $("loaderBar").style.width = Math.max(3, pct) + "%";
  $("loaderBar").parentElement.setAttribute("aria-valuenow", pct);
  $("loaderMb").textContent = total ? `${(got / 1e6).toFixed(1)} of ${(total / 1e6).toFixed(1)} MB downloaded` : "Starting the download…";
}
// size: unpacked bytes if known (the engine arrives compressed, so its header size is not the unpacked size);
// netMB: the size to show, in network megabytes.
async function fetchBytes(url, key, size, netMB) {
  const r = await fetch(url, { credentials: "omit" });
  if (!r.ok) throw new Error(r.status + " " + url);
  const total = size || +r.headers.get("content-length") || Math.round(netMB * 1e6);
  progress[key] = { got: 0, total, scale: netMB && size ? (netMB * 1e6) / size : 1 };
  if (!r.body || !r.body.getReader) { const b = new Uint8Array(await r.arrayBuffer()); progress[key].got = total; showProgress(); return b; }
  const reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    progress[key].got = Math.min(got, progress[key].total = Math.max(total, got)); showProgress();
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
async function fetchModel(file, expectedMB) {
  for (const base of MODEL_SOURCES) {
    try {
      return { buf: await fetchBytes(base + file, file, 0, expectedMB), from: base.startsWith("https://huggingface.co") ? "hf" : "local" };
    } catch (_) { delete progress[file]; /* try the next source */ }
  }
  throw new Error("model file not found: " + file);
}
function loaderStep(n) {
  [1, 2, 3].forEach((i) => { const li = $("ls" + i); li.className = i < n ? "done" : i === n ? "now" : ""; });
  $("answer").classList.toggle("starting", n >= 2);
  if (n >= 2) $("loaderMb").textContent = n === 2 ? "Downloaded. Starting the model on your device…" : "Almost there…";
}
function loaderFail(text) {
  const a = $("answer"); a.classList.add("err"); a.classList.remove("starting");
  $("loaderTitle").textContent = text;
}

async function init() {
  anchorsPayload = await (await fetch("./anchors.json")).json();
  modelMeta = await (await fetch("./models/" + anchorsPayload.model_meta_file.split("/").pop())).json();
  const sc = params.get("scenario"); if (sc && SCENARIOS.some((s) => s.id === sc)) scenario = sc;
  const pf = params.get("portfolio"); if (pf && PORTFOLIOS.some((p) => p.id === pf)) portfolio = pf;
  const h = parseInt(params.get("months") || "", 10); if ({ 1: 21, 3: 63, 6: 126, 12: 252 }[h]) { horizon = { 1: 21, 3: 63, 6: 126, 12: 252 }[h]; document.querySelectorAll("#horizonSeg button").forEach((x) => x.classList.toggle("on", +x.dataset.h === horizon)); }
  buildControls();
  const s0 = SCENARIOS.find((s) => s.id === scenario); SLIDERS.forEach(([sid], i) => { $(sid).value = s0.v[i]; }); showSliders(); markCards();

  // WebGPU only on a real GPU that supports half precision: the model files are FP16, and a software or older adapter
  // without "shader-f16" returns flat zeros (found 11 Dec 2026 on SwiftShader). Everything else runs on the CPU.
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
  const fallbackAdapter = Boolean(adapter && (adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter));
  epName = adapter && adapter.features.has("shader-f16") && !fallbackAdapter ? "webgpu" : "wasm";
  const build = ORT_BUILDS[epName];
  try {
    // Model files (from Hugging Face, so downloads are counted there) and the engine download together.
    const [a, b, wasmBin] = await Promise.all([
      fetchModel(modelMeta.init_onnx, 2.9),
      fetchModel(modelMeta.step_onnx, 1.7),
      fetchBytes(ORT_CDN + build.wasm, "engine", build.size, build.mb).catch(() => null),
    ]);
    if (a.from === "hf") fetch(`${HF_REPO}/resolve/main/config.json`, { method: "HEAD", credentials: "omit" }).catch(() => {});
    loaderStep(2);
    setStatus("busy", "Starting the model on your device…");
    modelBufs = [a.buf, b.buf];
    await loadOrt(build, wasmBin ? wasmBin.buffer : null);
    try {
      sInit = await makeSession(a.buf, epName);
      sStep = await makeSession(b.buf, epName);
    } catch (e) {
      if (epName !== "webgpu") throw e;
      console.warn("WebGPU could not start; using the CPU", e);
      epName = "wasm";
      sInit = await makeSession(a.buf, "wasm");
      sStep = await makeSession(b.buf, "wasm");
    }
    countUse("load", true, a.from === "hf" ? "download" : undefined);
  } catch (e) {
    console.error(e);
    countUse("load", false);
    setStatus("", "The model could not load on this device. Try a recent Chrome, Edge or Safari.");
    loaderFail("The model could not load on this device. Try a recent Chrome, Edge or Safari, or reload the page.");
    return;
  }
  loaderStep(3);
  await run();
}

init().catch((e) => { console.error(e); setStatus("", "Something went wrong starting the demo. Try reloading the page."); loaderFail("Something went wrong starting the demo. Try reloading the page."); });
