// 악보내비 engine: live sound features + score-position tracker.
// Pure JS, no DOM: the same file runs in the browser (fed by an audio node) and in Node (fed by a file) for testing.
(function (root) {
'use strict';

// ---------- small FFT (radix-2, in place) ----------
function makeFFT(n) {
  const levels = Math.log2(n) | 0, cos = new Float64Array(n / 2), sin = new Float64Array(n / 2), rev = new Uint32Array(n);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
  for (let i = 0; i < n; i++) { let r = 0, x = i; for (let j = 0; j < levels; j++) { r = (r << 1) | (x & 1); x >>= 1; } rev[i] = r; }
  return function (re, im) {
    for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= n; size *= 2) {
      const half = size / 2, step = n / size;
      for (let i = 0; i < n; i += size) for (let j = i, k = 0; j < i + half; j++, k += step) {
        const l = j + half, tre = re[l] * cos[k] + im[l] * sin[k], tim = -re[l] * sin[k] + im[l] * cos[k];
        re[l] = re[j] - tre; im[l] = im[j] - tim; re[j] += tre; im[j] += tim;
      }
    }
  };
}
function hann(n) { const w = new Float64Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n); return w; }

// ---------- live features ----------
// onset envelope every ~11.6 ms (spectral flux), chroma + loudness every ~93 ms
function Features(sr, onOnset, onChroma) {
  this.sr = sr;
  this.hopO = Math.round(sr * 0.01161); this.nO = 2048;
  this.hopC = Math.round(sr * 0.09288); this.nC = 8192;
  this.buf = new Float32Array(1 << 15); this.len = 0; this.total = 0;
  this.fftO = makeFFT(this.nO); this.fftC = makeFFT(this.nC); this.wO = hann(this.nO); this.wC = hann(this.nC);
  this.prevLog = null; this.nextO = this.nO; this.nextC = this.nC;
  this.fluxHist = [];
  // chroma bin map (55 Hz .. 2100 Hz)
  this.pcOf = new Int8Array(this.nC / 2).fill(-1);
  for (let k = 1; k < this.nC / 2; k++) { const f = k * sr / this.nC; if (f >= 55 && f <= 2100) this.pcOf[k] = ((Math.round(12 * Math.log2(f / 440)) + 69) % 12 + 12) % 12; }
  this.onOnset = onOnset; this.onChroma = onChroma;
  this.reO = new Float64Array(this.nO); this.imO = new Float64Array(this.nO);
  this.reC = new Float64Array(this.nC); this.imC = new Float64Array(this.nC);
}
Features.prototype.push = function (x) {
  // append samples into a ring of the latest 32768
  for (let i = 0; i < x.length; i++) { this.buf[(this.total + i) & 32767] = x[i]; }
  this.total += x.length;
  while (this.nextO <= this.total) { this.frameO(this.nextO); this.nextO += this.hopO; }
  while (this.nextC <= this.total) { this.frameC(this.nextC); this.nextC += this.hopC; }
};
Features.prototype.frameO = function (end) {
  const n = this.nO, re = this.reO, im = this.imO, w = this.wO;
  for (let i = 0; i < n; i++) { re[i] = this.buf[(end - n + i) & 32767] * w[i]; im[i] = 0; }
  this.fftO(re, im);
  if (!this.bandOf) { // 40 log-spaced bands, 30 Hz .. 8 kHz
    this.nb = 40; this.bandOf = new Int16Array(n / 2).fill(-1);
    for (let k = 1; k < n / 2; k++) { const f = k * this.sr / n; if (f >= 30 && f < 8000) this.bandOf[k] = Math.min(39, Math.floor(40 * Math.log(f / 30) / Math.log(8000 / 30))); }
  }
  const band = new Float64Array(this.nb);
  for (let k = 1; k < n / 2; k++) { const b = this.bandOf[k]; if (b >= 0) band[b] += re[k] * re[k] + im[k] * im[k]; }
  let flux = 0;
  for (let b = 0; b < this.nb; b++) { band[b] = 10 * Math.log10(band[b] + 1e-10); if (this.prevLog) { const d = band[b] - this.prevLog[b]; if (d > 0) flux += d; } }
  this.prevLog = band;
  const h = this.fluxHist; h.push(flux); if (h.length > 16) h.shift();
  let avg = 0; for (const v of h) avg += v; avg /= h.length;
  this.onOnset(end / this.sr, Math.max(0, flux - avg));
};
Features.prototype.frameC = function (end) {
  const n = this.nC, re = this.reC, im = this.imC, w = this.wC; let e = 0;
  for (let i = 0; i < n; i++) { const s = this.buf[(end - n + i) & 32767]; re[i] = s * w[i]; im[i] = 0; if (i >= n / 2) e += s * s; }
  this.fftC(re, im);
  const c = new Float64Array(12), half = n / 2;
  if (!this.mag) this.mag = new Float64Array(half);
  const mag = this.mag; for (let k = 0; k < half; k++) mag[k] = Math.hypot(re[k], im[k]);
  const k0 = Math.floor(80 * n / this.sr), k1 = Math.floor(2100 * n / this.sr);
  for (let k = k0; k < k1; k++) {
    const m = mag[k]; if (m <= mag[k - 1] || m < mag[k + 1]) continue;       // spectral peaks only
    let loc = 0; for (let j = -12; j <= 12; j++) loc += mag[k + j]; loc /= 25; // local level (drums, noise)
    if (m < 2 * loc) continue;
    const p = this.pcOf[k]; if (p >= 0) c[p] += Math.sqrt(m - loc);
  }
  let mx = 0; for (let i = 0; i < 12; i++) mx = Math.max(mx, c[i]);
  let nrm = 0; for (let i = 0; i < 12; i++) { c[i] = Math.log1p(20 * c[i] / (mx + 1e-9)); nrm += c[i] * c[i]; }
  nrm = Math.sqrt(nrm) + 1e-9; for (let i = 0; i < 12; i++) c[i] /= nrm;
  this.onChroma(end / this.sr, c, Math.sqrt(e / (n / 2)));
};

// ---------- chords ----------
const PC = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };
function pc(n) { let v = PC[n[0]]; for (const ch of n.slice(1)) { if (ch === '#') v++; else if (ch === 'b') v--; } return ((v % 12) + 12) % 12; }
function chordVec(name) {
  const [main, bass] = name.split('/'); const m = main.match(/^([A-G][#b]?)(.*)$/); const root = pc(m[1]); const q = m[2];
  const ints = { 0: 1 };
  const minor = q.startsWith('m') && !q.startsWith('maj') && !q.startsWith('M');
  if (q.includes('sus4')) ints[5] = 0.8; else ints[minor ? 3 : 4] = 0.8;
  ints[q.includes('b5') ? 6 : 7] = 0.7;
  if (q.includes('M7') || q.includes('maj7')) ints[11] = 0.6; else if (q.includes('7')) ints[10] = 0.6;
  if (q.includes('#9')) ints[3] = 0.5;
  if (q.includes('(9)')) ints[2] = 0.4;
  const v = new Float64Array(12);
  for (const i in ints) v[(root + +i) % 12] += ints[i];
  if (bass) v[pc(bass)] += 0.7; else v[root] += 0.3;
  let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s); for (let i = 0; i < 12; i++) v[i] /= s;
  return v;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < 12; i++) s += a[i] * b[i]; return s; };

// ---------- tracker ----------
// songs: [{bpm, bars:{n:[chords]}, form:[{label, bars:[...], optional?}]}]
function Tracker(songs, opts) {
  opts = opts || {};
  const K = 3, FD = 0.09288, BETA = 9, GAPC = 0.40;
  const st = []; const add = o => { st.push(o); return st.length - 1; };
  const gapPre = add({ kind: 'gap', label: '시작 전', song: -1 });
  const blocks = []; const gapsAfter = [];
  songs.forEach((S, si) => {
    const dwell = (60 / (S.bpm || 100)) / FD; // tempo not on the sheet: the beat clock measures it when the song starts
    S.form.forEach((b, bi) => {
      const first = st.length;
      b.bars.forEach((bar, idx) => {
        const chs = S.bars[bar]; const per = 4 / chs.length;
        for (let beat = 0; beat < 4; beat++) for (let k = 0; k < K; k++)
          add({ kind: 'beat', song: si, block: bi, label: b.label, bar, idx, beat, sub: k, chord: chs[Math.floor(beat / per)], dwell: dwell / K });
      });
      blocks.push({ song: si, bi, label: b.label, optional: !!b.optional, first, last: st.length - 1, bars: b.bars });
    });
    gapsAfter.push(add({ kind: 'gap', label: si < songs.length - 1 ? '곡 사이' : '끝', song: -1 }));
  });
  const N = st.length;
  // which states are sung: from the sheet (block.lyrics), else by the section name
  const NOLYR = /^(INT|간주|OUT|전주|인트로|아웃트로|반주|후주|INTRO|OUTRO|INTER)/i;
  const lyr = st.map(x => x.kind === 'beat' && (songs[x.song].form[x.block].lyrics ?? !NOLYR.test(x.label)));
  const T = st.map(s => s.kind === 'beat' ? chordVec(s.chord) : null);
  const isGap = st.map(s => s.kind === 'gap');
  const pstay = st.map(s => s.kind === 'beat' ? 1 - 1 / s.dwell : 0);
  pstay[gapPre] = 0.985; gapsAfter.forEach((g, i) => { pstay[g] = i < gapsAfter.length - 1 ? 0.95 : 0.999; });
  const lstay = pstay.map(p => Math.log(p + 1e-12));
  const ladv = new Float64Array(N).fill(-Infinity);
  for (let i = 0; i < N - 1; i++) if (!isGap[i]) ladv[i] = Math.log(1 - pstay[i]);
  const edges = [];
  const L = Math.log;
  blocks.forEach((b, k) => {
    const Lst = b.last, a = L(1 - pstay[Lst]); ladv[Lst] = -Infinity;
    const nb = blocks[k + 1]; const sameNext = nb && nb.song === b.song;
    const songEndGap = gapsAfter[b.song];
    const nextSongFirst = blocks.find(x => x.song === b.song + 1);
    const chorus = b.label.startsWith('B'), toInter = nb && ['간주', 'OUT', 'INT'].includes(nb.label);
    if (sameNext && nb.optional) {
      edges.push([Lst, nb.first, a + L(0.45)], [Lst, songEndGap, a + L(0.40)], [Lst, b.first, a + L(0.04)]);
      if (nextSongFirst) edges.push([Lst, nextSongFirst.first, a + L(0.05)]);
      for (const back of [3, 5]) if (b.bars.length > back) edges.push([Lst, Lst - 4 * K * back + 1, a + L(0.02)]);
      const Lm = Lst - 4 * K; edges.push([Lm, nb.first, L(1 - pstay[Lm]) + L(0.20)], [Lst, Lst - 4 * K + 1, a + L(0.08)]);
    } else if (sameNext) {
      edges.push([Lst, nb.first, a + L(0.92)], [Lst, b.first, a + L(chorus ? 0.06 : 0.01)]);
      const nnb = blocks[k + 2]; if (nnb && nnb.song === b.song) edges.push([Lst, nnb.first, a + L(0.003)]); // a section skipped
      if (chorus && toInter) { const Lm = Lst - 4 * K; edges.push([Lm, nb.first, L(1 - pstay[Lm]) + L(0.25)]); }
      edges.push([Lst, Lst - 4 * K + 1, a + L(0.10)]);
    } else {
      edges.push([Lst, songEndGap, a + L(0.80)], [Lst, b.first, a + L(0.06)]);
      if (nextSongFirst) edges.push([Lst, nextSongFirst.first, a + L(0.08)]);
      for (const back of [3, 5]) if (b.bars.length > back) edges.push([Lst, Lst - 4 * K * back + 1, a + L(0.03)]);
    }
  });
  // a song can be picked up a little after its first beat (we noticed late, or the band started softly): any beat of its first 2 bars
  const enter = (g, first) => {
    edges.push([g, first, L(1 - pstay[g]) + L(0.7)]);
    for (let b = 1; b < 8; b++) edges.push([g, first + b * K, L(1 - pstay[g]) + L(0.3 / 7)]);
  };
  enter(gapPre, blocks[0].first);
  gapsAfter.forEach((g, i) => { const nf = blocks.find(x => x.song === i + 1); if (nf) enter(g, nf.first); });

  // beat ordinals for the display layer
  const keyOf = s => s.song + ':' + s.block + ':' + s.idx + ':' + s.beat; // position in the section (a bar may repeat inside one)
  const ordIdx = new Map(); const ordInfo = []; const ordl = new Float64Array(N).fill(-1);
  st.forEach((s, i) => { if (s.kind !== 'beat') return; const k = keyOf(s); if (!ordIdx.has(k)) { ordIdx.set(k, ordInfo.length); ordInfo.push({ song: s.song, block: s.block, label: s.label, bar: s.bar, beat: s.beat, chord: s.chord }); } ordl[i] = ordIdx.get(k) + s.sub / K; });
  const TT = ordInfo.map(o => chordVec(o.chord));
  const blkKey = o => o.song + ':' + o.block;
  const blkStart = {}, blkEnd = {}, labOf = {}, songFirst = {}, songLast = {};
  ordInfo.forEach((o, i) => { const b = blkKey(o); if (!(b in blkStart)) blkStart[b] = i; blkEnd[b] = i; labOf[b] = o.label; if (!(o.song in songFirst)) songFirst[o.song] = i; songLast[o.song] = i; });

  // state
  let alpha = new Float64Array(N).fill(-Infinity); alpha[gapPre] = 0;
  if (opts.anywhere) alpha.fill(-Math.log(N)); // started mid-song: could be anywhere
  if (opts.startSong) { alpha.fill(-Infinity); alpha[gapsAfter[opts.startSong - 1]] = 0; }
  const env = []; // [t, v]
  let envSorted = [], envNorm = 1, lastNormT = -1;
  const B = { P: 0, base: 0, next: 0 };
  let cur = null, song = null, counted = 0, cand = null, cnt = 0, gcnt = 0, lastSong = opts.startSong ? opts.startSong - 1 : null, cpos = 0, ct = 0, ctime = 0;
  const lvlHist = [];
  let lastT = 0, startT = -99, idleFrames = 0, beatNo = 0, lastBack = -99, hold = 0, silentRun = 0, heardMusic = false, musicLvl = 0, qcnt = 0, stopped = null, lastJump = -99, ahead = 0, behind = 0, hist = [], prevBt = null, ext = {}, pend = null;
  const chromaLog = []; // [t, X]
  const rmsHist = []; let rmsRef = 0.1, rmsFloor = 0.025;
  const events = [];
  const self = this;

  function envPeak(a, b) {
    let best = 0, bt = null;
    for (let i = env.length - 1; i >= 0; i--) { const [t, v] = env[i]; if (t < a) break; if (t <= b && v > best) { best = v; bt = t; } }
    return [bt, best / envNorm];
  }
  function beatReset(t, P) { B.base = P; B.P = P; B.next = t + P; B.wide = false; }
  // beat period of a song: from the sheet, or measured from the last ~8 s of onsets when the sheet has none
  function songPeriod(si) {
    if (songs[si].bpm) return 60 / songs[si].bpm;
    const n = Math.min(env.length, 700); if (n < 200) return 0.6;
    const v = env.slice(env.length - n).map(e => e[1]), dt = (env[env.length - 1][0] - env[env.length - n][0]) / (n - 1);
    const m = v.reduce((a, b) => a + b, 0) / n, x = v.map(a => a - m);
    let best = 0, bestP = 0.6;
    for (let bpm = 60; bpm <= 170; bpm += 1) {
      const lag = 60 / bpm / dt; const l0 = Math.floor(lag), f = lag - l0; let c = 0;
      for (let i = l0 + 1; i < n; i++) c += x[i] * (x[i - l0] * (1 - f) + x[i - l0 - 1] * f);
      c *= Math.exp(-0.5 * (Math.log(bpm / 100) / 0.4) ** 2); // mild preference for usual worship tempos
      if (c > best) { best = c; bestP = 60 / bpm; }
    }
    return bestP;
  }
  function beatUpdate(t) {
    const win = 0.2 * B.P;
    while (t >= B.next + win) {
      const [pt, pv] = envPeak(B.next - win, B.next + win);
      if (pt !== null && pv > 0.35) { const e = pt - B.next; const lo = songs[song] && !songs[song].bpm ? 0.85 : 0.92, hi = songs[song] && !songs[song].bpm ? 1.15 : 1.08; B.P = Math.min(Math.max(B.P + 0.15 * e, B.base * lo), B.base * hi); B.next += 0.5 * e + B.P; }
      else B.next += B.P;
      return;
    }
  }
  function beatChroma(a, b) {
    const v = new Float64Array(12); let n = 0;
    for (let i = chromaLog.length - 1; i >= 0; i--) { const [t, x] = chromaLog[i]; if (t < a) break; if (t <= b + 1e-6) { for (let j = 0; j < 12; j++) v[j] += x[j]; n++; } }
    if (!n && chromaLog.length) { const x = chromaLog[chromaLog.length - 1][1]; for (let j = 0; j < 12; j++) v[j] = x[j]; }
    let s = 0; for (const x of v) s += x * x; s = Math.sqrt(s) + 1e-9; for (let j = 0; j < 12; j++) v[j] /= s; return v;
  }
  const NOLYR2 = /^(INT|간주|OUT|전주|인트로|아웃트로|반주|후주|INTRO|OUTRO|INTER)/i;
  const blkLyr = b => { if (!b) return false; const [si, bi] = b.split(':').map(Number); const f = songs[si].form[bi]; return f.lyrics ?? !NOLYR2.test(f.label); };
  const blk = o => (o == null || o < 0 || o >= ordInfo.length) ? null : blkKey(ordInfo[o]);
  const nextBlk = b => { const [s, k] = b.split(':').map(Number); const nb = s + ':' + (k + 1); return nb in blkStart ? nb : null; };
  const prevBlk = b => { const [s, k] = b.split(':').map(Number); const pb = s + ':' + (k - 1); return pb in blkStart ? pb : null; };

  // singing detector (score per ~1 s patch): calibrated on this performance, only once both sung and instrumental parts were heard
  const WV = opts.vocalWeight ?? 0.3, vHist = [], vRecent = [];
  let pSing = 0.5, vConf = 0, pNow = 0.5, singRun = 0, quietRun = 0; const pHist = [];
  this.onVocal = function (t, score) {
    const v = Math.log10(Math.max(score, 1e-4));
    vRecent.push(v); if (vRecent.length > 4) vRecent.shift();
    if (cur !== null || heardMusic) { vHist.push(v); if (vHist.length > 130) vHist.shift(); }
    if (vHist.length < 20) return;
    const so = vHist.slice().sort((a, b) => a - b), p20 = so[Math.floor(so.length * 0.2)], p80 = so[Math.floor(so.length * 0.8)];
    const spread = p80 - p20, vs = vRecent.reduce((a, b) => a + b, 0) / vRecent.length;
    vConf = Math.max(0, Math.min(1, (spread - 0.6) / 0.6));
    pSing = 1 / (1 + Math.exp(-(vs - (p20 + p80) / 2) / Math.max(0.1, spread / 4)));
    const v2 = vRecent.slice(-2).reduce((a, b) => a + b, 0) / Math.min(2, vRecent.length);
    pNow = 1 / (1 + Math.exp(-(v2 - (p20 + p80) / 2) / Math.max(0.1, spread / 4)));
    pHist.push(pNow); if (pHist.length > 6) pHist.shift(); // last ~3 s: a breath between lines is not the end of singing
    singRun = pHist.filter(p => p > 0.6).length; quietRun = pHist.filter(p => p < 0.4).length;
    self.vocal = { pSing, pNow, vConf };
  };
  this.onOnset = function (t, v) {
    env.push([t, v]); if (env.length > 3000) env.splice(0, env.length - 3000);
    if (t - lastNormT > 1) { // running 99th percentile of the last ~35 s
      lastNormT = t; envSorted = env.map(e => e[1]).sort((a, b) => a - b);
      envNorm = Math.max(1e-6, envSorted[Math.floor(envSorted.length * 0.99)] || 1);
    }
  };

  this.onChroma = function (t, X, rms) {
    lastT = t;
    chromaLog.push([t, X]); if (chromaLog.length > 400) chromaLog.shift();
    // loud/quiet threshold adapts to the room: a fraction of the recent loud level
    rmsHist.push(rms); if (rmsHist.length > 1300) rmsHist.shift(); // last ~2 min
    if (rmsHist.length % 20 === 1) { const so = rmsHist.slice().sort((a, b) => a - b); rmsRef = so[Math.floor(so.length * 0.9)]; rmsFloor = so[Math.floor(so.length * 0.05)]; }
    // sound counts as music when it is well above the room's own quiet (the softest moments of the last 2 minutes),
    // however loud something was earlier: a softer next song or a phone farther away still counts
    let loud = rms > Math.max(1e-4, Math.min(2 * rmsFloor, (opts.loudFrac || 0.2) * rmsRef));
    // a silence right after music (pause, break): hold the HMM where it is for up to 30 s, so it resumes in place
    // music level: the loud end of what was heard while following a song (last ~20 s of it); forgotten after a long stop,
    // so a quieter next song (phone farther away, softer band) is judged on its own level
    if (cur !== null) { lvlHist.push(rms); if (lvlHist.length > 215) lvlHist.shift(); idleFrames = 0; }
    else if (++idleFrames > 86 && lvlHist.length) lvlHist.length = 0;
    if (lvlHist.length >= 30) { if (lvlHist.length % 10 === 0) { const so = lvlHist.slice().sort((a, b) => a - b); musicLvl = so[Math.floor(so.length * 0.85)]; } }
    else musicLvl = 0;
    const silent = musicLvl > 0 && rms < 0.25 * musicLvl;
    silentRun = silent ? silentRun + 1 : 0;
    const midSongPause = cur !== null ? cur < songLast[song] - 8 : !!(stopped && stopped.ord < songLast[stopped.song] - 8);
    if (silent && silentRun < 323 && heardMusic && midSongPause) { step(t, { kind: 'gap' }, -1, false, rms); return self.position(); }
    // 1) live HMM over the song form (forward filtering, only past sound)
    const nw = new Float64Array(N).fill(-Infinity);
    for (let i = 0; i < N; i++) nw[i] = alpha[i] + lstay[i];
    for (let i = 0; i < N - 1; i++) { const a = alpha[i] + ladv[i]; if (a > -Infinity) nw[i + 1] = lae(nw[i + 1], a); }
    for (const [a, b, l] of edges) nw[b] = lae(nw[b], alpha[a] + l);
    const vMin = Math.min(0.5 * (1 - pNow), pNow);
    let minBeat = Infinity; if (loud) for (let i = 0; i < N; i++) if (!isGap[i]) { const d = 1 - dot(T[i], X); if (d < minBeat) minBeat = d; }
    const gapLoud = Math.max(GAPC, minBeat + 0.05);
    let mx = -Infinity, arg = 0;
    for (let i = 0; i < N; i++) {
      let D = isGap[i] ? (loud ? gapLoud : 0.02) : 1 - dot(T[i], X) + (loud ? 0 : 0.6);
      if (vConf > 0) D += WV * vConf * ((lyr[i] ? 0.5 * (1 - pNow) : pNow) - vMin); // singing heard vs. sung bar (relative: never favours silence)
      nw[i] += -BETA * D; if (nw[i] > mx) { mx = nw[i]; arg = i; }
    }
    let lse = -Infinity; for (let i = 0; i < N; i++) lse = lae(lse, nw[i]);
    for (let i = 0; i < N; i++) nw[i] -= lse;
    alpha = nw;
    const s = st[arg]; self.raw = s.kind==='beat' ? [s.song,s.block,s.bar] : null;
    // 2) display: locked to the band's beat
    step(t, s, arg, loud, rms);
    return self.position();
  };
  function lae(a, b) { if (a === -Infinity) return b; if (b === -Infinity) return a; return a > b ? a + Math.log1p(Math.exp(b - a)) : b + Math.log1p(Math.exp(a - b)); }

  function step(t, s, arg, loud, rms) {
    // the music's own level while playing; when the sound falls far below it for ~2.5 s the band has stopped
    if (cur !== null) heardMusic = true;
    const quiet = musicLvl > 0 && rms < 0.25 * musicLvl;
    qcnt = quiet ? qcnt + 1 : 0;
    if (cur !== null && qcnt >= 16) {
      events.push([t, '멈춤 (소리 끊김)', ordInfo[cur].label]);
      if (song !== null && cur - songFirst[song] >= 32) lastSong = song;
      if (cur >= songLast[song] - 8) lvlHist.length = 0;
      stopped = { ord: cur, song, t, P: B.P }; cur = null; song = null; gcnt = 0; cand = null; cnt = 0;
      return;
    }
    if (musicLvl > 0) loud = rms >= 0.5 * musicLvl;
    if (s.kind !== 'beat') {
      // mid-song, while the band is still sounding, unclear chords are not a stop: keep going with the beat
      if (loud && cur !== null && song !== null && cur < songLast[song] - 8) gcnt = Math.max(0, gcnt - 1); else gcnt++;
      // stopped: a song counts as played only if it got past its first 8 bars (else it was a false start)
      const midSong = cur !== null && song !== null && cur - songFirst[song] >= 32 && cur < songLast[song] - 8;
      if (!(cur !== null && gcnt < (midSong ? 65 : 25))) { if (cur !== null) { events.push([t, '멈춤 (소리 끊김)', ordInfo[cur].label]); stopped = { ord: cur, song, t, P: B.P }; } if (song !== null && cur - songFirst[song] >= 32) lastSong = song; cur = null; song = null; }
      if (cur === null) return;
    } else gcnt = 0;
    if (cur === null) {
      if (rms < 1e-4) { cand = null; cnt = 0; return; } // no signal at all (mic off)
      const raw = ordl[arg];
      // the song just ended: its fading tail is not a new start of the same song
      if (stopped && stopped.song === s.song && stopped.ord >= songLast[s.song] - 8 && t - stopped.t < 10) { cand = null; cnt = 0; return; }
      if (cand === 'start' && Math.abs(raw - cpos - (t - ct) / (60 / songs[s.song].bpm)) < 1.5) cnt++; else { cand = 'start'; cnt = 1; cpos = raw; ct = t; }
      const firstBars = raw - songFirst[s.song] < 8;
      const justStopped = stopped && stopped.song === s.song && t - stopped.t < 15 && stopped.ord - songFirst[s.song] >= 32;
      const need = justStopped ? 6 : (lastSong !== null && s.song !== lastSong) ? (firstBars ? 6 : 18) : (opts.startNow ? 4 : 14);
      // the music must actually move forward at roughly the sheet tempo, not sit on one chord
      const moved = raw - cpos, expect = (t - ct) / (60 / songs[s.song].bpm);
      if (cnt >= need && moved >= 0.5 * expect) { stopped = null; hold = 0; startT = t; song = s.song; cur = Math.round(raw); beatReset(t, songPeriod(song)); counted = t; cand = null; cnt = 0; hist = []; prevBt = null; events.push([t, '시작', ordInfo[cur].label]); }
      return;
    }
    beatUpdate(t);
    if (t >= B.next - 1e-9 && B.next > counted + 0.5 * B.P) {
      counted = B.next; let stepN = 1; beatNo++; (self.beats = self.beats || []).push(B.next);
      // the later part of the beat carries less of the previous chord's reverb
      if (prevBt !== null) { hist.push([cur, beatChroma(prevBt + 0.4 * (t - prevBt), t)]); if (hist.length > 8) hist.shift(); }
      prevBt = t;
      if (hist.length >= 6) {
        const score = dl => { let sc = 0; for (const [c, v] of hist) { const o = c + dl; if (o >= songFirst[song] && o <= songLast[song]) sc += dot(TT[o], v); else sc -= 0.2; } return sc / hist.length; };
        const s0 = score(0), sp = score(1), sm = score(-1);
        if (sp > s0 + 0.03 && sp >= sm) { ahead++; behind = 0; } else if (sm > s0 + 0.03) { behind++; ahead = 0; } else { ahead = behind = 0; }
        if (ahead >= 2) { stepN = 2; ahead = 0; hist = hist.map(([c, v]) => [c + 1, v]); }
        else if (behind >= 2) { stepN = 0; behind = 0; hist = hist.map(([c, v]) => [c - 1, v]); }
      }
      if (hold > 0) { hold--; stepN = 0; }
      cur = Math.min(cur + stepN, songLast[song]);
      sectionEnds(t);
    }
    if (s.kind === 'beat') {
      // where the sound says we are, read in light of the song form:
      // a section is played through (usually 8-10 bars, 4 for intro/interlude/outro), so a jump to another
      // section in the middle of one is almost never real
      let tgt = Math.min(Math.max(Math.round(ordl[arg]), 0), ordInfo.length - 1);
      const cb = blk(cur), tb = blk(tgt);
      if (tb !== cb && ordInfo[tgt].song === song) { // same bar exists in the current section (A1 vs A2, B vs B): stay in this section
        for (let j = blkStart[cb]; j <= blkEnd[cb]; j++) if (ordInfo[j].bar === ordInfo[tgt].bar && ordInfo[j].beat === ordInfo[tgt].beat) { tgt = j; break; }
      }
      const otherSong = ordInfo[tgt].song !== song, otherBlk = blk(tgt) !== cb;
      if (Math.abs(tgt - cur) > 5 || otherSong) {
        if (typeof cand === 'number' && tgt >= cand - 2 && tgt <= cand + 8 + (t - ctime) / B.P) cnt++; else { cand = tgt; ctime = t; cnt = 1; }
        let need = 22, offForm = false, voiceSays = false, restartHere = false;
        if (otherBlk) {
          const nearEnd = cur >= blkEnd[cb] - 8, nearStart = cur <= blkStart[cb] + 3;
          const nb = nextBlk(cb), intoNext = nb && blk(tgt) === nb && tgt <= blkStart[nb] + 8 && cur >= blkEnd[cb] - 16;
          // the written form decides what is likely: the next section, or back to the one we just left (entered too early)
          const tb2 = blk(tgt), pb = prevBlk(cb);
          const onForm = otherSong || tb2 === nb || (tb2 === pb && nearStart);
          need = !(nearEnd || nearStart || intoNext) ? 64          // mid-section: only if it keeps saying so for ~6 s
               : onForm ? (otherSong ? 30 : 22)
               : 64;                                              // off the form (repeat a verse, skip a section): ~6 s and clear chords
          if (!onForm) offForm = true;
          // what the singing says: a sung section needs a voice, an instrumental one needs none
          if (vConf > 0.3) {
            const tL = blkLyr(tb2), cL = blkLyr(cb);
            if (tL && !cL) { if (singRun >= 4) { need = 22; voiceSays = true; } else if (quietRun >= 4 && tb2 !== nb) need = Infinity; }       // into a sung part: quickly if singing goes on over an instrumental bar; never back or off the form while nobody sings
            if (!tL && cL) { if (quietRun >= 5) { need = 22; voiceSays = true; } else if (singRun >= 3 && tb2 !== nb) need = Infinity; } // into an instrumental part: quickly if the singing has stopped; never back or off the form while someone sings
          }
        } else if (tgt < cur - 4 && t - startT < 15 && tgt - songFirst[song] < 16) { need = 14; restartHere = true; } // we started on a false start: the real first bars are now
        else if (tgt < cur - 4) need = 30;             // inside a section the band never goes back: if we are ahead, wait for the band instead (below)
        else if (Math.abs(tgt - cur) > 4) need = 30;   // a jump of more than a bar inside a section must hold ~3 s
        if (t - lastJump < 3) need = Math.max(need, 40);  // just moved: settle a moment, so it doesn't flicker
        // the jump must also fit the chords of the last beats (heard since the last move) clearly better than where we are now
        let fits = !otherSong ? hist.length >= 6 : true;
        if (cnt >= need && !otherSong && fits) {
          const d = tgt - cur, sc = dl => { let v = 0; for (const [c, x] of hist) { const o = c + dl; v += (o >= songFirst[song] && o <= songLast[song]) ? dot(TT[o], x) : -0.2; } return v / hist.length; };
          // look-alike places (e.g. bar 1 and bar 5 of a verse with the same chords) can't be told apart by sound: keep following the beat
          let same = 0, n = 0;
          for (let k = -7; k <= 0; k++) { const a = cur + k, b = tgt + k; if (a >= 0 && b >= 0) { same += dot(TT[a], TT[b]); n++; } }
          const lookAlike = n && same / n > 0.9;
          const margin = offForm ? 0.08 : Math.abs(d) > 4 ? 0.06 : 0.03;
          // when the singing tells the two apart, same-sounding chords are no reason to stay
          if (voiceSays ? sc(d) < sc(0) - 0.1 : (lookAlike || sc(d) < sc(0) + margin)) { fits = false; cand = null; cnt = 0; }
        }
        if (restartHere && cnt >= need) { fits = true; }
        if (cnt >= need && fits && !otherBlk && tgt < cur && !restartHere) {
          // ahead of the band inside a section: don't jump back, hold on the current bar until the band catches up
          hold = cur - tgt; cand = null; cnt = 0; hist = []; lastJump = t;
          events.push([t, '기다림 ' + Math.round(hold / 4) + '마디', ordInfo[cur].label]);
        } else if (cnt >= need && fits) {
          cur = tgt; cand = null; cnt = 0; hist = []; lastJump = t; if (restartHere) startT = -99; // only one restart per start
          if (otherSong) { song = ordInfo[tgt].song; beatReset(t, songPeriod(song)); counted = t; }
          events.push([t, '위치 다시 잡음', ordInfo[cur].label]);
        }
      } else { cand = null; cnt = 0; }
    }
  }
  function sectionEnds(t) {
    const cb = blk(cur), pb = cur - 1 >= 0 ? blk(cur - 1) : null;
    if (pend === null && pb && cb && pb !== cb && pb.split(':')[0] === cb.split(':')[0] && (ext[pb] || 0) < 2) {
      const last = blkEnd[pb] - 3;
      if ([0, 1].every(i => dot(TT[blkStart[cb] + i], TT[last + i]) > 0.9)) pend = { old: pb, nw: cb, j: 0 };
    } else if (pend !== null) {
      pend.j++; const j = pend.j, last = blkEnd[pend.old] - 3, ns = blkStart[pend.nw];
      if (j >= 3 && hist.length >= 2) {
        const v1 = hist[hist.length - 2][1], v2 = hist[hist.length - 1][1];
        const newsc = dot(TT[ns + j - 2], v1) + dot(TT[ns + j - 1], v2), oldsc = dot(TT[last + j - 2], v1) + dot(TT[last + j - 1], v2);
        if (newsc >= oldsc) cur = ns + j;
        else { ext[pend.old] = (ext[pend.old] || 0) + 1; cur = j < 4 ? last + j : blkEnd[pend.old]; events.push([t, '한 마디 더', labOf[pend.old]]); }
        pend = null; hist = [];
      }
    }
    if (pend === null && hist.length >= 2) {
      const p1 = hist[hist.length - 2][0], p2 = hist[hist.length - 1][0], ob = blk(p2), nb = ob ? nextBlk(ob) : null;
      if (ob && nb && labOf[ob].startsWith('B') && ['간주', 'OUT', 'INT'].includes(labOf[nb])) {
        const ns = blkStart[nb], v1 = hist[hist.length - 2][1], v2 = hist[hist.length - 1][1];
        if (p2 === blkEnd[ob] - 1) {
          if (dot(TT[ns + 2], v2) > dot(TT[p2], v2) + 0.12) { cur = ns + 3; hist = []; events.push([t, '물고 들어감', labOf[nb]]); }
        } else if (p1 === blkEnd[ob] - 1 && p2 === blkEnd[ob]) {
          if (dot(TT[ns + 2], v1) + dot(TT[ns + 3], v2) > dot(TT[p1], v1) + dot(TT[p2], v2) + 0.05) { cur = ns + 4; hist = []; events.push([t, '물고 들어감', labOf[nb]]); }
        }
      }
    }
  }
  this.position = function () {
    if (cur === null) return { playing: false, song: lastSong };
    const o = ordInfo[cur]; const b = blkKey(o);
    return { playing: true, song: o.song, block: o.block, label: o.label, bar: o.bar, beat: o.beat, blockFirst: ordInfo[blkStart[b]].bar, blockLast: ordInfo[blkEnd[b]].bar, ord: cur };
  };
  this.events = events;
  this.blocks = blocks;
  this.start = function () { opts.startNow = true; };
  // a person says where we are (tap on a bar): trust it, keep the tempo, and keep listening from there
  this.setPosition = function (si, bi, bar) {
    const key = si + ':' + bi; if (!(key in blkStart)) return false;
    let o = -1; for (let j = blkStart[key]; j <= blkEnd[key]; j++) if (ordInfo[j].bar === bar && ordInfo[j].beat === 0) { o = j; break; }
    if (o < 0) return false;
    // put the sound model there too, so it doesn't pull the display back
    alpha.fill(-Infinity); st.forEach((x, i) => { if (x.kind === 'beat' && ordl[i] >= o && ordl[i] < o + 1) alpha[i] = 0; });
    const t = lastT;
    if (song !== si) { song = si; beatReset(t, songPeriod(si)); counted = t; }
    cur = o; hist = []; prevBt = null; hold = 0; cand = null; cnt = 0; lastJump = t; stopped = null; gcnt = 0; qcnt = 0; startT = -99;
    events.push([t, '손으로 맞춤', ordInfo[o].label]);
    return true;
  };
  this._shift = function (d) { if (cur !== null) { cur = Math.min(Math.max(cur + d, songFirst[song]), songLast[song]); hist = []; } }; // test only
}

root.NaviEngine = { Features, Tracker, chordVec };
})(typeof window !== 'undefined' ? window : globalThis);
