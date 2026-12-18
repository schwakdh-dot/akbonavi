// Singing detector for the host: YAMNet (Google, Apache-2.0) run with LiteRT.js on ~1 s of sound every 0.48 s.
// Feeds tracker.onVocal(t, singingScore). Runs beside the audio callback, never inside it.
import { loadLiteRt, loadAndCompile, Tensor } from './lib/litert/litert.js';
export async function createVocal(sampleRate, onScore) {
  await loadLiteRt(new URL('./lib/litert/', import.meta.url).href);
  const model = await loadAndCompile(new URL('./lib/yamnet.tflite', import.meta.url).href, { accelerator: 'wasm' });
  // low-pass at 7 kHz (YAMNet listens up to 7.5 kHz), then resample to 16 kHz
  const taps = 63, fc = 7000 / sampleRate, h = new Float32Array(taps);
  for (let i = 0; i < taps; i++) { const n = i - (taps - 1) / 2, w = 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (taps - 1)); h[i] = (n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n)) * w; }
  const hist = new Float32Array(taps); let hp = 0;
  const ratio = sampleRate / 16000; let pos = 0, prev = 0, srcCount = 0;
  const ring = new Float32Array(16000 * 4); let w16 = 0, nextPatch = 15600, busy = false;
  return {
    push(x, t0) { // x: Float32Array at sampleRate; t0: engine time (s) of x[0]
      for (let i = 0; i < x.length; i++) {
        hist[hp] = x[i]; hp = (hp + 1) % taps;
        let y = 0; for (let k = 0, j = hp; k < taps; k++, j = (j + 1) % taps) y += h[k] * hist[j];
        // linear interpolation onto the 16 kHz grid
        while (pos <= srcCount) { const f = pos - (srcCount - 1); ring[w16 % ring.length] = prev + (y - prev) * f; w16++; pos += ratio; }
        prev = y; srcCount++;
      }
      if (w16 >= nextPatch && !busy) {
        const end = w16, seg = new Float32Array(15600);
        for (let i = 0; i < 15600; i++) seg[i] = ring[(end - 15600 + i) % ring.length];
        nextPatch = end + 7680;
        let e = 0; for (const v of seg) e += v * v; const g = 0.1 / Math.max(Math.sqrt(e / 15600), 1e-4);
        for (let i = 0; i < 15600; i++) seg[i] = Math.max(-1, Math.min(1, seg[i] * g));
        const tMid = t0 + x.length / sampleRate - 15600 / 32000;
        busy = true;
        (async () => {
          let inp, out;
          try { inp = new Tensor(seg, [15600]); out = await model.run([inp]); const a = out[0].toTypedArray(); onScore(tMid, a[24]); }
          catch (e) { console.warn('vocal', e); }
          finally { try { inp && inp.delete(); out && out.forEach(o => o.delete()); } catch (e) {} busy = false; }
        })();
      }
    }
  };
}
