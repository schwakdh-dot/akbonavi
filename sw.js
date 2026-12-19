// keeps the app usable offline after the first visit (room connection still needs the internet)
const V = 'akbonavi-v10';
const FILES = ['./', 'index.html', 'engine.js', 'songs.js', 'manifest.json', 'icon-192.png', 'icon-512.png', 'pretendard.woff2', 'lib/pdf.min.js', 'lib/pdf.worker.min.js', 'lib/peerjs.min.js', 'lib/qrcode.js', 'lib/mqtt.min.js', 'vocal.js', 'lib/yamnet.tflite', 'lib/litert/litert.js'];
self.addEventListener('install', e => { e.waitUntil(caches.open(V).then(c => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== V).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin) return;
  // network first so updates arrive, cache when offline
  e.respondWith(fetch(e.request).then(r => { const c = r.clone(); caches.open(V).then(x => x.put(e.request, c)); return r; }).catch(() => caches.match(e.request, { ignoreSearch: true })));
});
