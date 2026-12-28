// Keeps the app on the device so it opens without internet. Your videos are never sent anywhere.
const V='keeptake-341aeaf0',BIG='keeptake-speech-3',CORE=['./','index.html','manifest.webmanifest','mediabunny.js','asr.js','ort.mjs','vocab.json','pieces.json','pieces2.json','words.json','icon-192.png','icon-512.png','icon-180.png','fonts/figtree.woff2','fonts/rubik.woff2','phone.jpg','hero.jpg','film.jpg','s1.jpg','s2.jpg','s3.jpg'];
addEventListener('install',e=>{e.waitUntil(caches.open(V).then(c=>c.addAll(CORE)).then(()=>skipWaiting()))});
addEventListener('activate',e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x.startsWith('keeptake-')&&x!==V&&x!==BIG).map(x=>caches.delete(x)))).then(()=>clients.claim()))});
addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin||/\.mp4$/.test(u.pathname)||e.request.headers.has('range'))return;
  const big=/\.(onnx|wasm)$/.test(u.pathname);
  if(e.request.mode==='navigate'){e.respondWith(fetch(e.request).catch(()=>caches.match('index.html')));return}
  e.respondWith(caches.match(e.request,{ignoreSearch:true}).then(h=>h||fetch(e.request).then(r=>{if(r.ok){const c=r.clone();e.waitUntil(caches.open(big?BIG:V).then(k=>k.put(e.request,c)))}return r})))});
