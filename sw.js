/* حارس الحقل: يحفظ التطبيق والنموذج على الهاتف حتى يشتغل بدون إنترنت.
 * إذا غيّرتِ أي ملف (النموذج، pests.json، الصور، الأصوات) ارفعي رقم VERSION حتى تتحدث الهواتف. */
const VERSION = "haris-v1.2.17";
const CORE = [
  "./", "index.html", "app.js", "voice.js", "voice_clips.json", "pests.json", "diseases.json", "crop_aware_app.json",
  "manifest.webmanifest", "model_crop.onnx", "fonts.css", "crops_art.js",
  "fonts/IBMPlexSansArabic-400-arabic.woff2", "fonts/IBMPlexSansArabic-400-latin.woff2", "fonts/IBMPlexSansArabic-500-arabic.woff2", "fonts/IBMPlexSansArabic-500-latin.woff2", "fonts/IBMPlexSansArabic-600-arabic.woff2", "fonts/IBMPlexSansArabic-600-latin.woff2", "fonts/IBMPlexSansArabic-700-arabic.woff2", "fonts/IBMPlexSansArabic-700-latin.woff2", "fonts/ReemKufi-600-arabic.woff2", "fonts/ReemKufi-600-latin.woff2",
  "ort/ort.wasm.min.js", "ort/ort-wasm-simd-threaded.wasm", "ort/ort-wasm-simd-threaded.mjs",
  "icons/icon-192.png", "icons/icon-512.png", "icons/apple-touch-icon.png",
];
self.addEventListener("install", e => {
  e.waitUntil((async () => {
    const c = await caches.open(VERSION);
        await c.addAll(CORE.map(u => new Request(u, { cache: "reload" })));
    // ملفات اختيارية (صور مرجعية وأصوات): إذا ما موجودة ما يفشل التثبيت
    try {
      const clips = await (await fetch("voice_clips.json")).json();
      const extra = [];
      for (const g of Object.values(clips.groups || {})) for (const k of Object.keys((g && g.clips) || {})) extra.push(`audio/${k}.mp3`);
      const pests = await (await fetch("pests.json")).json();
      for (const k of Object.keys(pests.pests)) extra.push(`images/pests/${k}.jpg`);
      // موديل الأمراض (17 ميگا): نحفظه هنا حتى يشتغل بالحقل بدون إنترنت، وإذا فشل التطبيق يحمّله أول مرة يختار «مرض»
      extra.push("models_disease/model.onnx", "models_disease/classes.json");
      await Promise.all(extra.map(u => fetch(u).then(r => r.ok && c.put(u, r)).catch(() => {})));
    } catch (_) {}
    self.skipWaiting();
  })());
});
self.addEventListener("activate", e => {
  e.waitUntil((async () => {
    for (const k of await caches.keys()) if (k !== VERSION) await caches.delete(k);
    await self.clients.claim();
  })());
});
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith((async () => {
    const hit = await caches.match(e.request, { ignoreSearch: true });
    if (hit) return hit;
    try {
      const r = await fetch(e.request);
      if (r.ok && new URL(e.request.url).origin === location.origin) (await caches.open(VERSION)).put(e.request, r.clone());
      return r;
    } catch (err) {
      if (e.request.mode === "navigate") return caches.match("index.html");
      throw err;
    }
  })());
});
