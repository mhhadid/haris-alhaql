/* حارس الحقل: منطق التطبيق.
 * النموذج: model_crop.onnx (مخرجان: logits و features)
 * موديل الأمراض: models_disease/model.onnx (مخرج logits فقط) + classes.json، يتحمل أول مرة تختار «مرض».
 *   نفس المعالجة (Resize 255 ثم CenterCrop 224 ثم Normalize) كما في train_disease.py،
 *   والقرار softmax بين أمراض المحصول المختار فقط. أسماء الأمراض ونصائحها بـ diseases.json.
 * القواعد:  crop_aware_app.json (الطريقة، وأصناف كل محصول، وعتبة كل محصول) من crop_aware_eval.py
 * يطابق المعالجة في بايثون: Resize(255) ثم CenterCrop(224) ثم Normalize(ImageNet).
 */
"use strict";

const CONFIG = {
  VERSION: "1.2.18",
  // ← املئي هذين السطرين قبل الجلسات
  researcher: "م.م. مروة حسن حديد و م. إسراء رافع عبدالقادر",
  university: "كلية علوم الحاسوب والرياضيات/جامعة تكريت",
  study: "دراسة مجتمعية · محافظة صلاح الدين",
  researcherPanel: false,
  BLUR_MIN: 12,         // أقل من هذا: نطلب إعادة التصوير (يمكن المتابعة)
  HIGH_CONF: 0.8,       // فوقها: «ثقة عالية»، وتحتها: «على الأغلب»
  DISEASE_MIN_CONF: 0.6, // الأمراض: تحتها «ما متأكد، صوّر ورقة ثانية» (قيمة مؤقتة، موديل الأمراض ما بيه رفض للمجهول)
  IMG: 224, RESIZE: 255,
  MEAN: [0.485, 0.456, 0.406], STD: [0.229, 0.224, 0.225],
  THUMBS_KEEP: 150,
};

const CROPS = {
  wheat: '<svg viewBox="0 0 48 48" fill="none" stroke="#9A6A12" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M24 44V10"/><path d="M24 14c-4-1-6-4-6-8 4 1 6 4 6 8zM24 14c4-1 6-4 6-8-4 1-6 4-6 8zM24 23c-4-1-6-4-6-8 4 1 6 4 6 8zM24 23c4-1 6-4 6-8-4 1-6 4-6 8zM24 32c-4-1-6-4-6-8 4 1 6 4 6 8zM24 32c4-1 6-4 6-8-4 1-6 4-6 8z"/></svg>',
  corn: '<svg viewBox="0 0 48 48" fill="none" stroke="#9A6A12" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M24 6c5 0 8 7 8 18s-3 18-8 18-8-7-8-18 3-18 8-18z"/><path d="M20 14h8M19 21h10M19 28h10M20 35h8"/><path d="M16 30c-6 2-8 8-8 12 5-1 9-4 11-8M32 30c6 2 8 8 8 12-5-1-9-4-11-8" stroke="#3F5A2A"/></svg>',
  potato: '<svg viewBox="0 0 48 48" fill="none" stroke="#8A5A2B" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 26c-2-9 5-16 14-16s14 6 12 15-9 14-17 13-8-5-9-12z"/><circle cx="20" cy="20" r="1.2" fill="#8A5A2B"/><circle cx="29" cy="18" r="1.2" fill="#8A5A2B"/><circle cx="25" cy="29" r="1.2" fill="#8A5A2B"/><circle cx="33" cy="28" r="1.2" fill="#8A5A2B"/></svg>',
  tomato: '<svg viewBox="0 0 48 48" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="24" cy="27" r="14" stroke="#B5402A"/><path d="M24 13V8" stroke="#3F5A2A"/><path d="M24 13c-3-3-7-3-9-1 3 2 6 2 9 1zM24 13c3-3 7-3 9-1-3 2-6 2-9 1z" stroke="#3F5A2A"/></svg>',
  palm: '<svg viewBox="0 0 48 48" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M24 44c0-10 1-20 0-28" stroke="#8A5A2B"/><path d="M24 16c-4-6-11-7-16-4M24 16c4-6 11-7 16-4M24 16c-6-2-12 1-15 6M24 16c6-2 12 1 15 6M24 16c0-5 2-9 5-11" stroke="#3F5A2A"/></svg>',
  citrus: '<svg viewBox="0 0 48 48" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="24" cy="26" r="14" stroke="#C98A2B"/><path d="M24 26v-9M24 26l8 5M24 26l-8 5" stroke="#C98A2B"/><path d="M24 12c2-4 6-5 9-4-2 3-5 5-9 4z" stroke="#3F5A2A"/></svg>',
  alfalfa: '<svg viewBox="0 0 48 48" fill="none" stroke="#3F5A2A" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M24 44V24"/><path d="M24 24c-2-7-9-9-12-6 1 5 7 8 12 6zM24 24c2-7 9-9 12-6-1 5-7 8-12 6zM24 24c-4-5-3-12 0-15 3 3 4 10 0 15z"/></svg>',
  onion: '<svg viewBox="0 0 48 48" fill="none" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M24 16c-9 6-12 12-10 18 2 5 6 8 10 8s8-3 10-8c2-6-1-12-10-18z" stroke="#8E4E7A"/><path d="M24 16v8M20 42c-2-6-2-12 1-17M28 42c2-6 2-12-1-17" stroke="#8E4E7A"/><path d="M24 16c-1-4 0-8 2-10M24 16c2-3 5-5 8-5" stroke="#3F5A2A"/></svg>',
};
const CROP_ORDER = ["wheat", "corn", "potato", "tomato", "palm", "citrus", "alfalfa", "onion"];
if (window.CROP_ART) Object.assign(CROPS, window.CROP_ART);   // أيقونات ملونة مرسومة

const $ = id => document.getElementById(id);
const S = {
  app: null, pests: null, session: null, crop: localStorage.getItem("crop") || "",
  last: null, busy: false, cropReturn: "s-home",
  kind: "pest",                       // pest | disease
  D: null, dis: null, dclasses: null, // diseases.json، جلسة موديل الأمراض، أصنافه
};
const cropDiseases = c => (S.dclasses || []).map((k, i) => [k, i]).filter(([k]) => k.startsWith(c + "_"));
const hasDiseases = c => !!(S.D && S.D.crops && S.D.crops.includes(c));

/* ---------- واجهة ---------- */
function show(id) {
  document.querySelectorAll(".screen").forEach(s => s.classList.toggle("on", s.id === id));
  const nav = ["s-crop", "s-kind", "s-home", "s-history", "s-settings", "s-result"].includes(id);
  $("nav").classList.toggle("on", nav);
  document.querySelectorAll("#nav button").forEach(b => b.classList.toggle("on", b.dataset.go === id));
  window.scrollTo(0, 0);
  if (id === "s-history") renderHistory();
  if (id === "s-kind") renderKind();
  if (id === "s-home") setHomeMode();
}
function toast(msg, ms = 2600) {
  const t = $("toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = "none"), ms);
}
function modal(html) { $("modal-card").innerHTML = html; $("modal").classList.add("on"); }
function closeModal() { $("modal").classList.remove("on"); }
// نسبة النموذج (احتمال softmax بين آفات المحصول) تظهر للباحثة فقط إذا شغّلت المفتاح بالإعدادات
const pctLine = d => localStorage.getItem("show_pct") === "1"
  ? `<span class="pct">نسبة النموذج: <bdi dir="ltr">${(d.confidence * 100).toFixed(1)}%</bdi> · للباحثة فقط</span>` : "";
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* ---------- التحميل ---------- */
async function fetchWithProgress(url, onp) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + " " + r.status);
  const total = +r.headers.get("content-length") || 0;
  if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length; onp(got / total);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function load() {
  $("credit").innerHTML = `الباحثتان: ${esc(CONFIG.researcher)} · ${esc(CONFIG.university)}<br>${esc(CONFIG.study)}`;
  $("about").innerHTML = `<b>حول التطبيق</b><br>حارس الحقل ${CONFIG.VERSION}، جزء من دراسة مجتمعية للباحثتين: ${esc(CONFIG.researcher)} · ${esc(CONFIG.university)}.<br>`
    + `الصور ما تُرسل لأي جهة، والتحليل يصير داخل الهاتف. النتيجة إرشادية، ويجب مراجعة المرشد الزراعي قبل استخدام أي مبيد.`;
  try {
    const [app, pests, D] = await Promise.all([
      fetch("crop_aware_app.json").then(r => r.json()),
      fetch("pests.json").then(r => r.json()),
      fetch("diseases.json").then(r => r.json()).catch(() => null),   // إذا ما موجود: الآفات تبقى تشتغل
    ]);
    S.app = app; S.pests = pests; S.D = D;
    S.protos = app.prototypes ? app.prototypes.map(v => Float32Array.from(v)) : null;
    Voice.init({ clipsUrl: "voice_clips.json", highConf: CONFIG.HIGH_CONF, onSpeaking: on =>
      document.querySelectorAll(".spk").forEach(b => b.classList.toggle("speaking", on)) });
    $("loadmsg").textContent = "تحميل النموذج… (أول مرة فقط)";
    ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
    ort.env.wasm.numThreads = 1;
    const bytes = await fetchWithProgress("model_crop.onnx", p => ($("loadbar").style.width = Math.round(p * 90) + "%"));
    S.session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    // تشغيل تجريبي حتى تكون أول صورة سريعة
    const z = new ort.Tensor("float32", new Float32Array(3 * CONFIG.IMG * CONFIG.IMG), [1, 3, CONFIG.IMG, CONFIG.IMG]);
    await S.session.run({ input: z });
    $("loadbar").style.width = "100%";
    $("loadmsg").textContent = "جاهز ✓ يعمل بدون إنترنت";
    $("btn-start").disabled = false;
  } catch (e) {
    console.error(e);
    $("loadmsg").textContent = "ما گدرنا نحمّل النموذج. تأكد من الإنترنت أول مرة، وافتح التطبيق مرة ثانية.";
  }
}

/* ---------- موديل الأمراض (يتحمل أول مرة فقط) ---------- */
async function loadDisease() {
  if (S.dis) return true;
  if (!S.D) { toast("ملف الأمراض ما تحمّل. افتح التطبيق مرة ثانية وأنت متصل بالإنترنت."); return false; }
  modal(`<h2>تحميل فحص الأمراض…</h2><p class="muted">أول مرة فقط، بعدين يشتغل بدون إنترنت.</p>
    <div class="bar" aria-hidden="true"><i id="dbar"></i></div>`);
  try {
    const [classes, bytes] = await Promise.all([
      fetch(S.D.classes_url).then(r => { if (!r.ok) throw new Error("classes " + r.status); return r.json(); }),
      fetchWithProgress(S.D.model_url, p => { const b = $("dbar"); if (b) b.style.width = Math.round(p * 95) + "%"; }),
    ]);
    const ses = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    const z = new ort.Tensor("float32", new Float32Array(3 * CONFIG.IMG * CONFIG.IMG), [1, 3, CONFIG.IMG, CONFIG.IMG]);
    const o = await ses.run({ input: z });
    if (o.logits.data.length !== classes.length) throw new Error("عدد الأصناف ما يطابق الموديل");
    S.dclasses = classes; S.dis = ses;
    closeModal();
    return true;
  } catch (e) {
    console.error(e); closeModal();
    toast("ما گدرنا نحمّل فحص الأمراض. تأكد من الإنترنت وجرّب مرة ثانية.", 4000);
    return false;
  }
}
function renderKind() {
  const n = $("kind-dnote"); if (!n || !S.app) return;
  n.textContent = hasDiseases(S.crop) ? "" : "مو متوفر بعد لهذا الزرع";
  n.style.display = n.textContent ? "block" : "none";
}
function setHomeMode() {
  if (S.kind === "disease" && !(S.dis && hasDiseases(S.crop))) S.kind = "pest";
  const dis = S.kind === "disease", txt = dis ? S.D.home : null;
  $("home-title").textContent = dis ? txt.title : "شنو الحشرة اللي على زرعك؟";
  $("home-desc").textContent = dis ? txt.desc : "صوّر الورقة أو الحشرة عن قرب، ونخبرك باسم الآفة وطريقة التعامل معها.";
  $("cam-label").textContent = dis ? txt.camera : "صوّر الآفة";
  $("home-tip").textContent = dis ? txt.tip : "للحصول على أدق نتيجة: صوّر بضوء النهار، وقرّب الكاميرا حتى تملأ الحشرة الصورة.";
}

/* ---------- المحاصيل ---------- */
function renderCrops() {
  $("cropgrid").innerHTML = CROP_ORDER.filter(c => S.app.crops[c]).map(c =>
    `<button class="cropbtn${c === S.crop ? " sel" : ""}" data-crop="${c}">${CROPS[c] || ""}<span>${esc(S.app.crops[c].ar)}</span></button>`).join("");
}
function renderCropRow() {
  const c = S.app.crops[S.crop];
  $("croprow").innerHTML = `${CROPS[S.crop] || ""}<b>${esc(c ? c.ar : "")}</b><button class="chip" id="btn-change">تغيير</button>`;
  $("btn-change").onclick = () => openCrop("s-home");
}
function openCrop(ret) {
  S.cropReturn = ret; renderCrops();
  $("crop-back").hidden = !S.crop;
  show("s-crop");
}

/* ---------- معالجة الصورة ---------- */
async function decode(file) {
  // بدون تحويل ألوان حتى تطابق البكسلات ما يقرأه PIL في بايثون
  try { return await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none", premultiplyAlpha: "none" }); }
  catch (_) {
    const url = URL.createObjectURL(file);
    const img = new Image(); img.src = url; await img.decode(); return img;
  }
}
function canvasOf(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }
const roundHalfEven = x => { const f = Math.floor(x), d = x - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };

/* نسخة طبق الأصل من PIL Image.resize(BILINEAR) (الفلتر المثلثي مع التنعيم، وحساب بالأعداد الصحيحة 22 بت) */
function pilCoeffs(inSize, outSize) {
  const scale = inSize / outSize, fs = Math.max(scale, 1), support = fs, ss = 1 / fs;
  const ksize = Math.ceil(support) * 2 + 1, bounds = new Int32Array(outSize * 2), kk = new Int32Array(outSize * ksize);
  const w = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize; xmax -= xmin;
    let total = 0;
    for (let x = 0; x < xmax; x++) { const t = Math.abs((x + xmin - center + 0.5) * ss); const v = t < 1 ? 1 - t : 0; w[x] = v; total += v; }
    for (let x = 0; x < ksize; x++) {
      const v = x < xmax && total !== 0 ? w[x] / total : 0;
      kk[xx * ksize + x] = Math.trunc(v < 0 ? -0.5 + v * 4194304 : 0.5 + v * 4194304);
    }
    bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}
const clip8 = v => { v = Math.floor(v / 4194304); return v < 0 ? 0 : v > 255 ? 255 : v; };   // >> 22
function pilResize(src, sw, sh, dw, dh) {          // src: RGB Uint8 (3 قنوات)
  let cur = src, cw = sw;
  if (dw !== sw) {                                   // أفقي أولًا مثل PIL
    const { bounds, kk, ksize } = pilCoeffs(sw, dw), out = new Uint8Array(dw * sh * 3);
    for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) {
      const xmin = bounds[x * 2], xmax = bounds[x * 2 + 1], k = x * ksize;
      let r = 2097152, g = 2097152, b = 2097152;
      for (let i = 0; i < xmax; i++) { const o = (y * sw + xmin + i) * 3, c = kk[k + i]; r += cur[o] * c; g += cur[o + 1] * c; b += cur[o + 2] * c; }
      const d = (y * dw + x) * 3; out[d] = clip8(r); out[d + 1] = clip8(g); out[d + 2] = clip8(b);
    }
    cur = out; cw = dw;
  }
  if (dh !== sh) {
    const { bounds, kk, ksize } = pilCoeffs(sh, dh), out = new Uint8Array(cw * dh * 3);
    for (let y = 0; y < dh; y++) {
      const ymin = bounds[y * 2], ymax = bounds[y * 2 + 1], k = y * ksize;
      for (let x = 0; x < cw; x++) {
        let r = 2097152, g = 2097152, b = 2097152;
        for (let i = 0; i < ymax; i++) { const o = ((ymin + i) * cw + x) * 3, c = kk[k + i]; r += cur[o] * c; g += cur[o + 1] * c; b += cur[o + 2] * c; }
        const d = (y * cw + x) * 3; out[d] = clip8(r); out[d + 1] = clip8(g); out[d + 2] = clip8(b);
      }
    }
    cur = out;
  }
  return cur;
}
function prepare(src) {
  // الصور الكبيرة جدًا (فوق 16 ميگابكسل) نصغّرها للنصف أولًا حتى ما يتعطل الهاتف
  let W = src.width, H = src.height, base = src;
  while (W * H > 16e6) { const c = canvasOf(Math.round(W / 2), Math.round(H / 2)); c.getContext("2d").drawImage(base, 0, 0, c.width, c.height); base = c; W = c.width; H = c.height; }
  const c0 = canvasOf(W, H), x0 = c0.getContext("2d", { willReadFrequently: true }); x0.drawImage(base, 0, 0);
  const rgba = x0.getImageData(0, 0, W, H).data, rgb = new Uint8Array(W * H * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  const short = Math.min(W, H), long = Math.max(W, H);
  const nl = Math.floor(CONFIG.RESIZE * long / short);       // مثل torchvision.Resize(255)
  const rw = W <= H ? CONFIG.RESIZE : nl, rh = W <= H ? nl : CONFIG.RESIZE;
  const px = pilResize(rgb, W, H, rw, rh);
  const left = roundHalfEven((rw - CONFIG.IMG) / 2), top = roundHalfEven((rh - CONFIG.IMG) / 2);   // مثل CenterCrop
  const N = CONFIG.IMG, n = N * N, t = new Float32Array(3 * n), gray = new Float32Array(n);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const i = y * N + x, o = ((y + top) * rw + x + left) * 3, R = px[o], G = px[o + 1], B = px[o + 2];
    t[i] = (R / 255 - CONFIG.MEAN[0]) / CONFIG.STD[0];
    t[n + i] = (G / 255 - CONFIG.MEAN[1]) / CONFIG.STD[1];
    t[2 * n + i] = (B / 255 - CONFIG.MEAN[2]) / CONFIG.STD[2];
    gray[i] = 0.299 * R + 0.587 * G + 0.114 * B;
  }
  // وضوح الصورة: تباين لابلاس
  let s = 0, s2 = 0, k = 0;
  for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) {
    const i = y * N + x, v = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - N] - gray[i + N];
    s += v; s2 += v * v; k++;
  }
  return { tensor: t, sharpness: s2 / k - (s / k) ** 2 };
}
function thumb(src, size) {
  const s = Math.min(src.width, src.height), c = canvasOf(size, size), x = c.getContext("2d");
  x.imageSmoothingQuality = "high";
  x.drawImage(src, (src.width - s) / 2, (src.height - s) / 2, s, s, 0, 0, size, size);
  return c.toDataURL("image/jpeg", size > 200 ? 0.85 : 0.6);
}

/* ---------- القرار (مطابق لـ crop_aware_eval.py) ---------- */
function logsumexp(a) { const m = Math.max(...a); return m + Math.log(a.reduce((s, v) => s + Math.exp(v - m), 0)); }
function decide(logits, feats, cropKey) {
  const cfg = S.app.crops[cropKey], idx = cfg.class_idx, lg = idx.map(i => logits[i]);
  const lse = logsumexp(lg), probs = lg.map(v => Math.exp(v - lse));
  let top = 0; for (let j = 1; j < lg.length; j++) if (lg[j] > lg[top]) top = j;
  const order = probs.map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]);
  const msp = probs[top], maxlogit = lg[top];
  let proto = -Infinity;
  if (S.protos && feats) for (const i of idx) {
    const p = S.protos[i]; let d = 0; for (let q = 0; q < p.length; q++) d += p[q] * feats[q];
    if (d > proto) proto = d;
  }
  const kind = cfg.score;
  const score = kind === "msp" ? msp : kind === "maxlogit" ? maxlogit : kind === "energy" ? lse
    : kind === "proto" ? proto
    : (msp - cfg.msp_mean) / cfg.msp_std + (proto - cfg.proto_mean) / cfg.proto_std;   // fused
  const guess = S.app.classes[idx[top]];
  const ok = score >= cfg.threshold;
  return {
    guess, score, threshold: cfg.threshold, confidence: msp,
    status: !ok ? "unknown" : guess === "healthy" ? "healthy" : "pest",
    pest: ok ? guess : "",
    top2: order[1] ? S.app.classes[idx[order[1][1]]] : "", top2_conf: order[1] ? order[1][0] : 0,
  };
}

/* ---------- قرار الأمراض: softmax بين أمراض المحصول المختار فقط ---------- */
function decideDisease(logits, cropKey) {
  const pairs = cropDiseases(cropKey), lg = pairs.map(([, i]) => logits[i]);
  const lse = logsumexp(lg), probs = lg.map(v => Math.exp(v - lse));
  const order = probs.map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]);
  const top = order[0][1], key = pairs[top][0], conf = probs[top];
  const ok = conf >= CONFIG.DISEASE_MIN_CONF, healthy = key.endsWith("_healthy");
  return {
    kind: "disease", guess: key, score: conf, threshold: CONFIG.DISEASE_MIN_CONF, confidence: conf,
    status: !ok ? "unknown" : healthy ? "healthy" : "disease",
    disease: ok ? key : "", pest: "",
    top2: order[1] ? pairs[order[1][1]][0] : "", top2_conf: order[1] ? order[1][0] : 0,
  };
}

/* ---------- الفحص ---------- */
async function onFile(file, fromCamera) {
  if (!file || S.busy) return;
  const sessionOn = localStorage.getItem("session_on") === "1";
  const card = $("in-card").value.trim();
  if (sessionOn && !card) { toast("اكتبي رقم البطاقة أولًا"); $("in-card").focus(); return; }
  S.busy = true;
  try {
    const bmp = await decode(file);
    const big = thumb(bmp, 640);
    $("scan-img").src = big; show("s-scan");
    const t0 = performance.now();
    const { tensor, sharpness } = prepare(bmp);
    if (sharpness < CONFIG.BLUR_MIN) {
      const go = await askBlurry();
      if (!go) { show("s-home"); return; }
      S.forced = true;
    } else S.forced = false;
    const dis = S.kind === "disease";
    const input = { input: new ort.Tensor("float32", tensor, [1, 3, CONFIG.IMG, CONFIG.IMG]) };
    const out = await (dis ? S.dis : S.session).run(input);
    const logits = Array.from(out.logits.data), feats = out.features ? out.features.data : null;
    const d = dis ? decideDisease(logits, S.crop) : { kind: "pest", ...decide(logits, feats, S.crop) };
    const ms = Math.round(performance.now() - t0);
    await new Promise(r => setTimeout(r, Math.max(0, 900 - ms)));   // حتى يلاحظ المزارع خطوة الفحص
    const entry = {
      time: new Date().toISOString(), participant: localStorage.getItem("participant") || "",
      card: sessionOn ? card : "", crop: S.crop, guess: d.guess, status: d.status, pest: d.pest,
      confidence: d.confidence.toFixed(4), score: d.score.toFixed(4), threshold: d.threshold.toFixed(4),
      method: dis ? "disease_msp" : S.app.method, forced: S.forced ? "true" : "false", sharpness: sharpness.toFixed(1), ms: String(ms),
      image_name: fromCamera ? "camera" : (file.name || ""), top2: d.top2, top2_conf: d.top2_conf.toFixed(4),
      app_version: CONFIG.VERSION, kind: d.kind, disease: d.disease || "",
    };
    saveEntry(entry, thumb(bmp, 96));
    if (sessionOn) $("in-card").value = "";
    S.last = { ...d, img: big };
    renderResult(S.last); show("s-result");
  } catch (e) {
    console.error(e); show("s-home"); toast("صار خطأ بقراءة الصورة. جرّب صورة ثانية.");
  } finally { S.busy = false; }
}
function askBlurry() {
  return new Promise(res => {
    modal(`<h2>الصورة مو واضحة</h2><p class="muted">صوّر مرة لخ، وقرّب الكاميرا شوية، وخلّي الضوء زين.</p>
      <button class="big b-green" id="m-retake">صوّر مرة لخ</button><button class="big b-plain" id="m-go">كمّل بنفس الصورة</button>`);
    $("m-retake").onclick = () => { closeModal(); res(false); };
    $("m-go").onclick = () => { closeModal(); res(true); };
  });
}

/* ---------- النتيجة ---------- */
function renderDisease(d) {
  const crop = S.app.crops[S.crop] ? S.app.crops[S.crop].ar : "";
  if (d.status === "unknown") {
    const g = S.D.diseases[d.guess];
    const hint = localStorage.getItem("show_pct") === "1" && g
      ? `<span class="pct">أقرب احتمال: ${esc(g.ar)} <bdi dir="ltr">${(d.confidence * 100).toFixed(1)}%</bdi> · للباحثة فقط</span>` : "";
    $("res-body").innerHTML = `
      <div class="card verdict mt"><div class="qmark" aria-hidden="true">?</div><div class="t"><small>غير متأكد</small><h1 style="font-size:24px">صوّر ورقة ثانية بوضوح</h1>${hint}</div></div>
      <div class="card tip mt" style="color:var(--ink)"><svg viewBox="0 0 24 24" fill="none" stroke="#9A6A12" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/></svg>
      <span>ما گدرت أتأكد من مرض ${esc(crop)} بهاي الصورة. صوّر ورقة وحدة مصابة من قريب، بضوء النهار، وخلّيها تملأ الصورة. <b>لا ترش أي شي</b>، وإذا البقع تزيد راجع المرشد الزراعي وخذ وياك الصورة.</span></div>`;
    return;
  }
  const p = S.D.diseases[d.disease] || { ar: d.disease, sci: "", manage: [] };
  const list = a => `<ul class="dots">${(a || []).map(x => `<li>${esc(x)}</li>`).join("")}</ul>`;
  if (d.status === "healthy") {
    $("res-body").innerHTML = `
      <div class="card verdict mt"><div class="t"><small>النتيجة</small><h1>${esc(p.ar)}</h1>${pctLine(d)}</div></div>
      <div class="card mt">${list(p.manage)}</div>`;
    return;
  }
  const high = d.confidence >= CONFIG.HIGH_CONF;
  $("res-body").innerHTML = `
    <div class="card verdict mt">
      <div class="t"><small>المرض المكتشف</small><h1>${esc(p.ar)}</h1>${p.sci ? `<i>${esc(p.sci)}</i>` : ""}${pctLine(d)}</div>
      <div class="level ${high ? "lv-high" : "lv-mid"}">${high ? "ثقة عالية" : "على الأغلب"}</div>
    </div>
    <div class="card mt">
      <div class="head"><b>طريقة التعامل</b></div>
      ${p.signs && p.signs.length ? `<p class="sm" style="margin:0 0 4px"><b>علامات الإصابة</b></p>${list(p.signs)}` : ""}
      <div class="tabs" role="tablist" style="grid-template-columns:none;grid-auto-flow:column;grid-auto-columns:1fr"><button class="on" data-tab="nat" role="tab">طريقة التعامل</button>${p.prevent && p.prevent.length ? `<button data-tab="prev" role="tab">الوقاية</button>` : ""}<button data-tab="chem" role="tab">علاج كيميائي</button></div>
      <div id="tab-nat">${list(p.manage)}</div>
      <div id="tab-prev" hidden>${list(p.prevent)}</div>
      <div id="tab-chem" hidden>${p.chem_note ? `<p class="muted sm" style="margin:0 0 4px">${esc(p.chem_note)}</p>` : ""}
        ${p.chemical && p.chemical.length ? `<p class="muted sm" style="margin:0 0 4px">المادة الفعالة فقط.</p>${list(p.chemical)}
        <div class="warnbox">الجرعة والاسم التجاري من المرشد الزراعي قبل أي رش، والتزم بفترة الأمان قبل الحصاد المكتوبة على العبوة.</div>` : ""}</div>
      ${p.report ? `<div class="report">⚠ أبلغ مديرية الزراعة عن هذا المرض.</div>` : ""}
    </div>`;
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b));
    $("tab-nat").hidden = b.dataset.tab !== "nat"; $("tab-prev").hidden = b.dataset.tab !== "prev"; $("tab-chem").hidden = b.dataset.tab !== "chem";
  });
}
function renderResult(d) {
  $("res-img").src = d.img;
  if (d.kind === "disease") return renderDisease(d);
  const P = S.pests.pests, reviewed = !!S.pests.reviewed;
  if (d.status === "unknown") {
    $("res-body").innerHTML = `
      <div class="card verdict mt"><div class="qmark" aria-hidden="true">?</div><div class="t"><small>ما گدرت أعرفها</small><h1 style="font-size:26px">حشرة غير معروفة</h1>${pctLine(d)}</div></div>
      <div class="card tip mt" style="color:var(--ink)"><svg viewBox="0 0 24 24" fill="none" stroke="#9A6A12" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/></svg>
      <span>هاي الحشرة مو من آفات ${esc(S.app.crops[S.crop].ar)} اللي يعرفها التطبيق، أو الصورة مو واضحة. <b>لا ترش أي شي</b>، وراجع المرشد الزراعي وخذ وياك الصورة.</span></div>`;
    return;
  }
  const p = P[d.pest] || { ar: d.pest, sci: "", natural: [], chemical: [] };
  const high = d.confidence >= CONFIG.HIGH_CONF;
  const level = d.status === "healthy" ? "" : `<div class="level ${high ? "lv-high" : "lv-mid"}">${high ? "ثقة عالية" : "على الأغلب"}</div>`;
  const draft = "";
  const report = p.report ? `<div class="report">⚠ أبلغ مديرية الزراعة عن هاي الآفة.</div>` : "";
  $("res-body").innerHTML = `
    <div class="card verdict mt">
      <img class="refimg" id="refimg" alt="صورة مرجعية">
      <div class="t"><small>${d.status === "healthy" ? "النتيجة" : "الآفة المكتشفة"}</small><h1>${esc(p.ar)}</h1>${p.sci ? `<i>${esc(p.sci)}</i>` : ""}${pctLine(d)}</div>
      ${level}
    </div>
    ${d.status === "healthy" ? `<div class="card mt"><ul class="dots">${p.natural.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>` : `
    <div class="card mt">
      <div class="head"><b>طريقة التعامل</b>${draft}</div>
      ${p.signs && p.signs.length ? `<p class="sm" style="margin:0 0 4px"><b>علامات الإصابة</b></p><ul class="dots">${p.signs.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
      <div class="tabs" role="tablist" style="grid-template-columns:none;grid-auto-flow:column;grid-auto-columns:1fr"><button class="on" data-tab="nat" role="tab">طرق طبيعية</button>${p.prevent && p.prevent.length ? `<button data-tab="prev" role="tab">الوقاية</button>` : ""}<button data-tab="chem" role="tab">علاج كيميائي</button></div>
      <div id="tab-nat"><ul class="dots">${p.natural.map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
      <div id="tab-prev" hidden><ul class="dots">${(p.prevent || []).map(x => `<li>${esc(x)}</li>`).join("")}</ul></div>
      <div id="tab-chem" hidden><p class="muted sm" style="margin:0 0 4px">المادة الفعالة فقط.</p>
        <ul class="dots">${p.chemical.map(x => `<li>${esc(x)}</li>`).join("")}</ul>
        <div class="warnbox">الجرعة والاسم التجاري من المرشد الزراعي قبل أي رش، والتزم بفترة الأمان قبل الحصاد المكتوبة على العبوة.</div></div>
      ${report}
    </div>`}`;
  const ref = $("refimg");
  ref.onload = () => (ref.style.display = "block"); ref.onerror = () => ref.remove();
  ref.src = `images/pests/${d.pest}.jpg`;
  document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === b));
    $("tab-nat").hidden = b.dataset.tab !== "nat"; $("tab-prev").hidden = b.dataset.tab !== "prev"; $("tab-chem").hidden = b.dataset.tab !== "chem";
  });
}
function speakResult(d) {
  if (d.kind === "disease") {
    if (d.status === "unknown") return Voice.sequence(["dresult_unsure"]);
    if (d.status === "healthy") return Voice.sequence(["dresult_healthy", "replay_hint"]);
    const intro = d.confidence >= CONFIG.HIGH_CONF ? "dresult_intro_high" : "dresult_intro_mid";
    return Voice.sequence([intro, "disease_" + d.disease, "dresult_closing"]);
  }
  if (d.status === "unknown") return Voice.result({ status: "unknown" });
  if (d.status === "healthy") return Voice.result({ status: "healthy" });
  Voice.result({ status: "known", pest: d.pest, confidence: d.confidence });
}

/* ---------- السجل ---------- */
function getLog() { try { return JSON.parse(localStorage.getItem("haris_log") || "[]"); } catch (_) { return []; } }
function saveEntry(e, th) {
  const log = getLog(); e.id = Date.now() + "_" + Math.random().toString(36).slice(2, 6); log.push(e);
  localStorage.setItem("haris_log", JSON.stringify(log));
  try {
    const t = JSON.parse(localStorage.getItem("haris_thumbs") || "{}"); t[e.id] = th;
    const keys = Object.keys(t); while (keys.length > CONFIG.THUMBS_KEEP) delete t[keys.shift()];
    localStorage.setItem("haris_thumbs", JSON.stringify(t));
  } catch (_) { /* الذاكرة ممتلئة: الصور المصغرة غير ضرورية */ }
}
function renderHistory() {
  const log = getLog().slice().reverse(), th = JSON.parse(localStorage.getItem("haris_thumbs") || "{}");
  if (!log.length) { $("hist").innerHTML = `<p class="empty">ما كو فحوصات بعد.</p>`; return; }
  const P = S.pests.pests;
  $("hist").innerHTML = log.slice(0, 200).map(e => {
    const unk = e.status === "unknown", DD = (S.D && S.D.diseases) || {};
    const name = e.kind === "disease" ? (unk ? "مرض غير مؤكد" : (DD[e.disease] ? DD[e.disease].ar : e.disease))
      : unk ? "غير معروفة" : (P[e.pest] ? P[e.pest].ar : e.pest);
    const crop = S.app.crops[e.crop] ? S.app.crops[e.crop].ar : e.crop;
    const dt = new Date(e.time).toLocaleString("ar-IQ", { dateStyle: "short", timeStyle: "short" });
    return `<div class="card hitem">${th[e.id] ? `<img src="${th[e.id]}" alt="">` : `<img alt="">`}
      <div class="t"><b><i class="dot" style="background:${unk ? "#8A8A7E" : e.status === "healthy" ? "#3F5A2A" : "#B5402A"}"></i>${esc(name)}</b>
      <span class="muted sm">${esc(crop)} · ${dt}${e.card ? " · بطاقة " + esc(e.card) : ""}</span></div></div>`;
  }).join("");
}
const COLS = ["time", "participant", "card", "crop", "guess", "status", "pest", "confidence", "score", "threshold",
  "method", "forced", "sharpness", "ms", "image_name", "top2", "top2_conf", "app_version", "kind", "disease"];
async function exportLog() {
  const log = getLog();
  if (!log.length) return toast("السجل فارغ");
  const q = v => { v = String(v ?? ""); return /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v; };
  const csv = "﻿" + [COLS.join(","), ...log.map(e => COLS.map(c => q(e[c])).join(","))].join("\r\n");
  const part = (localStorage.getItem("participant") || "all").replace(/[^\w-]/g, "");
  const name = `haris_log_${part}_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.csv`;
  const file = new File([csv], name, { type: "text/csv" });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file], title: name }); return; } catch (_) { /* أُلغيت المشاركة */ }
  }
  const a = document.createElement("a"); a.href = URL.createObjectURL(file); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
}

/* ---------- الربط ---------- */
function bind() {
  $("btn-start").onclick = () => {
    Voice.unlock();
    openCrop("s-home");
  };
  $("cropgrid").onclick = e => {
    const b = e.target.closest(".cropbtn"); if (!b) return;
    S.crop = b.dataset.crop; localStorage.setItem("crop", S.crop);
    renderCropRow(); show("s-kind");
  };
  $("crop-back").onclick = () => show(S.cropReturn);
  $("kind-back").onclick = () => { Voice.stop(); openCrop(S.cropReturn); };
  $("kindgrid").onclick = async e => {
    const b = e.target.closest(".cropbtn"); if (!b) return;
    Voice.stop();
    if (b.dataset.kind === "disease") {
      if (!hasDiseases(S.crop)) {
        const ok = S.D ? S.D.crops.map(c => S.app.crops[c] ? S.app.crops[c].ar : c).join("، ") : "";
        toast(`فحص الأمراض مو متوفر بعد لزرع ${S.app.crops[S.crop] ? S.app.crops[S.crop].ar : "هذا"}.${ok ? " هسه يشتغل على: " + ok + "." : ""}`, 4500);
        return;
      }
      if (S.busy) return;
      S.busy = true;
      const ok = await loadDisease();
      S.busy = false;
      if (!ok) return;
      S.kind = "disease";
    } else S.kind = "pest";
    show("s-home");
  };
  $("btn-camera").onclick = () => $("in-camera").click();
  $("btn-gallery").onclick = () => $("in-gallery").click();
  $("in-camera").onchange = e => { onFile(e.target.files[0], true); e.target.value = ""; };
  $("in-gallery").onchange = e => { onFile(e.target.files[0], false); e.target.value = ""; };
  $("res-back").onclick = () => { Voice.stop(); show("s-home"); };
  $("btn-again").onclick = () => { Voice.stop(); show("s-home"); };
  $("res-spk").onclick = () => { if (Voice.speaking) return Voice.stop(); S.last && speakResult(S.last); };
  document.querySelectorAll(".spk[data-say]").forEach(b => (b.onclick = () => Voice.speaking ? Voice.stop() : Voice.say(b.dataset.say)));
  document.querySelectorAll("#nav button").forEach(b => (b.onclick = () => {
    Voice.stop();
    const g = b.dataset.go;
    if (g === "s-crop") return openCrop("s-home");
    if ((g === "s-kind" || g === "s-home") && !S.crop) return openCrop("s-home");   // لازم محصول أول
    if (g === "s-kind") renderCropRow();
    show(g);
  }));
  $("sw-voice").checked = Voice.enabled !== false && localStorage.getItem("voice_on") !== "0";
  $("sw-voice").onchange = e => Voice.setEnabled(e.target.checked);
  $("in-part").value = localStorage.getItem("participant") || "";
  $("in-part").oninput = e => { localStorage.setItem("participant", e.target.value.trim()); syncSession(); };
  // قسم «للباحثة» مخفي للمزارعين؛ لإرجاعه غيّري researcherPanel إلى true
  if (!CONFIG.researcherPanel) { localStorage.setItem("session_on", "0"); localStorage.setItem("show_pct", "0"); }
  $("researcher-box").hidden = !CONFIG.researcherPanel;
  $("sw-session").checked = localStorage.getItem("session_on") === "1";
  $("sw-session").onchange = e => { localStorage.setItem("session_on", e.target.checked ? "1" : "0"); syncSession(); };
  $("sw-pct").checked = localStorage.getItem("show_pct") === "1";
  $("sw-pct").onchange = e => { localStorage.setItem("show_pct", e.target.checked ? "1" : "0"); if (S.last) renderResult(S.last); };
  $("btn-export").onclick = exportLog;
  $("btn-clear").onclick = () => {
    modal(`<h2>مسح السجل؟</h2><p class="muted">صدّري السجل قبل المسح إذا تحتاجينه. ما يمكن التراجع.</p>
      <button class="big b-danger" id="m-yes">امسح السجل</button><button class="big b-plain" id="m-no">إلغاء</button>`);
    $("m-yes").onclick = () => { localStorage.removeItem("haris_log"); localStorage.removeItem("haris_thumbs"); closeModal(); toast("انمسح السجل"); };
    $("m-no").onclick = closeModal;
  };
  $("modal").onclick = e => { if (e.target.id === "modal") closeModal(); };
  syncSession();
}
function syncSession() {
  const on = localStorage.getItem("session_on") === "1";
  $("session-box").hidden = !on;
  const p = localStorage.getItem("participant") || "";
  $("part-label").textContent = p ? `(المشارك ${p})` : "(اكتبي رمز المشارك من الإعدادات)";
}

bind();
load();
if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost")) {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
