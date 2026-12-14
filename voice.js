/*
 * voice.js: الصوت في تطبيق «حارس الحقل» للمزارع الذي لا يقرأ.
 *
 * 1) يشغّل مقاطع مسجّلة باللهجة العراقية من مجلد audio/ (تعمل بدون إنترنت بعد أول تحميل).
 * 2) إذا لم يوجد المقطع: يقرأ النص بصوت الهاتف (speechSynthesis) إن توفر صوت عربي.
 *    هذا بديل مؤقت فقط، لأنه فصحى ونطقه أحيانًا غير دقيق.
 *
 * الاستخدام:
 *   <script src="voice.js"></script>
 *   await Voice.init({ clipsUrl: "voice_clips.json" });
 *   button.onclick = () => { Voice.unlock(); ... };   // أول لمسة: ضروري للآيفون
 *   Voice.say("take_photo");
 *   Voice.result({ status: "known", pest: "dubas", confidence: 0.82 });
 *   Voice.replay();                                    // زر السماعة
 */
(function () {
  "use strict";

  const state = {
    base: "audio/", ext: ".mp3",
    clips: {},           // المفتاح -> النص
    enabled: true,
    audio: null,         // عنصر صوت واحد يُعاد استخدامه (شرط الآيفون)
    token: 0,            // لإلغاء التسلسل السابق عند بدء تسلسل جديد
    last: [],            // آخر تسلسل، لزر الإعادة
    arVoice: null,
    highConf: 0.8,       // فوقها: «اسمها»، وتحتها: «على الأغلب»
    onSpeaking: null,    // دالة اختيارية لتحريك أيقونة السماعة
  };

  // مقطع صامت قصير (WAV صحيح يُبنى بالكود) لفتح الصوت في الآيفون عند أول لمسة
  function silentWav() {
    const n = 800, buf = new ArrayBuffer(44 + n), v = new DataView(buf);
    const w = (o, str) => { for (let i = 0; i < str.length; i++) v.setUint8(o + i, str.charCodeAt(i)); };
    w(0, "RIFF"); v.setUint32(4, 36 + n, true); w(8, "WAVE"); w(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, 8000, true); v.setUint32(28, 8000, true); v.setUint16(32, 1, true);
    v.setUint16(34, 8, true); w(36, "data"); v.setUint32(40, n, true);
    for (let i = 0; i < n; i++) v.setUint8(44 + i, 128);
    return URL.createObjectURL(new Blob([buf], { type: "audio/wav" }));
  }

  function flatten(json) {
    const out = {};
    const groups = (json && json.groups) || {};
    for (const g of Object.values(groups)) Object.assign(out, g.clips || {});
    return out;
  }

  function pickArabicVoice() {
    if (!("speechSynthesis" in window)) return null;
    const vs = speechSynthesis.getVoices();
    return vs.find(v => /^ar[-_]IQ/i.test(v.lang)) || vs.find(v => /^ar/i.test(v.lang)) || null;
  }

  function setSpeaking(on) {
    state.speaking = !!on;
    if (typeof state.onSpeaking === "function") { try { state.onSpeaking(on); } catch (_) {} }
  }

  // تشغيل ملف واحد. يعيد true إذا اشتغل حتى النهاية، و false إذا لم يوجد الملف.
  function playFile(id, myToken) {
    return new Promise(resolve => {
      const a = state.audio;
      let done = false;
      const finish = ok => {
        if (done) return; done = true;
        a.onended = a.onerror = null;
        resolve(ok);
      };
      a.onended = () => finish(true);
      a.onerror = () => finish(false);
      a.src = state.base + id + state.ext;
      const p = a.play();
      if (p && p.catch) p.catch(() => finish(false));
      // إذا أُلغي التسلسل أثناء التشغيل
      const check = setInterval(() => {
        if (myToken !== state.token) { clearInterval(check); a.pause(); finish(true); }
        if (done) clearInterval(check);
      }, 150);
    });
  }

  // البديل: قراءة آلية للنص
  function speakText(text, myToken) {
    return new Promise(resolve => {
      if (!text || !("speechSynthesis" in window) || myToken !== state.token) return resolve();
      state.arVoice = state.arVoice || pickArabicVoice();
      const u = new SpeechSynthesisUtterance(text);
      if (state.arVoice) { u.voice = state.arVoice; u.lang = state.arVoice.lang; } else u.lang = "ar-SA";
      u.rate = 0.85;
      u.onend = u.onerror = () => resolve();
      speechSynthesis.speak(u);
    });
  }

  async function sequence(ids) {
    if (!state.enabled || !ids.length) return;
    stop();
    const myToken = ++state.token;
    state.last = ids.slice();
    setSpeaking(true);
    try {
      for (const id of ids) {
        if (myToken !== state.token) return;
        const ok = state.ttsOnly ? false : await playFile(id, myToken);
        if (!ok) await speakText(state.clips[id], myToken);
      }
    } finally {
      if (myToken === state.token) setSpeaking(false);
    }
  }

  function stop() {
    state.token++;
    if (state.audio) state.audio.pause();
    if ("speechSynthesis" in window) speechSynthesis.cancel();
    setSpeaking(false);
  }

  window.Voice = {
    /** تحميل نصوص المقاطع وإعدادات الصوت. */
    async init(opts = {}) {
      Object.assign(state, {
        base: opts.base || state.base, ext: opts.ext || state.ext,
        highConf: opts.highConf ?? state.highConf, onSpeaking: opts.onSpeaking || null,
      });
      if (opts.clips) state.clips = opts.clips;
      else if (opts.clipsUrl) {
        try { state.clips = flatten(await (await fetch(opts.clipsUrl)).json()); } catch (_) { state.clips = {}; }
      }
      state.enabled = localStorage.getItem("voice_on") !== "0";   // الصوت مفعّل افتراضيًا
      state.audio = new Audio();
      state.audio.preload = "auto";
      if ("speechSynthesis" in window) {
        speechSynthesis.onvoiceschanged = () => { state.arVoice = pickArabicVoice(); };
      }
      // إذا ماكو مقاطع مسجلة بمجلد audio نستخدم قراءة الهاتف مباشرة (الآيفون يمنعها إذا جات بعد محاولة ملف فاشلة)
      try { const r = await fetch(state.base + "welcome" + state.ext, { method: "HEAD" }); state.ttsOnly = !r.ok; }
      catch (_) { state.ttsOnly = true; }
    },

    /** يُستدعى داخل أول لمسة من المزارع. الآيفون يمنع الصوت قبل أي لمسة. */
    unlock() {
      if (!state.audio || state.unlocked) return;
      state.unlocked = true;
      state.audio.src = silentWav();
      const p = state.audio.play();
      if (p && p.catch) p.catch(() => {});
      if ("speechSynthesis" in window) {
        speechSynthesis.getVoices();
        const u = new SpeechSynthesisUtterance(" "); u.volume = 0; speechSynthesis.speak(u);   // فتح القراءة الآلية بالآيفون
      }
    },

    say(id) { return sequence([id]); },
    sequence,
    stop,
    replay() { return sequence(state.last); },
    /** هل يحجي هسة؟ (لزر السماعة: ضغطة توقف وضغطة تشغّل) */
    get speaking() { return !!state.speaking || ("speechSynthesis" in window && speechSynthesis.speaking); },

    /** نطق نتيجة التشخيص كاملة.
     *  status: "known" | "unknown" | "healthy" | "retake"
     *  pest: اسم الصنف كما في classes.json، مثل "dubas"
     */
    result({ status, pest, confidence = 1 }) {
      if (status === "unknown") return sequence(["result_unknown"]);
      if (status === "healthy") return sequence(["result_healthy", "replay_hint"]);
      if (status === "retake") return sequence(["retake"]);
      const intro = confidence >= state.highConf ? "result_intro_high" : "result_intro_mid";
      return sequence([intro, "pest_" + pest, "advice_" + pest, "result_closing"]);
    },

    /** مفتاح تشغيل وإيقاف الصوت، ويُحفظ في الهاتف. */
    setEnabled(on) {
      state.enabled = !!on;
      localStorage.setItem("voice_on", on ? "1" : "0");
      if (!on) stop();
    },
    get enabled() { return state.enabled; },

    /** روابط كل المقاطع، لإضافتها إلى ذاكرة الـ service worker (العمل بدون إنترنت). */
    precacheList() {
      return Object.keys(state.clips).filter(k => !k.startsWith("_")).map(k => state.base + k + state.ext);
    },
  };
})();
