(() => {
  const DEFAULT_COVER = "/static/assets/default-cover.jpg";

  const state = {
    view: "identify",
    mode: "hybrid",
    recordDuration: 10,
    recording: false,
    busy: false,
    mediaRecorder: null,
    mediaStream: null,
    audioCtx: null,
    analyser: null,
    rafId: null,
    timerId: null,
    chunks: [],
    recordStartAt: 0,
  };

  // Elements
  const navTabs = document.querySelectorAll(".nav-tab");
  const views = document.querySelectorAll(".view");
  const modeBtns = document.querySelectorAll(".mode-btn");
  const durBtns = document.querySelectorAll(".dur-btn");
  const listenBtn = document.getElementById("listen-btn");
  const listenLabel = document.getElementById("listen-label");
  const listenTimer = document.getElementById("listen-timer");
  const statusLine = document.getElementById("identify-status");
  const dropzone = document.getElementById("dropzone");
  const clipInput = document.getElementById("clip-file-input");
  const resultContainer = document.getElementById("result-container");
  const canvas = document.getElementById("visualizer-canvas");
  const ctx = canvas.getContext("2d");

  const navTrackCount = document.getElementById("nav-track-count");
  const statTracks = document.getElementById("stat-tracks");
  const statFps = document.getElementById("stat-fps");
  const statDur = document.getElementById("stat-dur");

  const scIndexForm = document.getElementById("sc-index-form");
  const scUrlInput = document.getElementById("sc-url-input");
  const scMaxInput = document.getElementById("sc-max-input");
  const scSkipExisting = document.getElementById("sc-skip-existing");
  const scIndexBtn = document.getElementById("sc-index-btn");
  const scIndexFeedback = document.getElementById("sc-index-feedback");

  const uploadIndexForm = document.getElementById("upload-index-form");
  const idxFileInput = document.getElementById("idx-file-input");
  const idxFileName = document.getElementById("idx-file-name");
  const idxTitleInput = document.getElementById("idx-title-input");
  const idxArtistInput = document.getElementById("idx-artist-input");
  const idxScUrlInput = document.getElementById("idx-sc-url-input");
  const uploadIndexBtn = document.getElementById("upload-index-btn");
  const uploadIndexFeedback = document.getElementById("upload-index-feedback");

  const librarySearch = document.getElementById("library-search");
  const tracksList = document.getElementById("tracks-list");
  const historyList = document.getElementById("history-list");
  const clearHistoryBtn = document.getElementById("clear-history-btn");
  const toastEl = document.getElementById("toast");

  function showToast(message) {
    toastEl.textContent = message;
    toastEl.classList.add("is-visible");
    window.clearTimeout(showToast._t);
    showToast._t = window.setTimeout(() => {
      toastEl.classList.remove("is-visible");
    }, 3000);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function formatDuration(seconds) {
    const total = Math.max(0, Math.round(Number(seconds) || 0));
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    if (hrs > 0) {
      return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
    }
    return `${mins}:${String(secs).padStart(2, "0")}`;
  }

  function formatTimeAgo(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString("ar-EG", {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function setStatus(text, isError = false) {
    statusLine.textContent = text;
    statusLine.classList.toggle("is-error", Boolean(isError));
  }

  function safeUrl(url) {
    if (!url) return "";
    try {
      const parsed = new URL(url, window.location.origin);
      return parsed.protocol === "https:" || parsed.protocol === "http:" ? parsed.href : "";
    } catch {
      return "";
    }
  }

  function updateStats(stats) {
    if (!stats) return;
    navTrackCount.textContent = stats.track_count ?? 0;
    statTracks.textContent = stats.track_count ?? 0;
    statFps.textContent = Number(stats.total_fingerprints ?? 0).toLocaleString("en-US");
    statDur.textContent = formatDuration(stats.total_duration_sec ?? 0);
  }

  function switchView(viewName) {
    state.view = viewName;
    navTabs.forEach((tab) => {
      const active = tab.dataset.view === viewName;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
    });
    views.forEach((section) => {
      section.classList.toggle("is-active", section.id === `view-${viewName}`);
    });
    if (viewName === "library") loadTracks(librarySearch.value);
    if (viewName === "history") loadHistory();
  }

  // Visualizer drawing (idle subtle dial or live radial waveform)
  function drawIdleVisualizer() {
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    ctx.clearRect(0, 0, w, h);

    const bars = 60;
    const baseR = 148;
    ctx.strokeStyle = "rgba(244, 238, 230, 0.12)";
    ctx.lineWidth = 3;
    ctx.lineCap = "round";

    for (let i = 0; i < bars; i++) {
      const angle = (i / bars) * Math.PI * 2 - Math.PI / 2;
      const len = i % 5 === 0 ? 11 : 5;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(angle) * baseR, cy + Math.sin(angle) * baseR);
      ctx.lineTo(cx + Math.cos(angle) * (baseR + len), cy + Math.sin(angle) * (baseR + len));
      ctx.stroke();
    }
  }

  function drawLiveVisualizer() {
    if (!state.recording || !state.analyser) return;
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const data = new Uint8Array(state.analyser.frequencyBinCount);
    state.analyser.getByteFrequencyData(data);

    ctx.clearRect(0, 0, w, h);
    const bars = 64;
    const baseR = 144;
    ctx.lineCap = "round";
    ctx.lineWidth = 4;

    for (let i = 0; i < bars; i++) {
      const binIdx = Math.floor((i / bars) * (data.length * 0.65));
      const amp = data[binIdx] / 255;
      const len = 8 + amp * 46;
      const angle = (i / bars) * Math.PI * 2 - Math.PI / 2;
      ctx.strokeStyle = `rgba(255, ${Math.round(90 + amp * 70)}, ${Math.round(31 + amp * 30)}, ${0.28 + amp * 0.72})`;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(angle) * baseR, cy + Math.sin(angle) * baseR);
      ctx.lineTo(cx + Math.cos(angle) * (baseR + len), cy + Math.sin(angle) * (baseR + len));
      ctx.stroke();
    }

    state.rafId = requestAnimationFrame(drawLiveVisualizer);
  }

  function pickRecorderMime() {
    if (typeof MediaRecorder === "undefined") return "";
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    return candidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
  }

  function stopMediaResources() {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.timerId) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
      state.analyser = null;
    }
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    state.recording = false;
    listenBtn.classList.remove("is-recording");
    listenLabel.textContent = "استمع";
    listenTimer.textContent = "";
    drawIdleVisualizer();
  }

  async function startRecording() {
    if (state.busy) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("المتصفح مش سامح بالميكروفون في الوضع ده — ارفع المقطع الصوتي من الزر تحت.", true);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
      state.mediaStream = stream;
      state.chunks = [];

      const mimeType = pickRecorderMime();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.mediaRecorder = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) state.chunks.push(ev.data);
      };

      recorder.onstop = async () => {
        const blobType = recorder.mimeType || mimeType || "audio/webm";
        const ext = blobType.includes("ogg") ? "ogg" : blobType.includes("mp4") ? "m4a" : "webm";
        const blob = new Blob(state.chunks, { type: blobType });
        stopMediaResources();
        if (blob.size < 1024) {
          setStatus("التسجيل قصير جداً أو فاضي، حاول تاني.", true);
          return;
        }
        await sendForRecognition(blob, `mic_recording.${ext}`);
      };

      // Live visualizer setup
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (AudioContextClass) {
        const audioCtx = new AudioContextClass();
        const source = audioCtx.createMediaStreamSource(stream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 256;
        source.connect(analyser);
        state.audioCtx = audioCtx;
        state.analyser = analyser;
      }

      state.recording = true;
      state.recordStartAt = Date.now();
      listenBtn.classList.add("is-recording");
      listenLabel.textContent = "إيقاف";
      setStatus("بسمع دلوقتي... قرّب الميكروفون من مصدر الصوت.");
      recorder.start(250);
      drawLiveVisualizer();

      state.timerId = setInterval(() => {
        const elapsed = (Date.now() - state.recordStartAt) / 1000;
        const left = Math.max(0, state.recordDuration - elapsed);
        listenTimer.textContent = `${left.toFixed(1)}s`;
        if (elapsed >= state.recordDuration && state.recording && recorder.state !== "inactive") {
          recorder.stop();
        }
      }, 100);
    } catch (err) {
      stopMediaResources();
      setStatus("تعذر تشغيل الميكروفون. اسمح بالصلاحية أو ارفع ملف صوتي مباشرة.", true);
    }
  }

  function stopRecordingEarly() {
    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
    } else {
      stopMediaResources();
    }
  }

  async function sendForRecognition(fileOrBlob, filename) {
    state.busy = true;
    listenBtn.classList.add("is-busy");
    listenBtn.disabled = true;
    listenLabel.textContent = "تحليل...";
    setStatus("جاري استخراج البصمة والبحث في المكتبة و Shazam + SoundCloud...");
    resultContainer.hidden = true;

    const formData = new FormData();
    formData.append("audio", fileOrBlob, filename || fileOrBlob.name || "clip.webm");
    formData.append("mode", state.mode);

    try {
      const resp = await fetch("/api/recognize", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "حصل خطأ أثناء تحليل المقطع.");
      }
      renderRecognitionResult(data);
      setStatus(
        data.matched
          ? `تم التعرف خلال ${(data.elapsed_ms / 1000).toFixed(1)} ثانية.`
          : "لم يتم العثور على تطابق."
      );
      refreshStatsQuietly();
    } catch (err) {
      setStatus(err.message || "تعذر الاتصال بالسيرفر.", true);
      resultContainer.hidden = true;
    } finally {
      state.busy = false;
      listenBtn.classList.remove("is-busy");
      listenBtn.disabled = false;
      listenLabel.textContent = "استمع";
    }
  }

  function renderPipelineSteps(steps) {
    if (!Array.isArray(steps) || steps.length === 0) return "";
    const items = steps
      .map(
        (s) => `
        <li class="pipeline-item">
          <span class="step-dot is-${escapeHtml(s.status)}"></span>
          <span>${escapeHtml(s.detail)}</span>
        </li>`
      )
      .join("");
    return `
      <details class="pipeline-details">
        <summary>تفاصيل مسار التعرف (${steps.length} خطوات)</summary>
        <ul class="pipeline-list">${items}</ul>
      </details>
    `;
  }

  function renderRecognitionResult(data) {
    resultContainer.hidden = false;

    if (!data.matched) {
      resultContainer.innerHTML = `
        <div class="result-card is-miss">
          <h3 class="result-title" style="font-size:1.25rem;margin-bottom:8px;">ملقيناش تطابق للمقطع ده</h3>
          <p class="result-artist" style="max-width:520px;margin:0 auto 18px;">${escapeHtml(data.message || "جرّب تسجيل مقطع أطول أو أوضح.")}</p>
          <div class="result-actions" style="justify-content:center;">
            <button type="button" class="btn-primary" id="goto-library-btn">أضف تراك أو بلاي ليست للمكتبة</button>
          </div>
          ${renderPipelineSteps(data.pipeline_steps)}
        </div>
      `;
      const btn = document.getElementById("goto-library-btn");
      if (btn) btn.addEventListener("click", () => switchView("library"));
      return;
    }

    const tr = data.track || {};
    const isLocal = data.method === "local_fingerprint";
    const confidencePct = Math.round((Number(tr.confidence) || 0) * 100);
    const cover = safeUrl(tr.artwork_url) || DEFAULT_COVER;
    const scUrl = safeUrl(tr.soundcloud_url);
    const shazamUrl = safeUrl(tr.shazam_url);
    const scResults = Array.isArray(data.soundcloud_results) ? data.soundcloud_results : [];

    const statsParts = [];
    statsParts.push(`<span>الثقة: <strong class="mono">${confidencePct}%</strong></span>`);
    if (isLocal && tr.offset_sec > 0) {
      statsParts.push(`<span>المقطع عند: <strong class="mono">${formatDuration(tr.offset_sec)}</strong></span>`);
    }
    if (isLocal && tr.aligned_hashes) {
      statsParts.push(`<span>بصمات متطابقة: <strong class="mono">${tr.aligned_hashes}</strong></span>`);
    }
    if (tr.duration_sec > 0) {
      statsParts.push(`<span>المدة: <strong class="mono">${formatDuration(tr.duration_sec)}</strong></span>`);
    }
    if (tr.genre) {
      statsParts.push(`<span>${escapeHtml(tr.genre)}</span>`);
    }
    if (tr.year) {
      statsParts.push(`<span class="mono">${escapeHtml(tr.year)}</span>`);
    }

    const scRowsHtml = scResults.length
      ? `
        <div class="sc-matches">
          <h4>${isLocal ? "نتائج قريبة / مطابقة" : "نتائج على SoundCloud"}</h4>
          ${scResults
            .map((item) => {
              const itemUrl = safeUrl(item.soundcloud_url);
              const itemCover = safeUrl(item.artwork_url) || DEFAULT_COVER;
              const scoreText = item.match_score ? ` · ${Math.round(item.match_score * 100)}%` : "";
              return `
                <div class="sc-row">
                  <img src="${itemCover}" alt="" loading="lazy" onerror="this.src='${DEFAULT_COVER}'" />
                  <div class="sc-row-info">
                    <div class="sc-row-title">${escapeHtml(item.title)}</div>
                    <div class="sc-row-sub">
                      ${escapeHtml(item.artist || "SoundCloud")}
                      ${item.duration_sec ? ` · <span class="mono">${formatDuration(item.duration_sec)}</span>` : ""}
                      ${item.is_local ? ` · محلي عند <span class="mono">${formatDuration(item.offset_sec)}</span>` : scoreText}
                    </div>
                  </div>
                  <div class="sc-row-actions">
                    ${
                      itemUrl && !item.is_local
                        ? `<button type="button" class="btn-mini js-quick-index" data-url="${escapeHtml(itemUrl)}">حفظ البصمة</button>`
                        : ""
                    }
                    ${
                      itemUrl
                        ? `<a class="btn-mini is-orange" href="${itemUrl}" target="_blank" rel="noopener noreferrer">SoundCloud ↗</a>`
                        : ""
                    }
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      `
      : "";

    resultContainer.innerHTML = `
      <div class="result-card">
        <div class="result-main">
          <img class="result-cover" src="${cover}" alt="${escapeHtml(tr.title)}" onerror="this.src='${DEFAULT_COVER}'" />
          <div class="result-meta">
            <span class="method-tag ${isLocal ? "is-local" : "is-shazam"}">
              ${isLocal ? "بصمة صوتية محلية" : "Shazam + SoundCloud"}
            </span>
            <h3 class="result-title">${escapeHtml(tr.title)}</h3>
            <p class="result-artist">${escapeHtml(tr.artist || "فنان غير محدد")}</p>
            <div class="result-stats">${statsParts.join("")}</div>
            <div class="confidence-bar" aria-label="نسبة الثقة ${confidencePct}%">
              <div class="confidence-fill ${isLocal ? "is-local" : ""}" style="width:${confidencePct}%"></div>
            </div>
            <div class="result-actions">
              ${
                scUrl
                  ? `<a class="btn-primary" href="${scUrl}" target="_blank" rel="noopener noreferrer">فتح على SoundCloud ↗</a>`
                  : `<span class="control-label">لم نجد رابط SoundCloud مباشر</span>`
              }
              ${
                shazamUrl
                  ? `<a class="btn-secondary" href="${shazamUrl}" target="_blank" rel="noopener noreferrer">عرض على Shazam</a>`
                  : ""
              }
              ${
                scUrl && !isLocal
                  ? `<button type="button" class="btn-secondary js-quick-index" data-url="${escapeHtml(scUrl)}">احفظ بصمته محلياً</button>`
                  : ""
              }
            </div>
          </div>
        </div>
        ${scRowsHtml}
        ${renderPipelineSteps(data.pipeline_steps)}
      </div>
    `;

    resultContainer.querySelectorAll(".js-quick-index").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const url = btn.dataset.url;
        btn.disabled = true;
        btn.textContent = "جاري الحفظ...";
        try {
          const resp = await fetch("/api/index/soundcloud", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url, max_tracks: 1, skip_existing: true }),
          });
          const payload = await resp.json();
          if (!resp.ok) throw new Error(payload.detail || "فشل حفظ البصمة.");
          updateStats(payload.stats);
          if (payload.indexed?.length) {
            btn.textContent = "تم الحفظ ✓";
            showToast("تم حفظ بصمة التراك في المكتبة المحلية.");
          } else if (payload.skipped?.length) {
            btn.textContent = "محفوظ بالفعل";
            showToast("التراك موجود بالفعل في مكتبتك.");
          } else {
            throw new Error(payload.failed?.[0]?.error || "تعذر سحب الصوت.");
          }
        } catch (err) {
          btn.disabled = false;
          btn.textContent = "حفظ البصمة";
          showToast(err.message || "حصل خطأ.");
        }
      });
    });
  }

  async function refreshStatsQuietly() {
    try {
      const resp = await fetch("/api/stats");
      if (resp.ok) updateStats(await resp.json());
    } catch {
      // silent
    }
  }

  async function loadTracks(search = "") {
    tracksList.innerHTML = `<div class="empty-state">جاري تحميل المكتبة...</div>`;
    try {
      const q = search.trim() ? `?search=${encodeURIComponent(search.trim())}` : "";
      const resp = await fetch(`/api/tracks${q}`);
      const data = await resp.json();
      updateStats(data.stats);
      const tracks = data.tracks || [];
      if (tracks.length === 0) {
        tracksList.innerHTML = `
          <div class="empty-state">
            ${
              search.trim()
                ? "مفيش تراكات مطابقة لبحثك."
                : "لسه مفيش تراكات مفهرسة. أضف رابط تراك أو بلاي ليست من SoundCloud فوق أو ارفع ملف صوتي."
            }
          </div>`;
        return;
      }

      tracksList.innerHTML = tracks
        .map((tr) => {
          const cover = safeUrl(tr.artwork_url) || DEFAULT_COVER;
          const scUrl = safeUrl(tr.soundcloud_url);
          return `
            <div class="track-row">
              <img src="${cover}" alt="" loading="lazy" onerror="this.src='${DEFAULT_COVER}'" />
              <div class="track-info">
                <div class="track-title">${escapeHtml(tr.title)}</div>
                <div class="track-sub">
                  <span>${escapeHtml(tr.artist || (tr.source_type === "soundcloud" ? "SoundCloud" : "ملف مرفوع"))}</span>
                  <span class="mono">${formatDuration(tr.duration_sec)}</span>
                  <span class="mono">${Number(tr.fingerprint_count || 0).toLocaleString("en-US")} hash</span>
                </div>
              </div>
              <div class="track-actions">
                ${
                  scUrl
                    ? `<a class="btn-mini is-orange" href="${scUrl}" target="_blank" rel="noopener noreferrer">SoundCloud ↗</a>`
                    : ""
                }
                <button type="button" class="btn-mini is-danger js-delete-track" data-id="${tr.id}">حذف</button>
              </div>
            </div>
          `;
        })
        .join("");

      tracksList.querySelectorAll(".js-delete-track").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.id;
          btn.disabled = true;
          try {
            const resp = await fetch(`/api/tracks/${id}`, { method: "DELETE" });
            const payload = await resp.json();
            if (!resp.ok) throw new Error(payload.detail || "تعذر الحذف.");
            updateStats(payload.stats);
            loadTracks(librarySearch.value);
            showToast("تم حذف التراك وبصماته.");
          } catch (err) {
            btn.disabled = false;
            showToast(err.message);
          }
        });
      });
    } catch {
      tracksList.innerHTML = `<div class="empty-state">تعذر تحميل التراكات.</div>`;
    }
  }

  async function loadHistory() {
    historyList.innerHTML = `<div class="empty-state">جاري تحميل السجل...</div>`;
    try {
      const resp = await fetch("/api/history");
      const data = await resp.json();
      const rows = data.history || [];
      if (rows.length === 0) {
        historyList.innerHTML = `<div class="empty-state">لسه مفيش محاولات تعرّف مسجّلة.</div>`;
        return;
      }
      historyList.innerHTML = rows
        .map((item) => {
          const cover = safeUrl(item.artwork_url) || DEFAULT_COVER;
          const scUrl = safeUrl(item.soundcloud_url);
          const methodLabel =
            item.method === "local_fingerprint"
              ? "بصمة محلية"
              : item.method === "shazam_soundcloud"
              ? "Shazam + SoundCloud"
              : "لم يُعرف";
          return `
            <div class="track-row">
              <img src="${cover}" alt="" loading="lazy" onerror="this.src='${DEFAULT_COVER}'" />
              <div class="track-info">
                <div class="track-title">${escapeHtml(item.matched ? item.title : `لم يُعرف (${item.query_name || "تسجيل"})`)}</div>
                <div class="track-sub">
                  <span>${escapeHtml(item.matched ? item.artist || "—" : methodLabel)}</span>
                  ${item.matched ? `<span>· ${methodLabel}</span>` : ""}
                  ${item.matched && item.confidence ? `<span class="mono">· ${Math.round(item.confidence * 100)}%</span>` : ""}
                  ${item.matched && item.offset_sec > 0 ? `<span class="mono">· @${formatDuration(item.offset_sec)}</span>` : ""}
                  <span>· ${escapeHtml(formatTimeAgo(item.created_at))}</span>
                </div>
              </div>
              <div class="track-actions">
                ${
                  scUrl
                    ? `<a class="btn-mini is-orange" href="${scUrl}" target="_blank" rel="noopener noreferrer">SoundCloud ↗</a>`
                    : ""
                }
              </div>
            </div>
          `;
        })
        .join("");
    } catch {
      historyList.innerHTML = `<div class="empty-state">تعذر تحميل السجل.</div>`;
    }
  }

  // Event bindings
  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });
  document.getElementById("brand-home").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("identify");
  });

  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      modeBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  durBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.recordDuration = Number(btn.dataset.duration) || 10;
      durBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  listenBtn.addEventListener("click", () => {
    if (state.recording) stopRecordingEarly();
    else startRecording();
  });

  clipInput.addEventListener("change", () => {
    const file = clipInput.files?.[0];
    if (file) {
      sendForRecognition(file, file.name);
      clipInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evName) => {
    dropzone.addEventListener(evName, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-drag");
    });
  });
  ["dragleave", "drop"].forEach((evName) => {
    dropzone.addEventListener(evName, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-drag");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) sendForRecognition(file, file.name);
  });

  scIndexForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const url = scUrlInput.value.trim();
    if (!url) return;
    scIndexBtn.disabled = true;
    scIndexBtn.textContent = "جاري السحب والفهرسة...";
    scIndexFeedback.className = "form-feedback";
    scIndexFeedback.textContent = "قد يستغرق تحميل وبصمة البلاي ليست عدة ثوانٍ...";

    try {
      const resp = await fetch("/api/index/soundcloud", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          url,
          max_tracks: Number(scMaxInput.value) || 10,
          skip_existing: scSkipExisting.checked,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "فشل فهرسة الرابط.");
      updateStats(data.stats);
      const summary = [
        `تمت فهرسة ${data.indexed.length}`,
        data.skipped.length ? `تخطي ${data.skipped.length}` : "",
        data.failed.length ? `فشل ${data.failed.length}` : "",
      ]
        .filter(Boolean)
        .join(" · ");
      scIndexFeedback.className = data.indexed.length ? "form-feedback is-ok" : "form-feedback";
      scIndexFeedback.textContent = summary;
      scUrlInput.value = "";
      loadTracks(librarySearch.value);
      showToast(summary);
    } catch (err) {
      scIndexFeedback.className = "form-feedback is-err";
      scIndexFeedback.textContent = err.message;
    } finally {
      scIndexBtn.disabled = false;
      scIndexBtn.textContent = "سحب وبناء البصمة";
    }
  });

  idxFileInput.addEventListener("change", () => {
    const f = idxFileInput.files?.[0];
    idxFileName.textContent = f ? f.name : "لم يتم اختيار ملف بعد";
  });

  uploadIndexForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = idxFileInput.files?.[0];
    if (!file) return;
    uploadIndexBtn.disabled = true;
    uploadIndexBtn.textContent = "جاري استخراج البصمة...";
    uploadIndexFeedback.className = "form-feedback";
    uploadIndexFeedback.textContent = "";

    const fd = new FormData();
    fd.append("audio", file);
    fd.append("title", idxTitleInput.value.trim());
    fd.append("artist", idxArtistInput.value.trim());
    fd.append("soundcloud_url", idxScUrlInput.value.trim());

    try {
      const resp = await fetch("/api/index/upload", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "تعذر إضافة الملف.");
      updateStats(data.stats);
      uploadIndexFeedback.className = "form-feedback is-ok";
      uploadIndexFeedback.textContent = `تمت إضافة «${data.track.title}» (${Number(data.track.fingerprint_count).toLocaleString("en-US")} بصمة).`;
      uploadIndexForm.reset();
      idxFileName.textContent = "لم يتم اختيار ملف بعد";
      loadTracks(librarySearch.value);
      showToast("تمت فهرسة الملف بنجاح.");
    } catch (err) {
      uploadIndexFeedback.className = "form-feedback is-err";
      uploadIndexFeedback.textContent = err.message;
    } finally {
      uploadIndexBtn.disabled = false;
      uploadIndexBtn.textContent = "إضافة للمكتبة";
    }
  });

  let searchTimer = null;
  librarySearch.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => loadTracks(librarySearch.value), 220);
  });

  clearHistoryBtn.addEventListener("click", async () => {
    try {
      await fetch("/api/history", { method: "DELETE" });
      loadHistory();
      showToast("تم مسح السجل.");
    } catch {
      showToast("تعذر مسح السجل.");
    }
  });

  // Boot
  drawIdleVisualizer();
  refreshStatsQuietly();
})();
