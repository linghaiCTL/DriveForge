(() => {
  "use strict";

  const CFG = window.DRIVEFORGE_CONFIG;
  if (!CFG) return;

  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const ICON_PAUSE = `<svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="4" width="5" height="16" rx="1"/><rect x="14" y="4" width="5" height="16" rx="1"/></svg>`;
  const ICON_PLAY = `<svg width="11" height="11" viewBox="0 0 24 24" fill="currentColor"><polygon points="6,4 20,12 6,20"/></svg>`;

  const setPlayIcon = (btn, paused) => {
    if (btn) btn.innerHTML = paused ? ICON_PLAY : ICON_PAUSE;
  };

  function formatSec(sec) {
    const s = Number.isFinite(sec) ? sec : 0;
    return `${s.toFixed(1)}s`;
  }

  function renderGrid2x3Overlays(container, cameras) {
    if (!container) return;
    container.innerHTML = cameras
      .map((name, idx) => `<span class="grid-cam-badge pos-${idx} ${idx === 1 ? "is-front" : ""}">${name}</span>`)
      .join("");
  }

  /* =========================================================================
     Direct Paper Source PDF Renderer (PDF.js CropBox + Crisp Offline Fallback)
     ========================================================================= */
  const pdfDocCache = new Map();

  function getPdfLib() {
    const lib = window.pdfjsLib;
    if (lib && !lib.GlobalWorkerOptions.workerSrc) {
      lib.GlobalWorkerOptions.workerSrc =
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
    }
    return lib || null;
  }

  async function renderPdfInto(container, pdfSrc, fallbackSrc, targetWidth = 1160) {
    if (!container) return;
    const lib = getPdfLib();

    const showFallback = () => {
      container.innerHTML = `<img src="${fallbackSrc}" alt="${container.dataset.title || "Figure"}">`;
    };

    if (!lib || window.location.protocol === "file:") {
      showFallback();
      return;
    }

    try {
      let docPromise = pdfDocCache.get(pdfSrc);
      if (!docPromise) {
        docPromise = lib.getDocument(pdfSrc).promise;
        pdfDocCache.set(pdfSrc, docPromise);
      }
      const pdfDoc = await docPromise;
      const page = await pdfDoc.getPage(1);
      const baseVp = page.getViewport({ scale: 1 });
      const dpr = Math.min(Math.max(window.devicePixelRatio || 2, 2), 3);
      const vp = page.getViewport({ scale: (targetWidth / baseVp.width) * dpr });

      const canvas = document.createElement("canvas");
      canvas.width = Math.floor(vp.width);
      canvas.height = Math.floor(vp.height);
      const ctx = canvas.getContext("2d", { alpha: false });
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      await page.render({ canvasContext: ctx, viewport: vp }).promise;
      container.innerHTML = "";
      container.appendChild(canvas);
    } catch (_) {
      showFallback();
    }
  }

  /* =========================================================================
     0. Header Meta & Hairline Stat Strip
     ========================================================================= */
  function initMeta() {
    document.getElementById("hero-title").textContent = CFG.meta.title;
    document.getElementById("hero-subtitle").textContent = CFG.meta.subtitle;
    document.getElementById("hero-lead").textContent = CFG.meta.lead;

    const authorsEl = document.getElementById("hero-authors");
    if (authorsEl) {
      const authorHtml = CFG.meta.authors
        .map((a, idx) => {
          const isLast = idx === CFG.meta.authors.length - 1;
          const comma = isLast ? "" : ", ";
          const br = a.breakAfter ? "<br>" : "";
          return `<strong>${a.name}</strong>${a.affiliation ? `<sup>${a.affiliation}</sup>` : ""}${comma}${br}`;
        })
        .join("");
      const affilHtml = (CFG.meta.affiliations || [])
        .map((af) => `<span><sup>${af.id}</sup>${af.name}</span>`)
        .join(" &emsp; ");
      const hasCorr = CFG.meta.authors.some((a) => a.corresponding);
      authorsEl.innerHTML = `<div>${authorHtml}</div><div style="margin-top:6px;font-size:13.5px;color:var(--ink-muted);">${affilHtml}${
        hasCorr ? ' &emsp; <span style="font-size:12.5px;"><sup>†</sup>Corresponding author</span>' : ""
      }</div>`;
    }

    Object.entries({
      "link-paper": CFG.meta.links.paper,
      "link-code": CFG.meta.links.code,
      "link-weights": CFG.meta.links.weights
    }).forEach(([id, href]) => {
      const el = document.getElementById(id);
      if (el && href) {
        el.href = href;
        if (/^https?:\/\//.test(href)) {
          el.target = "_blank";
          el.rel = "noopener noreferrer";
        }
      }
    });

    document.getElementById("highlights-grid").innerHTML = CFG.highlights
      .map(
        (h) => `
        <div class="stat-item">
          <div class="stat-value tabular">${h.value}</div>
          <div class="stat-label">${h.label}</div>
        </div>`
      )
      .join("");
  }

  /* =========================================================================
     1. Hero Pure-Driving Theater
     ========================================================================= */
  function initHeroTheater() {
    const clips = CFG.heroClips;
    const tabsEl = document.getElementById("hero-clip-tabs");
    const camLabelsEl = document.getElementById("hero-cam-labels");
    const gridOverlaysEl = document.getElementById("hero-grid-overlays");
    const video = document.getElementById("hero-video");
    const playBtn = document.getElementById("hero-play-btn");
    const scrubber = document.getElementById("hero-scrubber");
    const timeEl = document.getElementById("hero-time");

    let isScrubbing = false;

    function selectClip(idx) {
      const clip = clips[idx];
      const wasPaused = video.paused && video.currentTime > 0;

      tabsEl.querySelectorAll(".chip-tab").forEach((b, i) => b.setAttribute("aria-pressed", String(i === idx)));

      const isGrid = clip.layout === "grid2x3";
      camLabelsEl.hidden = isGrid;
      gridOverlaysEl.hidden = !isGrid;
      if (isGrid) {
        renderGrid2x3Overlays(gridOverlaysEl, clip.cameras);
      } else {
        camLabelsEl.innerHTML = clip.cameras
          .map((name, i) => `<div class="cam-name ${i === 2 ? "is-front" : ""}">${name}</div>`)
          .join("");
      }

      video.poster = clip.poster;
      video.src = clip.src;
      video.style.aspectRatio = `${clip.width} / ${clip.height}`;
      video.load();
      if (!wasPaused) video.play().catch(() => {});
      setPlayIcon(playBtn, video.paused);
    }

    tabsEl.innerHTML = clips
      .map((c, i) => `<button type="button" class="chip-tab" aria-pressed="${i === 0}">${c.tabLabel}</button>`)
      .join("");
    tabsEl.querySelectorAll(".chip-tab").forEach((btn, i) => btn.addEventListener("click", () => selectClip(i)));

    playBtn.addEventListener("click", () => {
      if (video.paused) video.play().catch(() => {});
      else video.pause();
    });
    scrubber.addEventListener("input", () => {
      isScrubbing = true;
      if (video.duration) video.currentTime = (Number(scrubber.value) / 100) * video.duration;
    });
    scrubber.addEventListener("change", () => { isScrubbing = false; });

    video.addEventListener("play", () => setPlayIcon(playBtn, false));
    video.addEventListener("pause", () => setPlayIcon(playBtn, true));
    video.addEventListener("timeupdate", () => {
      timeEl.textContent = formatSec(video.currentTime);
      if (!isScrubbing && video.duration) {
        scrubber.value = String((video.currentTime / video.duration) * 100);
      }
    });

    selectClip(0);
  }

  /* =========================================================================
     2. Unified Multi-Dataset Filmstrip + Bi vs. Real-Time Showcase
     ========================================================================= */
  function initShowcase() {
    const tabsEl = document.getElementById("showcase-tabs");
    const singleView = document.getElementById("showcase-single-view");
    const biarView = document.getElementById("showcase-biar-view");

    const camLabelsEl = document.getElementById("sc-cam-labels");
    const gridOverlaysEl = document.getElementById("sc-grid-overlays");
    const video = document.getElementById("sc-video");
    const playBtn = document.getElementById("sc-play-btn");
    const scrubber = document.getElementById("sc-scrubber");
    const timeEl = document.getElementById("sc-time");
    const filmstripEl = document.getElementById("sc-filmstrip");
    const prevBtn = document.getElementById("sc-prev");
    const nextBtn = document.getElementById("sc-next");

    const pairTabsEl = document.getElementById("bi-ar-pair-tabs");
    const biArCamsEl = document.getElementById("bi-ar-cam-labels");
    const biLabelEl = document.getElementById("bi-track-label");
    const arLabelEl = document.getElementById("ar-track-label");
    const vidBi = document.getElementById("sync-video-bi");
    const vidAr = document.getElementById("sync-video-ar");
    const syncPlayBtn = document.getElementById("sync-play-btn");
    const syncScrub = document.getElementById("sync-scrubber");
    const syncTimeEl = document.getElementById("sync-time");

    const modeTabs = [
      { id: "PAV", label: "PAV" },
      { id: "PAV Real-Time", label: "PAV Real-Time" },
      { id: "BiVsAR", label: "Bi vs. Real-Time" },
      { id: "nuScenes", label: "nuScenes" },
      { id: "Waymo", label: "Waymo" }
    ];

    let currentTab = "PAV";
    let currentList = [];
    let currentIdx = 0;
    let isScrubbing = false;
    let syncPlaying = true;
    let syncScrubbing = false;
    let inViewport = false;

    tabsEl.innerHTML = modeTabs
      .map((t, i) => `<button type="button" class="chip-tab" data-tab="${t.id}" aria-pressed="${i === 0}">${t.label}</button>`)
      .join("");

    function renderFilmstrip() {
      filmstripEl.innerHTML = currentList
        .map(
          (item, idx) => `
          <button type="button" class="film-thumb ${idx === currentIdx ? "active" : ""}" data-idx="${idx}" aria-label="Scene ${idx + 1}">
            <img src="${item.poster}" alt="Scene ${idx + 1}" loading="lazy">
          </button>`
        )
        .join("");

      filmstripEl.querySelectorAll(".film-thumb").forEach((btn) => {
        btn.addEventListener("click", () => loadSingle(Number(btn.dataset.idx)));
      });
    }

    function loadSingle(idx) {
      currentIdx = (idx + currentList.length) % currentList.length;
      const item = currentList[currentIdx];

      const isGrid = item.layout === "grid2x3";
      camLabelsEl.hidden = isGrid;
      gridOverlaysEl.hidden = !isGrid;
      if (isGrid) {
        renderGrid2x3Overlays(gridOverlaysEl, item.cameras);
      } else {
        camLabelsEl.innerHTML = item.cameras
          .map((c, i) => `<div class="cam-name ${i === 2 ? "is-front" : ""}">${c}</div>`)
          .join("");
      }

      video.poster = item.poster;
      video.src = item.src;
      video.style.aspectRatio = `${item.width} / ${item.height}`;
      video.load();
      if (inViewport) video.play().catch(() => {});
      setPlayIcon(playBtn, video.paused);

      filmstripEl.querySelectorAll(".film-thumb").forEach((el, i) => {
        el.classList.toggle("active", i === currentIdx);
      });
    }

    function setSyncPlay(play) {
      syncPlaying = play;
      setPlayIcon(syncPlayBtn, !play);
      if (play) {
        vidAr.currentTime = vidBi.currentTime;
        vidBi.play().catch(() => {});
        vidAr.play().catch(() => {});
      } else {
        vidBi.pause();
        vidAr.pause();
      }
    }

    function loadPair(idx) {
      const p = CFG.biVsArPairs[idx];
      pairTabsEl.querySelectorAll(".chip-tab").forEach((b, i) => b.setAttribute("aria-pressed", String(i === idx)));
      biArCamsEl.innerHTML = p.cameras
        .map((c, i) => `<div class="cam-name ${i === 2 ? "is-front" : ""}">${c}</div>`)
        .join("");
      biLabelEl.textContent = p.bi.label;
      arLabelEl.textContent = p.ar.label;

      vidBi.poster = p.bi.poster;
      vidBi.src = p.bi.src;
      vidAr.poster = p.ar.poster;
      vidAr.src = p.ar.src;
      vidBi.load();
      vidAr.load();
      if (inViewport && syncPlaying) setSyncPlay(true);
    }

    pairTabsEl.innerHTML = CFG.biVsArPairs
      .map((p, i) => `<button type="button" class="chip-tab" aria-pressed="${i === 0}">${p.title}</button>`)
      .join("");
    pairTabsEl.querySelectorAll(".chip-tab").forEach((b, i) => b.addEventListener("click", () => loadPair(i)));

    function selectTab(tabId) {
      currentTab = tabId;
      tabsEl.querySelectorAll(".chip-tab").forEach((b) => {
        b.setAttribute("aria-pressed", String(b.dataset.tab === tabId));
      });

      const isBiAr = tabId === "BiVsAR";
      singleView.hidden = isBiAr;
      biarView.hidden = !isBiAr;

      if (isBiAr) {
        video.pause();
        loadPair(0);
      } else {
        vidBi.pause();
        vidAr.pause();
        currentList = CFG.gallery.filter((it) => it.group === tabId);
        currentIdx = 0;
        renderFilmstrip();
        loadSingle(0);
      }
    }

    tabsEl.querySelectorAll(".chip-tab").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));
    prevBtn.addEventListener("click", () => loadSingle(currentIdx - 1));
    nextBtn.addEventListener("click", () => loadSingle(currentIdx + 1));

    playBtn.addEventListener("click", () => {
      if (video.paused) video.play().catch(() => {});
      else video.pause();
    });
    scrubber.addEventListener("input", () => {
      isScrubbing = true;
      if (video.duration) video.currentTime = (Number(scrubber.value) / 100) * video.duration;
    });
    scrubber.addEventListener("change", () => { isScrubbing = false; });

    video.addEventListener("play", () => setPlayIcon(playBtn, false));
    video.addEventListener("pause", () => setPlayIcon(playBtn, true));
    video.addEventListener("timeupdate", () => {
      timeEl.textContent = formatSec(video.currentTime);
      if (!isScrubbing && video.duration) scrubber.value = String((video.currentTime / video.duration) * 100);
    });

    syncPlayBtn.addEventListener("click", () => setSyncPlay(!syncPlaying));
    syncScrub.addEventListener("input", () => {
      syncScrubbing = true;
      const t = (Number(syncScrub.value) / 100) * (vidBi.duration || 10.1);
      vidBi.currentTime = t;
      vidAr.currentTime = t;
    });
    syncScrub.addEventListener("change", () => { syncScrubbing = false; });

    vidBi.addEventListener("timeupdate", () => {
      if (Math.abs(vidBi.currentTime - vidAr.currentTime) > 0.08) vidAr.currentTime = vidBi.currentTime;
      syncTimeEl.textContent = formatSec(vidBi.currentTime);
      if (!syncScrubbing && vidBi.duration) syncScrub.value = String((vidBi.currentTime / vidBi.duration) * 100);
    });

    new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          inViewport = e.isIntersecting;
          if (inViewport) {
            if (currentTab === "BiVsAR") { if (syncPlaying) setSyncPlay(true); }
            else video.play().catch(() => {});
          } else {
            video.pause();
            vidBi.pause();
            vidAr.pause();
          }
        });
      },
      { threshold: 0.2 }
    ).observe(document.getElementById("showcase"));

    setPlayIcon(playBtn, true);
    setPlayIcon(syncPlayBtn, false);
    selectTab("PAV");
  }

  /* =========================================================================
     3. Native-720p Interactive World Editing
     ========================================================================= */
  function initWorldEditing() {
    const worlds = CFG.worldEditing;
    const modeSplitBtn = document.getElementById("edit-mode-split");
    const modeInstantBtn = document.getElementById("edit-mode-instant");
    const splitView = document.getElementById("world-split-view");
    const instantView = document.getElementById("world-instant-view");
    const pillsWrap = document.getElementById("world-style-pills");
    const splitSelectorsWrap = document.getElementById("world-split-selectors");
    const hintEl = document.getElementById("world-hint");

    const leftSelect = document.getElementById("split-left-select");
    const rightSelect = document.getElementById("split-right-select");
    const splitStage = document.getElementById("split-stage");
    const vidLeft = document.getElementById("split-video-left");
    const vidRight = document.getElementById("split-video-right");
    const tagLeft = document.getElementById("split-tag-left");
    const tagRight = document.getElementById("split-tag-right");
    const instantStage = document.getElementById("instant-stage");

    const playBtn = document.getElementById("world-play-btn");
    const scrubber = document.getElementById("world-scrubber");
    const timeEl = document.getElementById("world-time");

    renderGrid2x3Overlays(document.getElementById("split-grid-overlays"), CFG.worldEditingCameras);
    renderGrid2x3Overlays(document.getElementById("instant-grid-overlays"), CFG.worldEditingCameras);

    const handleEl = splitStage.querySelector(".split-handle");
    if (handleEl) {
      handleEl.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="8 7 3 12 8 17"/><polyline points="16 7 21 12 16 17"/></svg>`;
    }

    let mode = "split";
    let activeInstantId = "sci-fi";
    let isPlaying = true;
    let isScrubbing = false;

    const optionsHtml = worlds.map((w) => `<option value="${w.id}">${w.label}</option>`).join("");
    leftSelect.innerHTML = optionsHtml;
    rightSelect.innerHTML = optionsHtml;
    leftSelect.value = "rainy";
    rightSelect.value = "sci-fi";

    pillsWrap.innerHTML = worlds
      .map(
        (w) => `
        <button type="button" class="style-pill ${w.id === activeInstantId ? "active" : ""}" data-world-id="${w.id}">
          <span class="style-swatch" style="background:${w.swatch};"></span>
          <span>${w.label}</span>
        </button>`
      )
      .join("");

    const instantVideos = {};
    worlds.forEach((w) => {
      const v = document.createElement("video");
      v.className = `stacked-world ${w.id === activeInstantId ? "active" : ""}`;
      v.src = w.src;
      v.poster = w.poster;
      v.muted = true;
      v.playsInline = true;
      v.loop = true;
      v.preload = "metadata";
      instantStage.insertBefore(v, document.getElementById("instant-grid-overlays"));
      instantVideos[w.id] = v;
    });

    const getWorld = (id) => worlds.find((w) => w.id === id) || worlds[0];
    const getMaster = () => (mode === "split" ? vidLeft : instantVideos[activeInstantId]);

    function loadSplitPair(preserveTime = false) {
      const wL = getWorld(leftSelect.value);
      const wR = getWorld(rightSelect.value);
      const t = preserveTime ? vidLeft.currentTime || 0 : 0;

      tagLeft.textContent = wL.label;
      tagRight.textContent = wR.label;

      if (!vidLeft.src.endsWith(wL.src)) { vidLeft.poster = wL.poster; vidLeft.src = wL.src; }
      if (!vidRight.src.endsWith(wR.src)) { vidRight.poster = wR.poster; vidRight.src = wR.src; }

      const syncStart = () => {
        try { vidLeft.currentTime = t; vidRight.currentTime = t; } catch (_) {}
        if (isPlaying && mode === "split") {
          vidLeft.play().catch(() => {});
          vidRight.play().catch(() => {});
        }
      };

      let ready = 0;
      const done = () => { if (++ready >= 2) syncStart(); };
      if (vidLeft.readyState >= 2) ready++; else vidLeft.addEventListener("loadeddata", done, { once: true });
      if (vidRight.readyState >= 2) ready++; else vidRight.addEventListener("loadeddata", done, { once: true });
      if (ready >= 2) syncStart();
    }

    function switchInstantWorld(id) {
      const prev = instantVideos[activeInstantId];
      const next = instantVideos[id];
      if (!next) return;
      const t = prev && Number.isFinite(prev.currentTime) ? prev.currentTime : 0;
      if (prev && prev !== next) prev.pause();
      activeInstantId = id;

      Object.entries(instantVideos).forEach(([wid, v]) => v.classList.toggle("active", wid === id));
      pillsWrap.querySelectorAll(".style-pill").forEach((b) => b.classList.toggle("active", b.dataset.worldId === id));

      const apply = () => {
        try { next.currentTime = t; } catch (_) {}
        if (isPlaying && mode === "instant") next.play().catch(() => {});
      };
      if (next.readyState >= 2) apply();
      else { next.preload = "auto"; next.addEventListener("loadeddata", apply, { once: true }); }
    }

    function setPlayback(play) {
      isPlaying = play;
      setPlayIcon(playBtn, !play);
      if (mode === "split") {
        if (play) {
          vidRight.currentTime = vidLeft.currentTime;
          vidLeft.play().catch(() => {});
          vidRight.play().catch(() => {});
        } else {
          vidLeft.pause();
          vidRight.pause();
        }
      } else {
        const v = instantVideos[activeInstantId];
        if (play) v.play().catch(() => {});
        else v.pause();
      }
    }

    function seekWorld(newT) {
      const t = clamp(newT, 0, (getMaster().duration || 10.1) - 0.05);
      if (mode === "split") { vidLeft.currentTime = t; vidRight.currentTime = t; }
      else instantVideos[activeInstantId].currentTime = t;
    }

    function setMode(nextMode) {
      const t = getMaster().currentTime || 0;
      mode = nextMode;
      const isSplit = mode === "split";
      splitView.hidden = !isSplit;
      splitSelectorsWrap.hidden = !isSplit;
      instantView.hidden = isSplit;
      pillsWrap.hidden = isSplit;
      hintEl.textContent = isSplit ? "Drag slider to compare" : "Click a world to switch live";
      modeSplitBtn.setAttribute("aria-pressed", String(isSplit));
      modeInstantBtn.setAttribute("aria-pressed", String(!isSplit));

      if (isSplit) {
        Object.values(instantVideos).forEach((v) => v.pause());
        try { vidLeft.currentTime = t; vidRight.currentTime = t; } catch (_) {}
        setPlayback(isPlaying);
      } else {
        vidLeft.pause();
        vidRight.pause();
        try { instantVideos[activeInstantId].currentTime = t; } catch (_) {}
        switchInstantWorld(activeInstantId);
      }
    }

    let dragging = false;
    const setSplitX = (clientX) => {
      const r = splitStage.getBoundingClientRect();
      splitStage.style.setProperty("--split", `${clamp(((clientX - r.left) / r.width) * 100, 4, 96).toFixed(2)}%`);
    };
    splitStage.addEventListener("pointerdown", (e) => { dragging = true; splitStage.setPointerCapture(e.pointerId); setSplitX(e.clientX); });
    splitStage.addEventListener("pointermove", (e) => { if (dragging) setSplitX(e.clientX); });
    splitStage.addEventListener("pointerup", () => { dragging = false; });
    splitStage.addEventListener("pointercancel", () => { dragging = false; });
    splitStage.addEventListener("dblclick", () => splitStage.style.setProperty("--split", "50%"));

    leftSelect.addEventListener("change", () => loadSplitPair(true));
    rightSelect.addEventListener("change", () => loadSplitPair(true));
    pillsWrap.querySelectorAll(".style-pill").forEach((b) => b.addEventListener("click", () => switchInstantWorld(b.dataset.worldId)));
    modeSplitBtn.addEventListener("click", () => setMode("split"));
    modeInstantBtn.addEventListener("click", () => setMode("instant"));
    playBtn.addEventListener("click", () => setPlayback(!isPlaying));
    scrubber.addEventListener("input", () => { isScrubbing = true; seekWorld((Number(scrubber.value) / 100) * (getMaster().duration || 10.1)); });
    scrubber.addEventListener("change", () => { isScrubbing = false; });

    vidLeft.addEventListener("timeupdate", () => {
      if (mode !== "split") return;
      if (Math.abs(vidLeft.currentTime - vidRight.currentTime) > 0.08) vidRight.currentTime = vidLeft.currentTime;
      timeEl.textContent = formatSec(vidLeft.currentTime);
      if (!isScrubbing && vidLeft.duration) scrubber.value = String((vidLeft.currentTime / vidLeft.duration) * 100);
    });
    Object.entries(instantVideos).forEach(([wid, v]) => {
      v.addEventListener("timeupdate", () => {
        if (mode !== "instant" || wid !== activeInstantId) return;
        timeEl.textContent = formatSec(v.currentTime);
        if (!isScrubbing && v.duration) scrubber.value = String((v.currentTime / v.duration) * 100);
      });
    });

    new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) { if (isPlaying) setPlayback(true); }
          else { vidLeft.pause(); vidRight.pause(); Object.values(instantVideos).forEach((v) => v.pause()); }
        });
      },
      { threshold: 0.18 }
    ).observe(document.getElementById("world-editing"));

    setPlayIcon(playBtn, false);
    loadSplitPair(false);
  }

  /* =========================================================================
     4. Method & Applications (Exact Paper Source PDFs)
     ========================================================================= */
  function initMethodAndApps() {
    const methodFrame = document.getElementById("method-pdf-frame");
    methodFrame.dataset.title = CFG.methodFigure.title;
    renderPdfInto(methodFrame, CFG.methodFigure.pdfSrc, CFG.methodFigure.fallbackSrc, 1180);
    methodFrame.addEventListener("click", () => {
      openPdfModal(CFG.methodFigure.pdfSrc, CFG.methodFigure.fallbackSrc, CFG.methodFigure.title);
    });

    const appTabsEl = document.getElementById("app-tabs");
    const panelEl = document.getElementById("app-studio-panel");

    appTabsEl.innerHTML = CFG.applications
      .map((a, i) => `<button type="button" class="chip-tab" data-app-idx="${i}" aria-pressed="${i === 0}">${a.tabLabel}</button>`)
      .join("");

    function selectApp(idx) {
      const app = CFG.applications[idx];
      appTabsEl.querySelectorAll(".chip-tab").forEach((b, i) => b.setAttribute("aria-pressed", String(i === idx)));

      const hasVideo = Boolean(app.videoSrc);
      panelEl.innerHTML = `
        <div class="app-media-box">
          ${
            hasVideo
              ? `<video src="${app.videoSrc}" controls muted playsinline loop></video>`
              : `<div class="pdf-figure-frame" id="active-app-pdf" data-title="${app.title}" title="Click to inspect full-screen"></div>`
          }
        </div>
        <div class="app-copy">
          <h3>${app.title}</h3>
          <p>${app.description}</p>
        </div>
      `;

      if (!hasVideo) {
        const frame = document.getElementById("active-app-pdf");
        renderPdfInto(frame, app.pdfSrc, app.fallbackSrc, 960);
        frame.addEventListener("click", () => openPdfModal(app.pdfSrc, app.fallbackSrc, app.title));
      }
    }

    appTabsEl.querySelectorAll(".chip-tab").forEach((b) => {
      b.addEventListener("click", () => selectApp(Number(b.dataset.appIdx)));
    });

    selectApp(0);
  }

  /* =========================================================================
     5. Citation & Modal Lightbox
     ========================================================================= */
  function openPdfModal(pdfSrc, fallbackSrc, title) {
    const backdrop = document.getElementById("modal-backdrop");
    document.getElementById("modal-title").textContent = title;
    document.getElementById("modal-pdf-link").href = pdfSrc;
    const body = document.getElementById("modal-body");
    body.innerHTML = `<div class="pdf-figure-frame" id="modal-pdf-frame" data-title="${title}"></div>`;
    backdrop.hidden = false;
    document.body.style.overflow = "hidden";
    renderPdfInto(document.getElementById("modal-pdf-frame"), pdfSrc, fallbackSrc, 1400);
  }

  function closeModal() {
    document.getElementById("modal-backdrop").hidden = true;
    document.body.style.overflow = "";
  }

  function initCitationAndModal() {
    document.getElementById("bibtex-code").textContent = CFG.bibtex;
    const copyBtn = document.getElementById("copy-bibtex-btn");
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(CFG.bibtex);
        copyBtn.textContent = "Copied";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1800);
      } catch (_) {
        copyBtn.textContent = "Select";
      }
    });

    const backdrop = document.getElementById("modal-backdrop");
    document.getElementById("modal-close-btn").addEventListener("click", closeModal);
    backdrop.addEventListener("click", (e) => { if (e.target === backdrop) closeModal(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !backdrop.hidden) closeModal(); });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMeta();
    initHeroTheater();
    initShowcase();
    initWorldEditing();
    initMethodAndApps();
    initCitationAndModal();
  });
})();
