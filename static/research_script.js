// =================== 全域變數與常數 ===================
let lastAudioUrl = null;
let currentAudio = null;
let userHasInteracted = false;
let intimacyLevel = Number(localStorage.getItem("intimacyLevel")) || 50;

const DEFAULT_RESEARCH_MODEL = 'mlx-community/gemma-3-12b-it-4bit';
const DEFAULT_CHAT_MODEL = 'mlx-community/gemma-3-4b-it-8bit';
const DEFAULT_MEMORY_MODEL = 'mlx-community/gemma-3-1b-it-4bit';
const DEFAULT_MAX_TOKENS = 8192;
const DEFAULT_MAX_MEMORY = 10;
const DEFAULT_MAX_FACTS = 20;

// =================== 全域狀態管理 ===================
const AppState = {
  isResearching: false,
  isChatting: false,
  supportsVision: false,
  supportsThinking: false,
  currentModel: DEFAULT_CHAT_MODEL,

  isBusy() {
    return this.isResearching || this.isChatting;
  },

  getBusyReason() {
    if (this.isResearching) return '研究進行中';
    if (this.isChatting) return '等待回覆中';
    return null;
  }
};
window.AppState = AppState;

// 前端預判模型視覺能力（與後端 mlx_engine.py 規則對齊）
function guessModelSupportsVision(modelId = '') {
  if (!modelId) return false;
  if (/gemma[-_]?3[-_]?1b/i.test(modelId)) return false;
  return /(gemma[-_]?3[-_]?(4b|12b|27b)|gemma[-_]?3n|gemma[-_]?4|ministral[-_]?3|qwen[-_]?3\.5|qwen[\d.]*[-_]?vl|llama[-_]?3\.2[-_]?(11b|90b)[-_]?vision|llava|pixtral|paligemma|minicpm[-_]?v|internvl|smolvlm|moondream|[-_]vl\b|vision)/i.test(modelId);
}

// 前端預判模型思考模式能力（與後端 mlx_engine.py 規則對齊）
function guessModelSupportsThinking(modelId = '') {
  if (!modelId) return false;
  return /(gemma[-_]?4|qwen[-_]?3|deepseek[-_]?r1|\bqwq\b|thinking|reasoning)/i.test(modelId);
}

// 統一更新當前模型的視覺辨識權限與 UI 狀態
function updateVisionCapability(modelName, serverVisionFlag = null) {
  const prevSupported = AppState.supportsVision;
  const supported = typeof serverVisionFlag === 'boolean'
    ? serverVisionFlag
    : guessModelSupportsVision(modelName);

  AppState.currentModel = modelName || AppState.currentModel;
  AppState.supportsVision = supported;

  const uploadImgBtn = document.getElementById('quickUploadImageBtn');
  if (uploadImgBtn) {
    uploadImgBtn.disabled = false;
    uploadImgBtn.setAttribute('aria-disabled', String(!supported));
    uploadImgBtn.classList.toggle('is-disabled', !supported);
    uploadImgBtn.title = supported
      ? '上傳圖片進行視覺辨識（亦支援貼上截圖或拖曳）'
      : '目前模型僅支援純文字，請切換至 Gemma 3 (4B+) 或 Gemma 4';

    const tag = uploadImgBtn.querySelector('.vision-capability-tag');
    if (tag) tag.textContent = supported ? 'Vision' : '不支援';
  }

  // 若切換到純文字模型且仍有未送出的待傳圖片，自動清空並通知
  const chatMgr = window.app?.chat;
  if (prevSupported && !supported && chatMgr?.pendingImages?.length > 0) {
    chatMgr.pendingImages = [];
    chatMgr.renderImagePreviews();
    showToast('已切換至純文字模型，已自動清除待傳送的圖片', 'info', 3000);
  }
}
window.updateVisionCapability = updateVisionCapability;

// 切換至不支援 Thinking 的模型時，暫時隱藏 Thinking 選項並收合彈窗
function updateThinkingCapability(modelName, serverThinkingFlag = null) {
  const supported = typeof serverThinkingFlag === 'boolean'
    ? serverThinkingFlag
    : guessModelSupportsThinking(modelName);

  AppState.supportsThinking = supported;

  const wrapper = document.querySelector('.thinking-level-wrapper');
  const btn = document.getElementById('thinkingLevelBtn');
  const popover = document.getElementById('thinkingLevelPopover');

  if (wrapper) {
    wrapper.classList.toggle('hidden', !supported);
  }
  if (!supported) {
    popover?.classList.add('hidden');
    btn?.classList.remove('active');
  }
}
window.updateThinkingCapability = updateThinkingCapability;

// 全域浮動選單互斥管理器：開啟任一浮動選單／彈出面板時，自動收合其他已開啟的浮動選單
const FloatingMenuManager = {
  _closers: new Map(),
  register(id, closeFn) {
    if (!id || typeof closeFn !== 'function') return;
    this._closers.set(id, closeFn);
  },
  closeAll(exceptId = null) {
    for (const [id, closeFn] of this._closers.entries()) {
      if (id === exceptId) continue;
      try {
        closeFn();
      } catch (e) {
        console.debug(`[FloatingMenu] close "${id}" failed:`, e);
      }
    }
  }
};
window.FloatingMenuManager = FloatingMenuManager;

// 全螢幕圖片放大燈箱（支援縮放、拖曳平移、旋轉、多圖切換、下載與鍵盤快捷鍵）
function openImageLightbox(srcOrList, initialIndex = 0) {
  const rawList = Array.isArray(srcOrList) ? srcOrList : [srcOrList];
  const images = rawList
    .map(item => (typeof item === 'string' ? { src: item, alt: '圖片預覽' } : item))
    .filter(item => item && item.src);
  if (images.length === 0) return;

  const existing = document.querySelector('.image-lightbox-overlay');
  if (existing) existing._cleanup?.();

  let activeIdx = Math.max(0, Math.min(Number(initialIndex) || 0, images.length - 1));
  let scale = 1;
  let rotation = 0;
  let panX = 0;
  let panY = 0;
  let isDragging = false;
  let didDrag = false;
  let dragStartX = 0;
  let dragStartY = 0;
  let dragOrigX = 0;
  let dragOrigY = 0;

  const overlay = document.createElement('div');
  overlay.className = 'image-lightbox-overlay';
  overlay.setAttribute('role', 'dialog');
  overlay.setAttribute('aria-modal', 'true');
  overlay.setAttribute('aria-label', '圖片放大檢視');

  overlay.innerHTML = `
    <div class="lightbox-topbar">
      <span class="lightbox-meta-pill lightbox-counter ${images.length > 1 ? '' : 'hidden'}"></span>
      <span class="lightbox-meta-pill lightbox-dims hidden"></span>
      <div class="lightbox-divider lightbox-meta-divider ${images.length > 1 ? '' : 'hidden'}"></div>
      <button type="button" class="lightbox-tool-btn" data-lb="zoom-out" title="縮小 (-)">
        <i class="fa-solid fa-magnifying-glass-minus"></i>
      </button>
      <button type="button" class="lightbox-tool-btn lightbox-zoom-label" data-lb="reset" title="重設為 100% (0)">100%</button>
      <button type="button" class="lightbox-tool-btn" data-lb="zoom-in" title="放大 (+)">
        <i class="fa-solid fa-magnifying-glass-plus"></i>
      </button>
      <button type="button" class="lightbox-tool-btn" data-lb="rotate" title="旋轉 90° (R)">
        <i class="fa-solid fa-rotate-right"></i>
      </button>
      <button type="button" class="lightbox-tool-btn" data-lb="download" title="下載圖片">
        <i class="fa-solid fa-download"></i>
      </button>
      <div class="lightbox-divider"></div>
      <button type="button" class="lightbox-tool-btn close-btn" data-lb="close" title="關閉 (Esc)">
        <i class="fa-solid fa-xmark"></i>
      </button>
    </div>

    <button type="button" class="lightbox-nav-btn prev ${images.length > 1 ? '' : 'hidden'}" title="上一張 (←)">
      <i class="fa-solid fa-chevron-left"></i>
    </button>
    <button type="button" class="lightbox-nav-btn next ${images.length > 1 ? '' : 'hidden'}" title="下一張 (→)">
      <i class="fa-solid fa-chevron-right"></i>
    </button>

    <div class="lightbox-stage">
      <img class="lightbox-main-img" alt="圖片預覽" draggable="false">
    </div>

    <div class="lightbox-thumbs-bar ${images.length > 1 ? '' : 'hidden'}"></div>
    <div class="lightbox-hint-caption ${images.length > 1 ? 'hidden' : ''}">滾輪或雙擊可縮放 · 放大後可拖曳平移 · Esc 關閉</div>
  `;

  const topbar = overlay.querySelector('.lightbox-topbar');
  const counterEl = overlay.querySelector('.lightbox-counter');
  const dimsEl = overlay.querySelector('.lightbox-dims');
  const metaDivider = overlay.querySelector('.lightbox-meta-divider');
  const zoomLabelBtn = overlay.querySelector('.lightbox-zoom-label');
  const prevBtn = overlay.querySelector('.lightbox-nav-btn.prev');
  const nextBtn = overlay.querySelector('.lightbox-nav-btn.next');
  const stage = overlay.querySelector('.lightbox-stage');
  const mainImg = overlay.querySelector('.lightbox-main-img');
  const thumbsBar = overlay.querySelector('.lightbox-thumbs-bar');

  const syncMetaDivider = () => {
    if (!metaDivider) return;
    const hasCounter = images.length > 1;
    const hasDims = dimsEl && !dimsEl.classList.contains('hidden');
    metaDivider.classList.toggle('hidden', !hasCounter && !hasDims);
  };

  const updateDims = () => {
    if (dimsEl && mainImg.naturalWidth > 0 && mainImg.naturalHeight > 0) {
      dimsEl.textContent = `${mainImg.naturalWidth}×${mainImg.naturalHeight}`;
      dimsEl.classList.remove('hidden');
      syncMetaDivider();
    }
  };

  const applyTransform = () => {
    if (scale <= 1) {
      panX = 0;
      panY = 0;
    }
    mainImg.style.transform = `translate(${panX}px, ${panY}px) scale(${scale}) rotate(${rotation}deg)`;
    mainImg.classList.toggle('is-zoomed', scale > 1);
    if (zoomLabelBtn) zoomLabelBtn.textContent = `${Math.round(scale * 100)}%`;
  };

  const resetView = () => {
    scale = 1;
    rotation = 0;
    panX = 0;
    panY = 0;
    applyTransform();
  };

  const setZoom = (nextScale) => {
    scale = Math.max(0.5, Math.min(5, Math.round(nextScale * 100) / 100));
    applyTransform();
  };

  const renderThumbs = () => {
    if (!thumbsBar || images.length <= 1) return;
    thumbsBar.innerHTML = '';
    images.forEach((item, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `lightbox-thumb-btn${idx === activeIdx ? ' active' : ''}`;
      btn.title = `第 ${idx + 1} 張`;
      const tImg = document.createElement('img');
      tImg.src = item.src;
      tImg.alt = item.alt || `圖片 ${idx + 1}`;
      btn.appendChild(tImg);
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        showAt(idx);
      });
      thumbsBar.appendChild(btn);
    });
  };

  const showAt = (idx) => {
    activeIdx = ((idx % images.length) + images.length) % images.length;
    const current = images[activeIdx];
    resetView();
    if (dimsEl) dimsEl.classList.add('hidden');
    syncMetaDivider();
    mainImg.src = current.src;
    mainImg.alt = current.alt || '圖片預覽';
    if (mainImg.complete && mainImg.naturalWidth > 0) {
      updateDims();
    }
    if (counterEl && images.length > 1) {
      counterEl.textContent = `${activeIdx + 1} / ${images.length}`;
    }
    if (thumbsBar && images.length > 1) {
      thumbsBar.querySelectorAll('.lightbox-thumb-btn').forEach((b, i) => {
        b.classList.toggle('active', i === activeIdx);
      });
    }
  };

  const downloadCurrent = () => {
    const current = images[activeIdx];
    if (!current?.src) return;
    const a = document.createElement('a');
    a.href = current.src;
    let ext = 'png';
    const dataMatch = /^data:image\/([a-zA-Z0-9+.-]+);/i.exec(current.src);
    if (dataMatch) {
      ext = dataMatch[1].toLowerCase().replace('jpeg', 'jpg').replace('svg+xml', 'svg');
    } else {
      const urlExt = /\.([a-zA-Z0-9]{2,5})(?:[?#]|$)/.exec(current.src);
      if (urlExt) ext = urlExt[1].toLowerCase();
    }
    a.download = `tsukuyomi-image-${activeIdx + 1}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  mainImg.addEventListener('load', updateDims);

  // 工具列按鈕
  topbar.addEventListener('click', (e) => {
    e.stopPropagation();
    const btn = e.target.closest('[data-lb]');
    if (!btn) return;
    const act = btn.dataset.lb;
    if (act === 'zoom-in') setZoom(scale * 1.25);
    else if (act === 'zoom-out') setZoom(scale / 1.25);
    else if (act === 'reset') resetView();
    else if (act === 'rotate') {
      rotation = (rotation + 90) % 360;
      applyTransform();
    } else if (act === 'download') downloadCurrent();
    else if (act === 'close') close();
  });

  prevBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    showAt(activeIdx - 1);
  });
  nextBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    showAt(activeIdx + 1);
  });
  thumbsBar?.addEventListener('click', (e) => e.stopPropagation());

  // 圖片雙擊快速縮放（1x <-> 2x）
  mainImg.addEventListener('dblclick', (e) => {
    e.stopPropagation();
    if (scale > 1.05) {
      resetView();
    } else {
      setZoom(2);
    }
  });

  // 滾輪平滑縮放
  stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    setZoom(scale * factor);
  }, { passive: false });

  // 放大後拖曳平移
  mainImg.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    if (scale <= 1) return;
    isDragging = true;
    didDrag = false;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    dragOrigX = panX;
    dragOrigY = panY;
    mainImg.classList.add('is-dragging');
    mainImg.setPointerCapture?.(e.pointerId);
  });

  mainImg.addEventListener('pointermove', (e) => {
    if (!isDragging) return;
    const dx = e.clientX - dragStartX;
    const dy = e.clientY - dragStartY;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) didDrag = true;
    panX = dragOrigX + dx;
    panY = dragOrigY + dy;
    applyTransform();
  });

  const endDrag = () => {
    if (!isDragging) return;
    isDragging = false;
    mainImg.classList.remove('is-dragging');
    if (didDrag) {
      setTimeout(() => { didDrag = false; }, 60);
    }
  };
  mainImg.addEventListener('pointerup', endDrag);
  mainImg.addEventListener('pointercancel', endDrag);

  mainImg.addEventListener('click', (e) => e.stopPropagation());

  const close = () => {
    overlay.classList.remove('show');
    document.removeEventListener('keydown', onKeyDown);
    setTimeout(() => overlay.remove(), 170);
  };

  overlay._cleanup = () => {
    document.removeEventListener('keydown', onKeyDown);
    overlay.remove();
  };

  const onKeyDown = (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      close();
    } else if (e.key === 'ArrowLeft' && images.length > 1) {
      e.preventDefault();
      showAt(activeIdx - 1);
    } else if (e.key === 'ArrowRight' && images.length > 1) {
      e.preventDefault();
      showAt(activeIdx + 1);
    } else if (e.key === '+' || e.key === '=') {
      e.preventDefault();
      setZoom(scale * 1.25);
    } else if (e.key === '-') {
      e.preventDefault();
      setZoom(scale / 1.25);
    } else if (e.key === '0') {
      e.preventDefault();
      resetView();
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      rotation = (rotation + 90) % 360;
      applyTransform();
    }
  };

  stage.addEventListener('click', () => {
    if (didDrag) return;
    close();
  });
  document.addEventListener('keydown', onKeyDown);

  renderThumbs();
  showAt(activeIdx);
  document.body.appendChild(overlay);
  requestAnimationFrame(() => overlay.classList.add('show'));
}
window.openImageLightbox = openImageLightbox;

// 全域委派：點擊聊天室、Artifacts 預覽、研究報告中的 Markdown 圖片皆可開啟燈箱
document.addEventListener('click', (e) => {
  const img = e.target?.closest?.('.markdown-body img');
  if (!img || img.closest('.image-lightbox-overlay')) return;
  if (img.closest('a[href]')) return;
  const src = img.currentSrc || img.getAttribute('src');
  if (!src) return;

  const scope = img.closest('.chat-message, .markdown-body') || img.parentElement;
  const candidates = scope
    ? Array.from(scope.querySelectorAll('.markdown-body img, img')).filter((el) => {
        if (el.closest('a[href]')) return false;
        return Boolean(el.currentSrc || el.getAttribute('src'));
      })
    : [img];

  // 去重保留 DOM 順序
  const seen = new Set();
  const uniqueEls = candidates.filter((el) => {
    if (seen.has(el)) return false;
    seen.add(el);
    return true;
  });

  const list = uniqueEls.map((el) => ({
    src: el.currentSrc || el.getAttribute('src'),
    alt: el.getAttribute('alt') || '圖片預覽',
  }));
  const clickedIdx = Math.max(0, uniqueEls.indexOf(img));
  openImageLightbox(list, clickedIdx);
});

// 推論請求與效能統計檢視器（Request Inspector + Inference statistics）
function openInferenceStatsModal(stats) {
  if (!stats) return;
  const existing = document.querySelector('.inference-stats-overlay');
  if (existing) existing._cleanup?.();

  const overlay = document.createElement('div');
  overlay.className = 'inference-stats-overlay';

  const req = (stats.request && typeof stats.request === 'object') ? stats.request : null;
  const rawModel = String(req?.model_id || stats.raw_model || '');
  const displayModel = stats.model || (rawModel.includes('/') ? rawModel.split('/').pop() : rawModel) || 'Unknown';
  const tempVal = typeof req?.temperature === 'number'
    ? req.temperature
    : (typeof stats.temperature === 'number' ? stats.temperature : null);
  const topPVal = typeof req?.top_p === 'number'
    ? req.top_p
    : (typeof stats.top_p === 'number' ? stats.top_p : null);

  // 1. 推論請求設定（對齊 Request Inspector 欄位）
  const requestRows = [
    { label: 'Model', value: displayModel, title: rawModel || displayModel }
  ];
  if (tempVal !== null) {
    requestRows.push({ label: 'Temperature', value: Number(tempVal).toFixed(2) });
  }
  if (topPVal !== null) {
    requestRows.push({ label: 'Top-P', value: Number(topPVal).toFixed(2) });
  }
  if (req) {
    const levelLabelMap = { deep: 'Deep', auto: 'Auto', instant: 'Instant' };
    const lvl = levelLabelMap[req.thinking_level] || '';
    requestRows.push({
      label: 'Thinking',
      value: req.thinking_enabled ? (lvl ? `Enabled (${lvl})` : 'Enabled') : 'Disabled',
      muted: !req.thinking_enabled
    });

    let webVal = 'Disabled';
    let webMuted = true;
    if (req.web_search_enabled) {
      webMuted = false;
      if (req.web_search_skipped_for_memory) {
        webVal = 'Skipped (記憶優先)';
      } else if (Number(req.web_search_count || 0) > 0) {
        const prov = req.web_search_provider ? `${req.web_search_provider} · ` : '';
        webVal = `Enabled (${prov}${req.web_search_count} 筆)`;
      } else {
        webVal = 'Enabled (無命中)';
      }
    }
    requestRows.push({ label: 'Web Search', value: webVal, muted: webMuted });

    let memVal = 'Disabled (暫時對話)';
    let memMuted = true;
    if (req.memory_retrieval_enabled) {
      memMuted = false;
      const totalMem = Number(req.memory_core_count || 0) + Number(req.memory_recalled_count || 0);
      memVal = totalMem > 0 ? `Enabled (${totalMem} 條)` : 'Enabled (0 條)';
    }
    requestRows.push({ label: 'Memory Retrieval', value: memVal, muted: memMuted });

    if (req.rag_enabled || Number(req.rag_count || 0) > 0) {
      requestRows.push({
        label: 'Local RAG',
        value: Number(req.rag_count || 0) > 0 ? `Enabled (${req.rag_count} 段)` : 'Enabled (0 段)',
        muted: Number(req.rag_count || 0) === 0
      });
    }
  }

  // 2. 完整保留原本 Inference statistics 的效能指標
  const perfRows = [
    { label: 'TTFT', value: `${Number(stats.ttft ?? 0).toFixed(2)} s` },
    { label: 'Generation speed', value: `${Number(stats.speed ?? 0).toFixed(1)} tok/s`, accent: true },
    { label: 'Thinking tokens', value: `${Number(stats.thinking_tokens ?? 0).toLocaleString()}` },
    { label: 'Response tokens', value: `${Number(stats.response_tokens ?? 0).toLocaleString()}` },
    { label: 'Total time', value: `${Number(stats.total_time ?? 0).toFixed(2)} s` }
  ];
  if (req && Number(req.context_max_tokens || 0) > 0) {
    perfRows.push({
      label: 'Context window',
      value: `${Number(req.context_used_tokens || 0).toLocaleString()} / ${Number(req.context_max_tokens).toLocaleString()} tok`
    });
  }

  const renderRows = (list) => list.map(r => `
    <div class="inference-stat-row">
      <span class="inference-stat-label">${escapeHtml(r.label)}</span>
      <span class="inference-stat-value${r.muted ? ' is-muted' : ''}${r.accent ? ' is-accent' : ''}"${r.title ? ` title="${escapeHtml(r.title)}"` : ''}>${escapeHtml(r.value)}</span>
    </div>
  `).join('');

  // 3. 可展開並一鍵複製的檢視區（對齊 Request Inspector 下半部）
  const accordionSpecs = [];
  if (req) {
    const sysText = String(req.system_prompt || '').trim();
    const memText = String(req.retrieved_memory || '').trim();
    const searchText = String(req.search_results || '').trim();
    const ragText = String(req.rag_context || '').trim();
    const finalInputText = String(req.final_model_input || '').trim();

    accordionSpecs.push({
      id: 'system_prompt',
      title: 'System Prompt',
      meta: sysText ? `${sysText.length.toLocaleString()} chars` : '空',
      content: sysText,
      emptyText: '（本輪無 System Prompt）'
    });
    accordionSpecs.push({
      id: 'retrieved_memory',
      title: 'Retrieved Memory',
      meta: memText
        ? `${Number(req.memory_core_count || 0) + Number(req.memory_recalled_count || 0)} 條`
        : (req.temporary ? '暫時對話' : '無命中'),
      content: memText,
      emptyText: req.temporary ? '（暫時對話模式，未讀取長期記憶）' : '（本輪未檢索到相關長期記憶）'
    });
    accordionSpecs.push({
      id: 'search_results',
      title: 'Search Query & Results',
      meta: req.web_search_enabled
        ? (req.web_search_skipped_for_memory ? '已略過' : `${Number(req.web_search_count || 0)} 筆`)
        : '未啟用',
      content: searchText,
      emptyText: req.web_search_enabled ? '（聯網搜尋未命中結果）' : '（本輪未啟用聯網搜尋）'
    });
    if (req.rag_enabled || ragText) {
      accordionSpecs.push({
        id: 'rag_context',
        title: 'Local RAG Context',
        meta: ragText ? `${Number(req.rag_count || 0)} 段` : '無命中',
        content: ragText,
        emptyText: '（本輪未命中本機知識庫文件）'
      });
    }
    accordionSpecs.push({
      id: 'final_model_input',
      title: 'Final Model Input',
      meta: Number(req.message_count || 0) > 0
        ? `${req.message_count} msgs${Number(req.attached_images || 0) > 0 ? ` · ${req.attached_images} img` : ''}`
        : (finalInputText ? `${finalInputText.length.toLocaleString()} chars` : '空'),
      content: finalInputText,
      emptyText: '（無模型輸入快照）'
    });
  }

  const accordionsHtml = req
    ? `
      <div class="req-inspector-accordions">
        ${accordionSpecs.map((item, idx) => `
          <div class="req-accordion-item" data-acc-idx="${idx}">
            <div class="req-accordion-row">
              <button type="button" class="req-accordion-toggle" aria-expanded="false">
                <i class="fa-solid fa-chevron-right req-accordion-chevron" aria-hidden="true"></i>
                <span>${escapeHtml(item.title)}</span>
                <span class="req-accordion-meta">${escapeHtml(item.meta)}</span>
              </button>
              <button type="button" class="req-accordion-copy" data-copy-idx="${idx}" title="複製 ${escapeHtml(item.title)}" ${item.content ? '' : 'disabled'}>
                <i class="fa-regular fa-copy"></i>
              </button>
            </div>
            <div class="req-accordion-panel hidden">
              <pre class="req-accordion-pre${item.content ? '' : ' is-empty'}">${escapeHtml(item.content || item.emptyText)}</pre>
            </div>
          </div>
        `).join('')}
      </div>
    `
    : `<div class="req-inspector-legacy-note">此為舊版對話紀錄，僅保留推論效能統計；新對話將自動記錄完整請求快照。</div>`;

  overlay.innerHTML = `
    <div class="inference-stats-modal" role="dialog" aria-modal="true" aria-label="Request Inspector">
      <div class="req-inspector-header">
        <div class="req-inspector-title-group">
          <span class="req-inspector-icon" aria-hidden="true">
            <svg viewBox="0 0 20 20" fill="none">
              <rect x="2.2" y="2.2" width="15.6" height="15.6" rx="3.4" stroke="currentColor" stroke-width="1.7"/>
              <path d="M5.5 12.2L8.3 9.2L10.8 11.4L14.5 7.4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </span>
          <h3 class="inference-stats-title">Request Inspector</h3>
        </div>
        <div class="req-inspector-header-right">
          <span class="req-inspector-subtitle">推論請求</span>
          <button type="button" class="inference-stats-close" title="關閉 (Esc)" aria-label="關閉">
            <i class="fa-solid fa-xmark"></i>
          </button>
        </div>
      </div>

      <div class="req-inspector-body">
        <div class="req-inspector-section">
          <div class="inference-stats-list">
            ${renderRows(requestRows)}
          </div>
        </div>

        <div class="req-inspector-section">
          <div class="req-inspector-section-head">
            <span>Inference Statistics</span>
            <span>效能統計</span>
          </div>
          <div class="inference-stats-list">
            ${renderRows(perfRows)}
          </div>
        </div>

        ${accordionsHtml}
      </div>
    </div>
  `;

  // 折疊展開事件
  overlay.querySelectorAll('.req-accordion-item').forEach((itemEl) => {
    const toggleBtn = itemEl.querySelector('.req-accordion-toggle');
    const panelEl = itemEl.querySelector('.req-accordion-panel');
    toggleBtn?.addEventListener('click', () => {
      const willOpen = panelEl.classList.contains('hidden');
      panelEl.classList.toggle('hidden', !willOpen);
      itemEl.classList.toggle('open', willOpen);
      toggleBtn.setAttribute('aria-expanded', String(willOpen));
    });
  });

  // 右側單獨複製按鈕
  overlay.querySelectorAll('.req-accordion-copy').forEach((copyBtn) => {
    copyBtn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const idx = Number(copyBtn.dataset.copyIdx);
      const spec = accordionSpecs[idx];
      if (!spec || !spec.content) return;
      try {
        await navigator.clipboard.writeText(spec.content);
        copyBtn.classList.add('copied');
        copyBtn.innerHTML = '<i class="fa-solid fa-check"></i>';
        showToast(`已複製 ${spec.title}`, 'success', 1800);
        setTimeout(() => {
          copyBtn.classList.remove('copied');
          copyBtn.innerHTML = '<i class="fa-regular fa-copy"></i>';
        }, 1500);
      } catch (err) {
        showToast('複製失敗，請手動選取內容', 'error', 2200);
      }
    });
  });

  const close = () => {
    overlay.classList.remove('show');
    document.removeEventListener('keydown', onEsc);
    setTimeout(() => overlay.remove(), 180);
  };
  overlay._cleanup = () => {
    document.removeEventListener('keydown', onEsc);
    overlay.remove();
  };
  const onEsc = (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      close();
    }
  };

  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) close();
  });
  overlay.querySelector('.inference-stats-close').addEventListener('click', close);
  document.addEventListener('keydown', onEsc);

  document.body.appendChild(overlay);
  requestAnimationFrame(() => overlay.classList.add('show'));
}

// =================== 通用工具函數 ===================

// Toast 通知系統
function showToast(message, type = 'info', duration = 3000) {
  const oldToast = document.querySelector('.toast-notification');
  if (oldToast) oldToast.remove();

  const toast = document.createElement('div');
  toast.className = `toast-notification toast-${type}`;

  const icons = {
    success: 'fa-check-circle',
    warning: 'fa-exclamation-circle',
    error: 'fa-times-circle',
    info: 'fa-info-circle'
  };

  toast.innerHTML = `
    <i class="fas ${icons[type] || icons.info}"></i>
    <span>${escapeHtml(message)}</span>
  `;

  document.body.appendChild(toast);
  requestAnimationFrame(() => toast.classList.add('show'));

  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 300);
  }, duration);
}
window.showToast = showToast;

// 防 XSS 跳脫
function escapeHtml(text) {
  if (!text) return '';
  const map = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" };
  return String(text).replace(/[&<>"']/g, m => map[m]);
}

// 僅允許 http / https 協議的外部連結，防範 javascript: / data: XSS
function isSafeHttpUrl(url) {
  if (!url || typeof url !== 'string') return false;
  try {
    const parsed = new URL(url.trim(), window.location.origin);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

// 統一 HTML 清洗（優先使用 DOMPurify）
function sanitizeHtml(html) {
  if (!html) return '';
  return window.DOMPurify ? window.DOMPurify.sanitize(html) : String(html);
}

// ========== 聊天室 Markdown + KaTeX + 程式碼高亮渲染器 ==========
function renderMarkdownToElement(container, rawText) {
  if (!container) return;
  if (!rawText) {
    container.innerHTML = '';
    return;
  }

  // 若套件尚未載入完成，安全降級為純文字
  if (!window.marked) {
    container.textContent = rawText;
    return;
  }

  // 1. 暫存程式碼區塊與行內程式碼，避免內部的 $ 符號被誤判為數學公式
  const codePlaceholders = [];
  let text = String(rawText).replace(/\r\n/g, '\n');

  text = text.replace(/```[\s\S]*?```|`[^`\n]+`/g, (match) => {
    const idx = codePlaceholders.length;
    codePlaceholders.push(match);
    return `@@CODE_PH_${idx}@@`;
  });

  // 2. 擷取區塊公式 ($$...$$, \[...\]) 與行內公式 ($...$, \(...\))
  const mathPlaceholders = [];
  const stashMath = (expr, displayMode) => {
    const idx = mathPlaceholders.length;
    mathPlaceholders.push({ expr: expr.trim(), displayMode });
    return `@@MATH_PH_${idx}@@`;
  };

  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => stashMath(expr, true));
  text = text.replace(/\\\[([\s\S]+?)\\\]/g, (_, expr) => stashMath(expr, true));
  text = text.replace(/\\\(([\s\S]+?)\\\)/g, (_, expr) => stashMath(expr, false));
  // 行內 $...$（避開 $100 金額或頭尾空白）
  text = text.replace(/(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, expr) => stashMath(expr, false));

  // 3. 還原程式碼佔位符，交由 marked 解析 Markdown
  text = text.replace(/@@CODE_PH_(\d+)@@/g, (_, idx) => codePlaceholders[Number(idx)] || '');

  let html = window.marked.parse(text, {
    breaks: true,
    gfm: true
  });

  // 4. XSS 清洗
  if (window.DOMPurify) {
    html = window.DOMPurify.sanitize(html);
  }

  // 5. 還原數學公式並透過 KaTeX 渲染
  html = html.replace(/@@MATH_PH_(\d+)@@/g, (_, idx) => {
    const item = mathPlaceholders[Number(idx)];
    if (!item) return '';
    if (window.katex) {
      try {
        return window.katex.renderToString(item.expr, {
          displayMode: item.displayMode,
          throwOnError: false,
          strict: false
        });
      } catch (e) {
        return escapeHtml(item.expr);
      }
    }
    return escapeHtml(item.expr);
  });

  container.classList.add('markdown-body');
  container.innerHTML = html;

  // 6. 程式碼高亮 + 加上語言標籤與「複製」按鈕
  container.querySelectorAll('pre > code').forEach((codeEl) => {
    const preEl = codeEl.parentElement;
    if (!preEl || preEl.parentElement?.classList.contains('code-block-wrapper')) return;

    const langMatch = codeEl.className.match(/language-([a-zA-Z0-9_+-]+)/);
    const langLabel = langMatch ? langMatch[1] : 'code';

    if (window.hljs) {
      try {
        window.hljs.highlightElement(codeEl);
      } catch (e) {
        // 未知語言時靜默略過
      }
    }

    const wrapper = document.createElement('div');
    wrapper.className = 'code-block-wrapper';

    const header = document.createElement('div');
    header.className = 'code-block-header';
    header.innerHTML = `
      <span class="code-lang-label">${escapeHtml(langLabel)}</span>
      <div class="code-header-actions">
        <button type="button" class="code-artifact-btn" title="在獨立工作區開啟 (Artifacts)">
          <i class="fa-solid fa-up-right-from-square"></i> <span>工作區</span>
        </button>
        <button type="button" class="code-copy-btn" title="複製程式碼">
          <i class="fa-regular fa-copy"></i> <span>複製</span>
        </button>
      </div>
    `;

    const artifactBtn = header.querySelector('.code-artifact-btn');
    artifactBtn.addEventListener('click', () => {
      window.app?.artifacts?.openFromCodeBlock?.({
        code: codeEl.textContent || '',
        lang: langLabel
      });
    });

    const copyBtn = header.querySelector('.code-copy-btn');
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(codeEl.textContent || '');
        copyBtn.innerHTML = '<i class="fa-solid fa-check"></i> <span>已複製</span>';
        copyBtn.classList.add('copied');
        setTimeout(() => {
          copyBtn.innerHTML = '<i class="fa-regular fa-copy"></i> <span>複製</span>';
          copyBtn.classList.remove('copied');
        }, 1600);
      } catch {
        showToast('複製失敗，請手動選取複製', 'warning');
      }
    });

    preEl.parentNode.insertBefore(wrapper, preEl);
    wrapper.append(header, preEl);
  });

  // 7. 讓所有外部連結在新分頁開啟
  container.querySelectorAll('a[href]').forEach((a) => {
    a.target = '_blank';
    a.rel = 'noopener noreferrer';
  });
}

// 綁定支援 macOS / Windows 注音與中文輸入法防誤觸的 Enter 事件
function bindEnterWithIME(inputElement, onEnterCallback, allowShiftEnter = false) {
  if (!inputElement) return;

  let isComposing = false;

  inputElement.addEventListener('compositionstart', () => {
    isComposing = true;
  });

  inputElement.addEventListener('compositionend', () => {
    // 延遲 80ms 釋放，確保緊隨在 compositionend 後面的那次 Enter keydown 必定被攔截
    setTimeout(() => {
      isComposing = false;
    }, 80);
  });

  inputElement.addEventListener('keydown', (e) => {
    // 1. 若處於組字狀態，或觸發了輸入法專屬虛擬碼 (229 / Process)，一律略過
    if (isComposing || e.isComposing || e.keyCode === 229 || e.key === 'Process') {
      return;
    }

    // 2. 判斷是否為純 Enter（排除 Shift + Enter 換行）
    if (e.key === 'Enter' && (!allowShiftEnter || !e.shiftKey)) {
      e.preventDefault();
      onEnterCallback(e);
    }
  });
}

// 自訂毛玻璃輸入彈窗（取代瀏覽器原生 prompt，支援中文輸入法防誤觸與 Esc 取消）
const showCustomPrompt = (() => {
  let initialized = false;
  let activeResolver = null;
  let modal, titleEl, msgEl, inputEl, confirmBtn, cancelBtn, closeBtn;

  function finish(value) {
    if (!modal) return;
    modal.classList.add('hidden');
    if (activeResolver) {
      const resolve = activeResolver;
      activeResolver = null;
      resolve(value);
    }
  }

  function initOnce() {
    if (initialized) return true;
    modal = document.getElementById('customPromptModal');
    titleEl = document.getElementById('customPromptTitle');
    msgEl = document.getElementById('customPromptMessage');
    inputEl = document.getElementById('customPromptInput');
    confirmBtn = document.getElementById('customPromptConfirmBtn');
    cancelBtn = document.getElementById('customPromptCancelBtn');
    closeBtn = document.getElementById('customPromptCloseBtn');

    if (!modal || !inputEl) return false;

    confirmBtn?.addEventListener('click', () => finish(inputEl.value));
    cancelBtn?.addEventListener('click', () => finish(null));
    closeBtn?.addEventListener('click', () => finish(null));

    modal.addEventListener('click', (e) => {
      if (e.target === modal) finish(null);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !modal.classList.contains('hidden')) {
        finish(null);
      }
    });

    bindEnterWithIME(inputEl, () => finish(inputEl.value), false);
    initialized = true;
    return true;
  }

  return function ({
    title = '輸入名稱',
    message = '',
    defaultValue = '',
    placeholder = '請輸入名稱...'
  } = {}) {
    if (!initOnce()) {
      return Promise.resolve(window.prompt(message || title, defaultValue));
    }

    if (activeResolver) {
      activeResolver(null);
      activeResolver = null;
    }

    if (titleEl) titleEl.textContent = title;
    if (msgEl) {
      msgEl.textContent = message;
      msgEl.style.display = message ? '' : 'none';
    }
    inputEl.value = defaultValue;
    inputEl.placeholder = placeholder;
    modal.classList.remove('hidden');

    requestAnimationFrame(() => {
      inputEl.focus();
      inputEl.select();
    });

    return new Promise((resolve) => {
      activeResolver = resolve;
    });
  };
})();

// 自訂毛玻璃確認彈窗（取代瀏覽器原生 confirm）
const showCustomConfirm = (() => {
  let initialized = false;
  let activeResolver = null;
  let modal, titleGroupEl, iconEl, titleEl, msgEl, okBtn, cancelBtn, closeBtn;

  function finish(result) {
    if (!modal) return;
    modal.classList.add('hidden');
    if (activeResolver) {
      const resolve = activeResolver;
      activeResolver = null;
      resolve(Boolean(result));
    }
  }

  function initOnce() {
    if (initialized) return true;
    modal = document.getElementById('customConfirmModal');
    titleGroupEl = document.getElementById('customConfirmTitleGroup');
    iconEl = document.getElementById('customConfirmIcon');
    titleEl = document.getElementById('customConfirmTitle');
    msgEl = document.getElementById('customConfirmMessage');
    okBtn = document.getElementById('customConfirmOkBtn');
    cancelBtn = document.getElementById('customConfirmCancelBtn');
    closeBtn = document.getElementById('customConfirmCloseBtn');

    if (!modal || !okBtn) return false;

    okBtn.addEventListener('click', () => finish(true));
    cancelBtn?.addEventListener('click', () => finish(false));
    closeBtn?.addEventListener('click', () => finish(false));

    modal.addEventListener('click', (e) => {
      if (e.target === modal) finish(false);
    });

    document.addEventListener('keydown', (e) => {
      if (modal.classList.contains('hidden')) return;
      if (e.key === 'Escape') {
        finish(false);
      }
    });

    initialized = true;
    return true;
  }

  return function ({
    title = '確認操作',
    message = '確定要執行此操作嗎？',
    confirmText = '確定',
    cancelText = '取消',
    danger = false
  } = {}) {
    if (!initOnce()) {
      return Promise.resolve(window.confirm(message));
    }

    if (activeResolver) {
      activeResolver(false);
      activeResolver = null;
    }

    if (titleEl) titleEl.textContent = title;
    if (msgEl) msgEl.textContent = message;
    if (okBtn) {
      okBtn.textContent = confirmText;
      okBtn.classList.toggle('danger', danger);
    }
    if (cancelBtn) cancelBtn.textContent = cancelText;
    if (titleGroupEl) titleGroupEl.classList.toggle('is-danger', danger);
    if (iconEl) {
      iconEl.className = danger
        ? 'fa-solid fa-triangle-exclamation'
        : 'fa-solid fa-circle-question';
    }

    modal.classList.remove('hidden');
    requestAnimationFrame(() => okBtn.focus());

    return new Promise((resolve) => {
      activeResolver = resolve;
    });
  };
})();

// ========== 研究報告 PDF 匯出（隱藏 iframe + 原生列印另存 PDF） ==========
function exportResearchToPDF(topic, reportHtml) {
  if (!reportHtml || !reportHtml.trim()) {
    showToast('目前沒有可匯出的研究報告內容喔～', 'warning');
    return;
  }
  reportHtml = sanitizeHtml(reportHtml);

  const safeTitle = (topic || '未命名研究主題').trim();
  const nowStr = new Date().toLocaleString('zh-TW', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit'
  });

  const printDocHtml = `<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8">
  <title>月讀醬研究報告_${escapeHtml(safeTitle)}</title>
  <style>
    @page {
      size: A4;
      margin: 18mm 16mm;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: #1f1b2e;
      font-family: "PingFang TC", "Noto Sans TC", "Microsoft JhengHei", -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 11pt;
      line-height: 1.72;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }
    .report-cover-header {
      border-bottom: 2px solid #7c5cff;
      padding-bottom: 12px;
      margin-bottom: 22px;
    }
    .report-badge {
      display: inline-block;
      font-size: 8.5pt;
      font-weight: 600;
      color: #6b4ce6;
      background: #f2edff;
      padding: 3px 10px;
      border-radius: 999px;
      margin-bottom: 8px;
    }
    .report-main-title {
      margin: 0 0 6px;
      font-size: 20pt;
      color: #1a142d;
      line-height: 1.3;
    }
    .report-meta {
      font-size: 9pt;
      color: #6b6680;
    }
    h1, h2, h3, h4 {
      color: #251c42;
      page-break-after: avoid;
      break-after: avoid;
    }
    h1 { font-size: 15.5pt; margin: 22px 0 10px; border-bottom: 1px solid #e6e0f8; padding-bottom: 4px; }
    h2 { font-size: 13.5pt; margin: 18px 0 8px; color: #5b3fd6; }
    h3 { font-size: 11.8pt; margin: 14px 0 6px; }
    p { margin: 0 0 10px; text-align: justify; }
    ul, ol { margin: 6px 0 12px; padding-left: 22px; }
    li { margin-bottom: 4px; }
    blockquote {
      margin: 12px 0;
      padding: 8px 14px;
      border-left: 3.5px solid #8c6eff;
      background: #f7f4ff;
      color: #3d3556;
      border-radius: 0 6px 6px 0;
      break-inside: avoid;
    }
    code {
      font-family: "JetBrains Mono", Menlo, Consolas, monospace;
      font-size: 9.5pt;
      background: #f3effc;
      color: #6a38c2;
      padding: 1px 5px;
      border-radius: 4px;
    }
    pre {
      margin: 12px 0;
      padding: 10px 12px;
      border: 1px solid #e2daf5;
      border-radius: 8px;
      background: #faf9fd;
      white-space: pre-wrap;
      word-break: break-word;
      break-inside: avoid;
    }
    pre code {
      background: transparent;
      color: #241e38;
      padding: 0;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 14px 0;
      font-size: 9.8pt;
      break-inside: avoid;
    }
    th, td {
      border: 1px solid #d9d1ee;
      padding: 7px 10px;
      text-align: left;
    }
    th {
      background: #f2edff;
      color: #2c2150;
      font-weight: 600;
    }
    a {
      color: #5b3fd6;
      text-decoration: underline;
      word-break: break-all;
    }
    hr {
      border: none;
      border-top: 1px solid #e6e0f8;
      margin: 18px 0;
    }
    .report-footer {
      margin-top: 28px;
      padding-top: 10px;
      border-top: 1px solid #e6e0f8;
      font-size: 8.5pt;
      color: #857f99;
      text-align: right;
    }
  </style>
</head>
<body>
  <header class="report-cover-header">
    <div class="report-badge">Tsukuyomi Research Studio</div>
    <h1 class="report-main-title">${escapeHtml(safeTitle)}</h1>
    <div class="report-meta">生成時間：${escapeHtml(nowStr)}</div>
  </header>

  <main class="report-body">
    ${reportHtml}
  </main>

  <footer class="report-footer">
    Generated by Tsukuyomi Chat (月讀醬)
  </footer>
</body>
</html>`;

  // 若前一次列印 iframe 還留著先清掉，避免殘留
  document.getElementById('pdf-print-iframe')?.remove();

  const iframe = document.createElement('iframe');
  iframe.id = 'pdf-print-iframe';
  iframe.style.position = 'fixed';
  iframe.style.right = '0';
  iframe.style.bottom = '0';
  iframe.style.width = '0';
  iframe.style.height = '0';
  iframe.style.border = '0';
  document.body.appendChild(iframe);

  const iframeWin = iframe.contentWindow;
  const iframeDoc = iframe.contentDocument || iframeWin.document;
  iframeDoc.open();
  iframeDoc.write(printDocHtml);
  iframeDoc.close();

  const originalTitle = document.title;
  document.title = `月讀醬研究報告_${safeTitle}`;

  iframeWin.onafterprint = () => {
    document.title = originalTitle;
    setTimeout(() => iframe.remove(), 300);
  };

  setTimeout(() => {
    iframeWin.focus();
    iframeWin.print();
  }, 150);
}

// 音訊許可（首次點擊或按鍵）
document.addEventListener("click", () => { userHasInteracted = true; }, { once: true });
document.addEventListener("keydown", () => { userHasInteracted = true; }, { once: true });

// TTS 播放與重播
function safePlayAudio(url) {
  if (!userHasInteracted) {
    console.warn("尚未有使用者互動，音訊播放被跳過");
    return;
  }
  if (currentAudio) {
    currentAudio.pause();
    currentAudio.currentTime = 0;
  }
  currentAudio = new Audio(url);
  currentAudio.addEventListener("canplaythrough", () => {
    currentAudio.play().catch(err => console.warn("播放語音失敗：", err));
  });
}

function replayLastAudio() {
  if (!lastAudioUrl) {
    showToast('還沒有語音可以重播喔 (´;ω;`)', 'warning');
    return;
  }
  if (!userHasInteracted) {
    showToast('請先互動後才能播放語音 (´;ω;`)', 'warning');
    return;
  }
  safePlayAudio(lastAudioUrl);
}

// 親密度顯示更新
function updateIntimacyDisplay() {
  let levelName = "冷淡";
  if (intimacyLevel >= 90) levelName = "羈絆";
  else if (intimacyLevel >= 60) levelName = "親密";
  else if (intimacyLevel >= 30) levelName = "普通";

  const textElem = document.getElementById("intimacy-text");
  const barElem = document.getElementById("intimacy-bar-fill");
  if (textElem) textElem.textContent = `親密度：${intimacyLevel} (${levelName})`;
  if (barElem) barElem.style.width = `${Math.min(100, Math.max(0, intimacyLevel))}%`;
}

// 頁面載入時向後端同步最新親密度
async function syncIntimacyFromServer() {
  try {
    const res = await fetch('/get_intimacy', { method: 'GET' });
    if (!res.ok) return;
    const data = await res.json();
    if (typeof data.intimacy === 'number') {
      intimacyLevel = data.intimacy;
      localStorage.setItem("intimacyLevel", intimacyLevel);
      updateIntimacyDisplay();
    }
  } catch (e) {
    console.debug('[Intimacy] 同步失敗，沿用本地快取:', e);
  }
}

// 更新聊天框內的模型名稱徽章與選單勾選狀態
function updateChatModelBadge(modelName, syncVision = true) {
  const modelNameEl = document.getElementById('current-model-name');
  if (modelNameEl && modelName) {
    const shortName = modelName.includes('/') ? modelName.split('/').pop() : modelName;
    modelNameEl.textContent = shortName;
    modelNameEl.title = modelName;
  }

  document.querySelectorAll('.model-option').forEach(opt => {
    opt.classList.toggle('selected', opt.dataset.model === modelName);
  });

  if (syncVision && modelName) {
    updateVisionCapability(modelName);
    updateThinkingCapability(modelName);
  }
}

// =================== 主應用 IIFE ===================
(function () {
  'use strict';

  // ========== 1. 權限與使用條款 Modal ==========
  function initAudioPermission() {
    const overlay = document.getElementById("audio-permission-overlay");
    if (!overlay) return;
    overlay.style.transition = "opacity 0.6s ease";
    overlay.style.opacity = "0";
    setTimeout(() => { overlay.style.display = "none"; }, 600);
    localStorage.setItem("hasVisited", "true");
  }

  function showTerms() {
    const modal = document.getElementById("termsModal");
    if (modal) modal.style.display = "block";
  }

  function closeTerms() {
    const modal = document.getElementById("termsModal");
    if (modal) modal.style.display = "none";
  }

  window.initAudioPermission = initAudioPermission;
  window.showTerms = showTerms;
  window.closeTerms = closeTerms;

  // ========== 2. 背景粒子 ==========
  let particlesContainer = null;
  if (window.tsParticles) {
    tsParticles.load("particles-js", {
      fpsLimit: 60,
      background: { color: "#111" },
      particles: {
        number: { value: 40, density: { enable: true, area: 800 } },
        color: { value: ["#a58aff", "#ff92c8", "#8844cc"] },
        shape: { type: "circle" },
        opacity: {
          value: 0.5,
          random: true,
          anim: { enable: true, speed: 0.5, opacity_min: 0.1, sync: false }
        },
        size: {
          value: 3,
          random: true,
          anim: { enable: true, speed: 3, size_min: 1, sync: false }
        },
        move: {
          enable: true,
          speed: 1,
          direction: "none",
          random: true,
          straight: false,
          outModes: "out"
        }
      },
      interactivity: {
        events: {
          onHover: { enable: true, mode: "grab" },
          onClick: { enable: true, mode: "push" }
        },
        modes: {
          grab: { distance: 140, links: { opacity: 0.5 } },
          push: { quantity: 3 }
        }
      },
      detectRetina: true
    }).then((container) => {
      particlesContainer = container || null;
      window._syncRenderPauseState?.();
    }).catch(() => {});
  }

  // 依頁面可見性、當前視圖與 Live2D 展開狀態暫停或恢復渲染迴圈，降低閒置 GPU/CPU 消耗
  window._syncRenderPauseState = function () {
    const isPageHidden = document.hidden;
    const chatView = document.getElementById('chat-view');
    const isChatVisible = !chatView || chatView.classList.contains('active');
    const isLive2DCollapsed = document.querySelector('.container')?.classList.contains('chat-expanded');

    if (particlesContainer) {
      if (isPageHidden) {
        particlesContainer.pause?.();
      } else {
        particlesContainer.play?.();
      }
    }

    const live2d = window.app?.live2d;
    if (live2d) {
      if (isPageHidden || !isChatVisible || isLive2DCollapsed) {
        live2d.pause();
      } else {
        live2d.resume();
      }
    }
  };
  document.addEventListener('visibilitychange', () => window._syncRenderPauseState?.());

  // ========== 3. Live2D 控制器 ==========
  const EMOTION_MOTION_MAP = {
    joy: 'Tap',
    happy: 'Tap',
    excited: 'Tap',
    love: 'Tap',
    smile: 'Tap',
    shy: 'FlickUp',
    blush: 'FlickUp',
    cute: 'FlickUp',
    embarrassed: 'FlickUp',
    nervous: 'FlickUp',
    sad: 'FlickDown',
    angry: 'Flick@Body',
    surprised: 'Flick',
    neutral: 'Idle'
  };

  class Live2DController {
    constructor() {
      this.model = null;
      this.app = null;
      this.isPaused = false;
    }

    async init() {
      const live2dPanel = document.querySelector('.live2d-panel');
      const live2dArea = document.getElementById('live2d-area');
      if (!live2dPanel || !live2dArea || !window.PIXI) return;

      this.app = new PIXI.Application({
        width: 400,
        height: live2dPanel.clientHeight,
        backgroundAlpha: 0,
        resizeTo: live2dPanel
      });
      live2dArea.appendChild(this.app.view);

      try {
        this.model = await PIXI.live2d.Live2DModel.from(
          "/static/model/hiyori/runtime/hiyori_pro_t11.model3.json"
        );
        window.live2dModel = this.model;
        this.model.scale.set(0.17);
        this.model.anchor.set(0.5, 0.5);
        this.model.x = this.app.renderer.width / 2;
        this.model.y = this.app.renderer.height / 2;
        this.app.stage.addChild(this.model);
        this.app.renderer.render(this.app.stage);
        window.addEventListener("resize", () => this.handleResize());
        window._syncRenderPauseState?.();
      } catch (err) {
        console.error("載入 Live2D 模型失敗:", err);
      }
    }

    pause() {
      if (!this.app?.ticker || this.isPaused) return;
      this.app.ticker.stop();
      this.isPaused = true;
    }

    resume() {
      if (!this.app?.ticker || !this.isPaused) return;
      this.app.ticker.start();
      this.isPaused = false;
    }

    handleResize() {
      if (!this.model || !this.app) return;
      const live2dPanel = document.querySelector('.live2d-panel');
      if (!live2dPanel) return;
      this.app.renderer.resize(400, live2dPanel.clientHeight);
      this.model.x = this.app.renderer.width / 2;
      this.model.y = this.app.renderer.height / 2;
      this.app.renderer.render(this.app.stage);
    }

    playMotion(motionName) {
      if (!this.model || this.isPaused) return;
      try {
        this.model.motion(motionName);
      } catch (err) {
        console.error("播放動作失敗:", err);
      }
    }

    playEmotion(emotionTag) {
      if (!emotionTag) return;
      const key = String(emotionTag).trim().toLowerCase();
      const motion = EMOTION_MOTION_MAP[key];
      if (motion) this.playMotion(motion);
    }
  }

  // ========== 4. 聊天管理器與文字清洗工具 ==========

  // 匹配標準 [emotion:xxx] 以及模型偶爾自創的 [cute:blush]、[shy]、[joy:smile] 等情緒標籤
  const EMOTION_TAG_REGEX = /\[(?:emotion|mood|feeling|joy|sad|angry|neutral|cute|shy|happy|blush|smile|love|excited|surprised|nervous|embarrassed)(?:\s*[:：]\s*[a-zA-Z0-9_\s-]+)?\]/gi;
  // 匹配句首任何 [xxx:yyy] 形式的角色狀態標籤（如 [action:wave]）
  const LEADING_COLON_TAG_REGEX = /^\s*\[[a-zA-Z_-]+\s*[:：]\s*[a-zA-Z0-9_\s-]+\]\s*/;

  function extractEmotionTag(text) {
    if (!text) return null;
    const explicit = text.match(/\[(?:emotion|mood|feeling)\s*[:：]\s*([a-zA-Z0-9_-]+)\]/i);
    if (explicit && explicit[1]) return explicit[1].toLowerCase();
    const shorthand = text.match(/\[(joy|sad|angry|neutral|cute|shy|happy|blush|smile|love|excited|surprised|nervous|embarrassed)(?:\s*[:：]\s*([a-zA-Z0-9_-]+))?\]/i);
    if (shorthand) return (shorthand[2] || shorthand[1]).toLowerCase();
    return null;
  }

  function removeEmotionTag(text) {
    if (!text) return "";
    let cleaned = text;

    // 1. 若模型把 "User: ... Assistant: ..." 連在一起輸出，只截取 Assistant: 之後的回覆
    const assistantSplit = cleaned.split(/(?:Assistant|月讀醬|Bot)\s*[:：]/i);
    if (assistantSplit.length > 1 && /^\s*(?:User|使用者|主人)\s*[:：]/i.test(cleaned)) {
      cleaned = assistantSplit.slice(1).join("").trim();
    } else {
      cleaned = cleaned.replace(/^\s*(?:Assistant|User|月讀醬|月讀|Bot)\s*[:：]\s*/i, "");
    }

    // 2. 截斷模型在結尾自己腦補的下一輪 User: 對話
    cleaned = cleaned.split(/\n\s*(?:User|使用者|主人)\s*[:：]/i)[0];

    // 3. 移除標準與變體情緒標籤（含 [emotion:xxx]、[cute:blush] 等）
    cleaned = cleaned.replace(EMOTION_TAG_REGEX, "");
    cleaned = cleaned.replace(LEADING_COLON_TAG_REGEX, "");

    return cleaned.trim();
  }

  // 通用思考標籤匹配規則：通吃 <|channel>thought, <channel|>, </|channel>, <|/channel|>, <think>, </think>, <|thought|> 等所有變體
  const THINK_OPEN_REGEX = /(?:<[\|\/]*channel[\|\/]*>\s*(?:thought\b)?|<[\|\/]*(?:think|thought)[\|\/]*>)/i;
  const THINK_CLOSE_REGEX = /(?:<[\|\/]*channel[\|\/]*>|<[\|\/]*(?:think|thought)[\|\/]*>)/i;
  const STRAY_TAGS_GLOBAL_REGEX = /(?:<[\|\/]*channel[\|\/]*>\s*(?:thought\b)?|<[\|\/]*(?:think|thought)[\|\/]*>)/gi;
  // 攔截串流過程中停在字尾、尚未打完的半截標籤（例如 "<|chan"、"[emotion:jo"、"[cute:bl"）
  const TRAILING_PARTIAL_TAG_REGEX = /(?:<[\|\/]*[a-z]*[\|\/]*|\[(?:emotion|mood|joy|sad|angry|neutral|cute|shy|happy|blush)[a-z0-9_\s:-]*)$/i;

  // 1. 靜態與歷史訊息雙重保險解析
  function extractClientThinking(rawText) {
    if (!rawText) return { thinking: "", cleanText: "" };
    const blockRegex = /(?:<[\|\/]*channel[\|\/]*>\s*(?:thought\b)?|<[\|\/]*(?:think|thought)[\|\/]*>)([\s\S]*?)(?:<[\|\/]*channel[\|\/]*>|<[\|\/]*(?:think|thought)[\|\/]*>)/gi;
    const thoughts = [];
    let withoutThink = rawText.replace(blockRegex, (_, content) => {
      if (content && content.trim()) thoughts.push(content.trim());
      return "";
    });
    // 清除任何殘留的孤立標籤（含 </|channel>）
    withoutThink = withoutThink.replace(STRAY_TAGS_GLOBAL_REGEX, "");

    return {
      thinking: thoughts.join("\n\n").replace(STRAY_TAGS_GLOBAL_REGEX, "").trim(),
      cleanText: removeEmotionTag(withoutThink)
    };
  }

  // 2. 即時串流解析器：支援思考標籤尚未閉合時的即時分離，並隱藏尾端半截標籤
  function parseStreamingContent(rawText) {
    if (!rawText) return { thinking: "", answer: "", isThinking: false };

    const openMatch = rawText.match(THINK_OPEN_REGEX);
    if (!openMatch) {
      // 若開頭正在輸出半截標籤（如 `<|chan` 或 `</|`），暫時不顯示文字以免閃爍
      if (/^\s*<[\|\/]*[a-z]*[\|\/]*$/i.test(rawText)) {
        return { thinking: "", answer: "", isThinking: true };
      }
      const cleanAns = removeEmotionTag(rawText.replace(STRAY_TAGS_GLOBAL_REGEX, ""))
        .replace(TRAILING_PARTIAL_TAG_REGEX, "");
      return { thinking: "", answer: cleanAns, isThinking: false };
    }

    const afterOpen = rawText.slice(openMatch.index + openMatch[0].length);
    const closeMatch = afterOpen.match(THINK_CLOSE_REGEX);

    if (!closeMatch) {
      // 思考進行中（尚未收到閉合標籤），抹除尾端可能正在生成的半截 `</|chan`
      const cleanThinking = afterOpen
        .replace(/^\s+/, "")
        .replace(TRAILING_PARTIAL_TAG_REGEX, "");
      return {
        thinking: cleanThinking,
        answer: "",
        isThinking: true
      };
    }

    // 思考已閉合，開始串流輸出正式回答
    const thinkingPart = afterOpen
      .slice(0, closeMatch.index)
      .replace(STRAY_TAGS_GLOBAL_REGEX, "")
      .trim();

    const answerRaw = afterOpen
      .slice(closeMatch.index + closeMatch[0].length)
      .replace(STRAY_TAGS_GLOBAL_REGEX, "");

    const cleanAnswer = removeEmotionTag(answerRaw).replace(TRAILING_PARTIAL_TAG_REGEX, "");

    return {
      thinking: thinkingPart,
      answer: cleanAnswer,
      isThinking: false
    };
  }

  // 建立參考來源 DOM 區塊（共用輔助函數；RAG 來源點擊可展開引用原文抽屜）
  function createSourcesElement(sources) {
    if (!Array.isArray(sources) || sources.length === 0) return null;
    const sourcesDiv = document.createElement('div');
    sourcesDiv.className = 'chat-search-sources';
    sourcesDiv.innerHTML = '<span><i class="fa-solid fa-bookmark"></i> 參考來源：</span>';

    sources.forEach((src, idx) => {
      if (!src) return;
      if (src.url && isSafeHttpUrl(src.url)) {
        if (src.snippet) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'chat-source-chip';
          btn.title = `${src.title || src.url}（點擊預覽摘要）`;
          btn.innerHTML = `<i class="fa-solid fa-globe"></i><span>${escapeHtml(src.title || src.url)}</span>`;
          btn.addEventListener('click', () => {
            window.app?.citationDrawer?.open(sources, idx);
          });
          sourcesDiv.appendChild(btn);
        } else {
          const a = document.createElement('a');
          a.href = src.url;
          a.target = '_blank';
          a.rel = 'noopener noreferrer';
          a.className = 'chat-source-link';
          a.textContent = src.title || src.url;
          a.title = src.title || src.url;
          sourcesDiv.appendChild(a);
        }
      } else if (src.title || src.url) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'chat-source-chip';
        const iconClass = src.doc_type === 'code' ? 'fa-file-code' : 'fa-file-lines';
        btn.title = `${src.title || src.url}（點擊檢視模型讀到的原文段落）`;
        btn.innerHTML = `<i class="fa-regular ${iconClass}"></i><span>${escapeHtml(src.title || src.url)}</span>`;
        btn.addEventListener('click', () => {
          window.app?.citationDrawer?.open(sources, idx);
        });
        sourcesDiv.appendChild(btn);
      }
    });
    return sourcesDiv;
  }

  class ChatManager {
    constructor() {
      this.storageKey = 'tsukuyomi_chat_data';
      this.data = this.loadData();
      this.currentRoom = null;
      this.useWebSearch = false;
      this.activeTypeWriterTimer = null;
      this.abortController = null;
      this.pendingImages = [];
      this.autoTitlingRooms = new Set();
      this.thinkingLevel = localStorage.getItem('tsukuyomi_thinking_level') || 'auto';

      this.chatHistory = document.querySelector('.chat-history');
      this.chatMessages = document.getElementById('chat-messages');
      this.chatInput = document.getElementById('chatInput');
      this.sendBtn = document.getElementById('sendBtn');
      this.webSearchBtn = document.getElementById('webSearchToggleBtn');
      this.newChatBtn = document.getElementById('newChatBtn');
      this.typingIndicator = document.getElementById('typing-indicator');
      this.inputArea = document.getElementById('chat-input-area');
      this.scrollToBottomBtn = document.getElementById('scrollToBottomBtn');
      this.imagePreviewBar = document.getElementById('chatImagePreviewBar');
      this.imageUploadInput = document.getElementById('imageUpload');
      this.quickUploadImageBtn = document.getElementById('quickUploadImageBtn');
      this.thinkingBtn = document.getElementById('thinkingLevelBtn');
      this.thinkingLabel = document.getElementById('thinkingLevelLabel');
      this.thinkingPopover = document.getElementById('thinkingLevelPopover');
      this.searchBox = document.getElementById('chatSearchBox');
      this.searchToggleBtn = document.getElementById('toggleChatSearchBtn');
      this.searchInput = document.getElementById('chatSearchInput');
      this.searchClearBtn = document.getElementById('chatSearchClearBtn');
      this.tempChatBtn = document.getElementById('tempChatBtn');
      this.quotePreviewBar = document.getElementById('chatQuotePreviewBar');
      this.quotePreviewText = document.getElementById('chatQuotePreviewText');
      this.quoteClearBtn = document.getElementById('chatQuoteClearBtn');
      this.textQuotePopover = document.getElementById('textQuotePopover');
      this.textQuoteActionBtn = document.getElementById('textQuoteActionBtn');
      this.roomActionMenu = document.getElementById('chatRoomActionMenu');
      this.activeMenuRoom = null;
      this.activeMenuRowEl = null;
      this.pendingQuote = '';
      this._activeSelectedText = '';
      this._quoteSelectionTimer = null;
      this.isTemporaryChat = false;
      this.tempMessages = [];
      this.searchQuery = '';
      this.pendingHighlightMsgIndex = null;

      this.initEventListeners();
      this._initRoomActionMenu();
      this.renderSidebar();
      this.selectFirstRoom();
    }

    loadData() {
      try {
        const data = localStorage.getItem(this.storageKey);
        return data ? JSON.parse(data) : {};
      } catch (e) {
        console.error("載入聊天數據失敗:", e);
        return {};
      }
    }

    saveData() {
      try {
        localStorage.setItem(this.storageKey, JSON.stringify(this.data));
      } catch (e) {
        // 若圖片累積導致 localStorage 滿載，僅清除舊訊息的圖片欄位保留純文字重存
        if (e.name === 'QuotaExceededError') {
          try {
            Object.values(this.data).forEach(room => {
              (room.messages || []).slice(0, -6).forEach(m => {
                delete m.images;
                if (m.stats?.request) delete m.stats.request;
                if (Array.isArray(m.versions)) {
                  m.versions.forEach(v => { if (v?.stats?.request) delete v.stats.request; });
                }
              });
            });
            localStorage.setItem(this.storageKey, JSON.stringify(this.data));
            return;
          } catch (retryErr) {
            console.error("清理舊圖與請求快照後仍無法保存聊天數據:", retryErr);
          }
        }
        console.error("保存聊天數據失敗:", e);
      } finally {
        this.updateBackupStats?.();
      }
    }

    compressImageFile(file, maxSide = 1024, quality = 0.85) {
      return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (e) => {
          const img = new Image();
          img.onload = () => {
            let { width, height } = img;
            if (width > maxSide || height > maxSide) {
              const ratio = Math.min(maxSide / width, maxSide / height);
              width = Math.round(width * ratio);
              height = Math.round(height * ratio);
            }
            const canvas = document.createElement('canvas');
            canvas.width = width;
            canvas.height = height;
            canvas.getContext('2d').drawImage(img, 0, 0, width, height);
            resolve(canvas.toDataURL('image/jpeg', quality));
          };
          img.onerror = reject;
          img.src = e.target.result;
        };
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });
    }

    async addImageFiles(fileList) {
      if (!fileList || fileList.length === 0) return;
      if (!AppState.supportsVision) {
        showToast('目前模型不支援圖片辨識，請先切換至 Gemma 3 (4B+) 或 Gemma 4', 'warning', 3200);
        return;
      }

      const maxImages = 4;
      for (const file of fileList) {
        if (!file.type || !file.type.startsWith('image/')) continue;
        if (this.pendingImages.length >= maxImages) {
          showToast(`單次最多附上 ${maxImages} 張圖片喔～`, 'warning');
          break;
        }
        try {
          const dataUrl = await this.compressImageFile(file);
          this.pendingImages.push(dataUrl);
        } catch (err) {
          console.error('圖片讀取失敗:', err);
          showToast('圖片讀取失敗 (´;ω;`)', 'error');
        }
      }
      this.renderImagePreviews();
    }

    renderImagePreviews() {
      if (!this.imagePreviewBar) return;
      this.imagePreviewBar.innerHTML = '';

      if (this.pendingImages.length === 0) {
        this.imagePreviewBar.classList.add('hidden');
        return;
      }

      this.imagePreviewBar.classList.remove('hidden');
      this.pendingImages.forEach((dataUrl, idx) => {
        const item = document.createElement('div');
        item.className = 'chat-image-preview-item';
        item.innerHTML = `
          <img src="${dataUrl}" alt="待傳送圖片">
          <button type="button" class="chat-image-remove-btn" title="移除圖片">
            <i class="fa-solid fa-xmark"></i>
          </button>
        `;
        item.querySelector('img').addEventListener('click', () => openImageLightbox(this.pendingImages, idx));
        item.querySelector('.chat-image-remove-btn').addEventListener('click', () => {
          this.pendingImages.splice(idx, 1);
          this.renderImagePreviews();
        });
        this.imagePreviewBar.appendChild(item);
      });
    }

    stopActiveTypeWriter() {
      if (this.activeTypeWriterTimer) {
        clearTimeout(this.activeTypeWriterTimer);
        this.activeTypeWriterTimer = null;
      }
    }

    stopGeneration() {
      if (this.abortController) {
        this.abortController.abort();
        this.abortController = null;
      }
    }

    initEventListeners() {
      this.sendBtn?.addEventListener('click', () => {
        if (AppState.isChatting) {
          this.stopGeneration();
        } else {
          this.sendMessage();
        }
      });
      this.newChatBtn?.addEventListener('click', () => this.createNewRoom());

      if (this.webSearchBtn) {
        this.webSearchBtn.addEventListener('click', () => {
          this.useWebSearch = !this.useWebSearch;
          this.webSearchBtn.classList.toggle('active-search', this.useWebSearch);
          this.webSearchBtn.title = this.useWebSearch ? '已開啟聯網搜尋（點擊關閉）' : '開啟聯網搜尋';
          showToast(
            this.useWebSearch ? '已開啟聯網搜尋模式' : '已切換回一般對話模式',
            'info',
            2000
          );
        });
      }
      // Thinking Level 切換選單 (Instant / Auto / Thinking)
      const updateThinkingUI = (level) => {
        const labels = { instant: 'Instant', auto: 'Auto', deep: 'Thinking' };
        this.thinkingLevel = labels[level] ? level : 'auto';
        localStorage.setItem('tsukuyomi_thinking_level', this.thinkingLevel);

        if (this.thinkingLabel) {
          this.thinkingLabel.textContent = labels[this.thinkingLevel];
        }
        this.thinkingBtn?.classList.toggle('is-deep', this.thinkingLevel === 'deep');
        this.thinkingBtn?.classList.toggle('is-instant', this.thinkingLevel === 'instant');

        this.thinkingPopover?.querySelectorAll('.thinking-option-item').forEach(item => {
          item.classList.toggle('selected', item.dataset.level === this.thinkingLevel);
        });
      };

      updateThinkingUI(this.thinkingLevel);

      const closeThinkingPopover = () => {
        this.thinkingPopover?.classList.add('hidden');
        this.thinkingBtn?.setAttribute('aria-expanded', 'false');
      };
      FloatingMenuManager.register('thinkingLevel', closeThinkingPopover);

      this.thinkingBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        const willOpen = this.thinkingPopover?.classList.contains('hidden');
        if (willOpen) {
          FloatingMenuManager.closeAll('thinkingLevel');
        }
        this.thinkingPopover?.classList.toggle('hidden', !willOpen);
        this.thinkingBtn?.setAttribute('aria-expanded', String(Boolean(willOpen)));
      });

      this.thinkingPopover?.querySelectorAll('.thinking-option-item').forEach(item => {
        item.addEventListener('click', (e) => {
          e.stopPropagation();
          updateThinkingUI(item.dataset.level);
          closeThinkingPopover();
        });
      });

      document.addEventListener('click', (e) => {
        if (!e.target.closest('.thinking-level-wrapper')) {
          closeThinkingPopover();
        }
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          closeThinkingPopover();
        }
      });

      // 圖片入口 1：「+」選單點擊上傳圖片
      this.quickUploadImageBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        if (!AppState.supportsVision) {
          showToast('目前模型僅支援純文字，請切換至 Gemma 3 (4B+) 或 Gemma 4', 'warning', 3200);
          return;
        }
        window.app?.file?.closeQuickMenu();
        this.imageUploadInput?.click();
      });

      this.imageUploadInput?.addEventListener('change', (e) => {
        this.addImageFiles(e.target.files);
        e.target.value = '';
      });

      // 圖片入口 2：輸入框直接 Cmd+V / Ctrl+V 貼上截圖
      this.chatInput?.addEventListener('paste', (e) => {
        const items = e.clipboardData?.items;
        if (!items) return;
        const imgFiles = [];
        for (const item of items) {
          if (item.type?.startsWith('image/')) {
            const file = item.getAsFile();
            if (file) imgFiles.push(file);
          }
        }
        if (imgFiles.length > 0) {
          e.preventDefault();
          this.addImageFiles(imgFiles);
        }
      });

      // 圖片入口 3：拖曳圖片到輸入框
      this.inputArea?.addEventListener('dragover', (e) => {
        e.preventDefault();
        if (AppState.supportsVision) {
          this.inputArea.classList.add('is-dragover');
        }
      });
      this.inputArea?.addEventListener('dragleave', () => {
        this.inputArea.classList.remove('is-dragover');
      });
      this.inputArea?.addEventListener('drop', (e) => {
        e.preventDefault();
        this.inputArea.classList.remove('is-dragover');
        const files = Array.from(e.dataTransfer?.files || []);
        if (files.some(f => f.type?.startsWith('image/'))) {
          this.addImageFiles(files);
        }
      });

      bindEnterWithIME(this.chatInput, () => this.sendMessage(), true);

      this.chatInput?.addEventListener('input', (e) => {
        e.target.style.height = 'auto';
        e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
      });

      const closeSearchBox = () => {
        this.searchBox?.classList.add('hidden');
        this.searchToggleBtn?.classList.remove('active');
        if (this.searchQuery) {
          this.searchQuery = '';
          if (this.searchInput) this.searchInput.value = '';
          this.searchClearBtn?.classList.add('hidden');
          this.renderSidebar();
        }
      };

      this.searchToggleBtn?.addEventListener('click', () => {
        if (!this.searchBox) return;
        const willOpen = this.searchBox.classList.contains('hidden');
        if (willOpen) {
          this.searchBox.classList.remove('hidden');
          this.searchToggleBtn.classList.add('active');
          requestAnimationFrame(() => this.searchInput?.focus());
        } else {
          closeSearchBox();
        }
      });

      this.searchInput?.addEventListener('input', (e) => {
        this.searchQuery = e.target.value || '';
        this.searchClearBtn?.classList.toggle('hidden', !this.searchQuery.trim());
        this.renderSidebar();
      });

      this.searchInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          e.preventDefault();
          closeSearchBox();
        }
      });

      this.tempChatBtn?.addEventListener('click', () => {
        this.toggleTemporaryChat();
      });

      this.searchClearBtn?.addEventListener('click', () => {
        this.searchQuery = '';
        if (this.searchInput) {
          this.searchInput.value = '';
          this.searchInput.focus();
        }
        this.searchClearBtn?.classList.add('hidden');
        this.renderSidebar();
      });

      this._initSelectionQuote();
      this._initBackupControls();
      this._initScrollToBottomBtn();
    }

    _initBackupControls() {
      const exportMdBtn = document.getElementById('exportCurrentChatMdBtn');
      const exportJsonBtn = document.getElementById('exportAllBackupJsonBtn');
      const importJsonBtn = document.getElementById('importBackupJsonBtn');
      const importInput = document.getElementById('importBackupFileInput');

      exportMdBtn?.addEventListener('click', () => {
        if (this.isTemporaryChat) {
          this.exportRoomAsMarkdown('__temporary__');
        } else if (this.currentRoom && this.data[this.currentRoom]) {
          this.exportRoomAsMarkdown(this.currentRoom);
        } else {
          showToast('目前沒有可匯出的聊天室喔～', 'warning');
        }
      });

      exportJsonBtn?.addEventListener('click', () => this.exportAllBackupJson());

      importJsonBtn?.addEventListener('click', () => {
        if (AppState.isBusy()) {
          showToast(`${AppState.getBusyReason()}，請稍候再匯入備份喔～`, 'warning');
          return;
        }
        importInput?.click();
      });

      importInput?.addEventListener('change', async (e) => {
        const file = e.target.files?.[0];
        e.target.value = '';
        if (!file) return;
        await this.importBackupJsonFile(file);
      });

      document.getElementById('settingsBtn')?.addEventListener('click', () => {
        this.updateBackupStats();
      });
    }

    _sanitizeFilename(name, fallback = 'chat_export') {
      const cleaned = String(name || '')
        .replace(/[\\/:*?"<>|\r\n\t]+/g, '_')
        .replace(/\s+/g, ' ')
        .trim()
        .slice(0, 60);
      return cleaned || fallback;
    }

    _triggerFileDownload(filename, content, mimeType = 'text/plain;charset=utf-8') {
      const blob = new Blob([content], { type: mimeType });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    updateBackupStats() {
      const summaryEl = document.getElementById('backupStatsSummary');
      if (!summaryEl) return;
      const roomKeys = Object.keys(this.data || {});
      let msgCount = 0;
      roomKeys.forEach(k => {
        msgCount += Array.isArray(this.data[k]?.messages) ? this.data[k].messages.length : 0;
      });
      let artifactCount = 0;
      const artStore = window.app?.artifacts?.store;
      if (artStore && typeof artStore === 'object') {
        Object.values(artStore).forEach(list => {
          if (Array.isArray(list)) artifactCount += list.length;
        });
      }
      summaryEl.textContent = `本機已保存 ${roomKeys.length} 個聊天室・${msgCount} 則訊息・${artifactCount} 份工作區文件`;
    }

    exportRoomAsMarkdown(roomTitle) {
      const isTemp = roomTitle === '__temporary__';
      const roomObj = isTemp ? { messages: this.tempMessages } : this.data?.[roomTitle];
      const messages = Array.isArray(roomObj?.messages) ? roomObj.messages : [];
      if (messages.length === 0) {
        showToast('這個聊天室還沒有對話紀錄可以匯出喔～', 'warning');
        return;
      }

      const displayTitle = isTemp ? '暫時對話' : roomTitle;
      const now = new Date();
      const timestamp = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}`;
      const project = roomObj?.projectId ? window.app?.projects?.getProjectById?.(roomObj.projectId) : null;

      const lines = [
        `# ${displayTitle}`,
        '',
        `- 匯出時間：${timestamp}`,
        `- 訊息數：${messages.length} 則`
      ];
      if (project?.name) {
        lines.push(`- 所屬專案：${project.name}`);
      }
      lines.push('', '---', '');

      messages.forEach((msg) => {
        const isUser = msg.role === 'user';
        lines.push(isUser ? '## 👤 使用者' : '## 🌙 月讀醬');
        lines.push('');

        if (msg.quote) {
          const quoted = String(msg.quote)
            .split('\n')
            .map(l => `> ${l}`)
            .join('\n');
          lines.push(quoted, '');
        }

        if (Array.isArray(msg.images) && msg.images.length > 0) {
          lines.push(`*[附上 ${msg.images.length} 張圖片]*`, '');
        }

        const thinking = String(msg.thinking || '').trim();
        if (!isUser && thinking) {
          lines.push('<details>', '<summary>深度思考過程</summary>', '', thinking, '', '</details>', '');
        }

        const bodyText = String(msg.text || '').trim();
        if (bodyText) {
          lines.push(bodyText, '');
        }

        if (Array.isArray(msg.sources) && msg.sources.length > 0) {
          lines.push('**參考來源：**');
          msg.sources.forEach((src) => {
            const label = src?.title || src?.url || '來源';
            if (src?.url && /^https?:\/\//i.test(src.url)) {
              lines.push(`- [${label}](${src.url})`);
            } else {
              lines.push(`- ${label}`);
            }
          });
          lines.push('');
        }

        lines.push('---', '');
      });

      const filename = `${this._sanitizeFilename(displayTitle, 'tsukuyomi_chat')}.md`;
      this._triggerFileDownload(filename, lines.join('\n'), 'text/markdown;charset=utf-8');
      showToast(`已匯出「${displayTitle}」為 Markdown 檔案`, 'success');
    }

    async exportAllBackupJson() {
      let projectsSnapshot = [];
      try {
        const res = await fetch('/api/projects');
        if (res.ok) {
          const data = await res.json();
          if (Array.isArray(data.projects)) {
            projectsSnapshot = data.projects.map(p => ({
              id: p.id,
              name: p.name,
              instructions: p.instructions || '',
              memory_scope: p.memory_scope || 'project',
              override_persona: Boolean(p.override_persona)
            }));
          }
        }
      } catch {
        // 離線或 API 暫時不可用時仍照常備份本機對話與工作區
      }

      const artifactsSnapshot = window.app?.artifacts?.store || {};
      const now = new Date();
      const pad = (n) => String(n).padStart(2, '0');
      const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}_${pad(now.getHours())}${pad(now.getMinutes())}`;

      const payload = {
        schema: 'tsukuyomi-chat-backup',
        version: 1,
        exportedAt: now.toISOString(),
        chatData: this.data || {},
        artifacts: artifactsSnapshot,
        projects: projectsSnapshot
      };

      const filename = `tsukuyomi_backup_${stamp}.json`;
      this._triggerFileDownload(filename, JSON.stringify(payload, null, 2), 'application/json;charset=utf-8');

      const roomCount = Object.keys(payload.chatData).length;
      showToast(`已匯出完整備份（${roomCount} 個聊天室）`, 'success');
    }

    _uniqueImportRoomTitle(baseTitle) {
      if (!this.data[baseTitle]) return baseTitle;
      let candidate = `${baseTitle} (匯入)`;
      let idx = 2;
      while (this.data[candidate]) {
        candidate = `${baseTitle} (匯入 ${idx})`;
        idx++;
      }
      return candidate;
    }

    async importBackupJsonFile(file) {
      let parsed;
      try {
        const rawText = await file.text();
        parsed = JSON.parse(rawText);
      } catch {
        showToast('備份檔案格式無效，無法解析 JSON', 'error');
        return;
      }

      if (!parsed || typeof parsed !== 'object') {
        showToast('備份檔案內容格式不正確', 'error');
        return;
      }

      // 相容完整備份格式與舊版純 tsukuyomi_chat_data 物件
      let incomingChats = null;
      let incomingArtifacts = {};
      let incomingProjects = [];

      if (parsed.schema === 'tsukuyomi-chat-backup' && parsed.chatData && typeof parsed.chatData === 'object') {
        incomingChats = parsed.chatData;
        incomingArtifacts = parsed.artifacts && typeof parsed.artifacts === 'object' ? parsed.artifacts : {};
        incomingProjects = Array.isArray(parsed.projects) ? parsed.projects : [];
      } else {
        const validRoomEntries = Object.entries(parsed).filter(
          ([, v]) => v && typeof v === 'object' && Array.isArray(v.messages)
        );
        if (validRoomEntries.length > 0) {
          incomingChats = Object.fromEntries(validRoomEntries);
        }
      }

      if (!incomingChats || Object.keys(incomingChats).length === 0) {
        showToast('檔案中找不到可匯入的聊天室紀錄', 'warning');
        return;
      }

      const incomingRoomKeys = Object.keys(incomingChats);
      let incomingMsgCount = 0;
      incomingRoomKeys.forEach(k => {
        if (Array.isArray(incomingChats[k]?.messages)) {
          incomingMsgCount += incomingChats[k].messages.length;
        }
      });

      let incomingArtifactCount = 0;
      Object.values(incomingArtifacts).forEach(list => {
        if (Array.isArray(list)) incomingArtifactCount += list.length;
      });

      const ok = await showCustomConfirm({
        title: '確認匯入聊天紀錄備份',
        message: `此備份包含 ${incomingRoomKeys.length} 個聊天室（共 ${incomingMsgCount} 則訊息）與 ${incomingArtifactCount} 份工作區文件。\n匯入將安全合併至現有紀錄（同名聊天室會自動加上「匯入」標記，不會覆蓋既有對話），確定要繼續嗎？`,
        confirmText: '確認匯入',
        cancelText: '取消'
      });
      if (!ok) return;

      // 若備份內含專案設定且目前資料庫尚未存在對應 ID，自動重建專案並對應新 ID
      const projectIdRemap = {};
      const projMgr = window.app?.projects;
      if (incomingProjects.length > 0 && projMgr) {
        const existingIds = new Set((projMgr.projects || []).map(p => p.id));
        for (const p of incomingProjects) {
          if (!p?.id || existingIds.has(p.id)) {
            if (p?.id) projectIdRemap[p.id] = p.id;
            continue;
          }
          try {
            const res = await fetch('/api/projects', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                name: String(p.name || '匯入專案').slice(0, 80),
                instructions: String(p.instructions || ''),
                memory_scope: p.memory_scope === 'global' ? 'global' : 'project',
                override_persona: Boolean(p.override_persona)
              })
            });
            const data = await res.json();
            if (res.ok && data?.project?.id) {
              projectIdRemap[p.id] = data.project.id;
            }
          } catch {
            // 忽略單一專案重建失敗，對應聊天室將轉為一般聊天室
          }
        }
      }

      let importedRooms = 0;
      const roomTitleMap = {};

      incomingRoomKeys.forEach((origTitle) => {
        const rawRoom = incomingChats[origTitle];
        if (!rawRoom || typeof rawRoom !== 'object' || !Array.isArray(rawRoom.messages)) return;

        const targetTitle = this._uniqueImportRoomTitle(origTitle);
        const mappedProjectId = rawRoom.projectId ? (projectIdRemap[rawRoom.projectId] || undefined) : undefined;

        this.data[targetTitle] = {
          messages: JSON.parse(JSON.stringify(rawRoom.messages)),
          pinned: Boolean(rawRoom.pinned),
          needsHistorySync: true,
          ...(mappedProjectId ? { projectId: mappedProjectId } : {})
        };
        roomTitleMap[origTitle] = targetTitle;
        importedRooms++;
      });

      // 合併工作區 Artifacts
      let importedArtifacts = 0;
      const artMgr = window.app?.artifacts;
      if (artMgr && incomingArtifacts && typeof incomingArtifacts === 'object') {
        Object.entries(incomingArtifacts).forEach(([origRoomKey, list]) => {
          if (!Array.isArray(list) || list.length === 0) return;
          const mappedRoomKey = roomTitleMap[origRoomKey] || origRoomKey;
          if (!Array.isArray(artMgr.store[mappedRoomKey])) {
            artMgr.store[mappedRoomKey] = [];
          }
          const existingIds = new Set(artMgr.store[mappedRoomKey].map(a => a.id));
          list.forEach((art) => {
            if (!art || typeof art !== 'object' || !Array.isArray(art.versions)) return;
            const cloned = JSON.parse(JSON.stringify(art));
            if (!cloned.id || existingIds.has(cloned.id)) {
              cloned.id = `art_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
            }
            artMgr.store[mappedRoomKey].push(cloned);
            importedArtifacts++;
          });
        });
        artMgr._saveStore();
      }

      this.saveData();
      this.renderSidebar();
      await projMgr?.loadProjects?.();
      this.updateBackupStats();

      showToast(
        `備份匯入完成：新增 ${importedRooms} 個聊天室` +
          (importedArtifacts > 0 ? `與 ${importedArtifacts} 份工作區文件` : ''),
        'success',
        3200
      );
    }

    _initSelectionQuote() {
      this.quoteClearBtn?.addEventListener('click', () => this.clearPendingQuote());

      this.chatInput?.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && this.pendingQuote) {
          e.preventDefault();
          this.clearPendingQuote();
        }
      });

      // 防止點擊浮動「引用」按鈕時先清空選取範圍
      this.textQuoteActionBtn?.addEventListener('mousedown', (e) => {
        e.preventDefault();
        e.stopPropagation();
      });

      this.textQuoteActionBtn?.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        const quoted = this._activeSelectedText;
        if (!quoted) return;
        this.setPendingQuote(quoted);
        window.getSelection()?.removeAllRanges();
        this._hideSelectionQuotePopover();
        this.chatInput?.focus();
      });

      const scheduleRefresh = () => {
        if (this._quoteSelectionTimer) clearTimeout(this._quoteSelectionTimer);
        this._quoteSelectionTimer = setTimeout(() => {
          this._quoteSelectionTimer = null;
          this._refreshSelectionQuotePopover();
        }, 40);
      };

      document.addEventListener('mouseup', (e) => {
        if (e.target?.closest?.('#textQuotePopover')) return;
        scheduleRefresh();
      });

      document.addEventListener('keyup', (e) => {
        if (e.key === 'Escape') {
          this._hideSelectionQuotePopover();
          return;
        }
        if (e.shiftKey || e.key === 'a' || e.key === 'A') {
          scheduleRefresh();
        }
      });

      document.addEventListener('selectionchange', () => {
        const sel = window.getSelection();
        if (!sel || sel.isCollapsed || !sel.toString().trim()) {
          this._hideSelectionQuotePopover();
        }
      });

      document.addEventListener('mousedown', (e) => {
        if (!e.target?.closest?.('#textQuotePopover')) {
          this._hideSelectionQuotePopover();
        }
      });

      this.chatMessages?.addEventListener('scroll', () => this._hideSelectionQuotePopover(), { passive: true });
      window.addEventListener('resize', () => this._hideSelectionQuotePopover(), { passive: true });
    }

    _isQuotableNode(node) {
      if (!node) return false;
      const el = node.nodeType === 3 ? node.parentElement : node;
      if (!el || typeof el.closest !== 'function') return false;
      if (
        el.closest(
          '.chat-message-actions, .msg-edit-box, .msg-inline-editor, .code-block-header, #typing-indicator, #textQuotePopover, button, textarea, input'
        )
      ) {
        return false;
      }
      return Boolean(
        el.closest('#chat-messages .chat-message') ||
        el.closest('#artifactCodePreview') ||
        el.closest('#artifactMarkdownPreview')
      );
    }

    _hideSelectionQuotePopover() {
      this._activeSelectedText = '';
      this.textQuotePopover?.classList.add('hidden');
    }

    _refreshSelectionQuotePopover() {
      if (!this.textQuotePopover) return;
      const chatView = document.getElementById('chat-view');
      if (!chatView?.classList.contains('active') || window.app?.projects?.isOverviewOpen) {
        this._hideSelectionQuotePopover();
        return;
      }

      const sel = window.getSelection();
      if (!sel || sel.isCollapsed || sel.rangeCount === 0) {
        this._hideSelectionQuotePopover();
        return;
      }

      const text = sel.toString().trim();
      if (!text) {
        this._hideSelectionQuotePopover();
        return;
      }

      if (!this._isQuotableNode(sel.anchorNode) || !this._isQuotableNode(sel.focusNode)) {
        this._hideSelectionQuotePopover();
        return;
      }

      const range = sel.getRangeAt(0);
      const rect = range.getBoundingClientRect();
      if (!rect || (rect.width === 0 && rect.height === 0)) {
        this._hideSelectionQuotePopover();
        return;
      }

      this._activeSelectedText = text.slice(0, 1500);
      const centerX = Math.min(window.innerWidth - 64, Math.max(64, rect.left + rect.width / 2));
      const placeBelow = rect.top < 110;
      const posY = placeBelow ? rect.bottom + 10 : rect.top - 10;

      this.textQuotePopover.style.left = `${Math.round(centerX)}px`;
      this.textQuotePopover.style.top = `${Math.round(posY)}px`;
      this.textQuotePopover.classList.toggle('below', placeBelow);
      this.textQuotePopover.classList.remove('hidden');
    }

    setPendingQuote(text) {
      const clean = String(text || '').trim();
      this.pendingQuote = clean;
      if (this.quotePreviewText) {
        this.quotePreviewText.textContent = clean;
        this.quotePreviewText.title = clean;
      }
      this.quotePreviewBar?.classList.toggle('hidden', !clean);
      window.app?.contextInspector?.scheduleRefresh?.(200);
    }

    clearPendingQuote() {
      this.pendingQuote = '';
      if (this.quotePreviewText) {
        this.quotePreviewText.textContent = '';
        this.quotePreviewText.title = '';
      }
      this.quotePreviewBar?.classList.add('hidden');
      window.app?.contextInspector?.scheduleRefresh?.(200);
    }

    _composePromptWithQuote(text, quote) {
      const cleanText = String(text || '').trim();
      const cleanQuote = String(quote || '').trim();
      if (!cleanQuote) return cleanText;
      const quotedBlock = cleanQuote
        .split('\n')
        .map(line => `> ${line}`)
        .join('\n');
      return cleanText
        ? `${quotedBlock}\n\n${cleanText}`
        : `${quotedBlock}\n\n請針對這段引用內容進一步說明。`;
    }

    _buildSearchSnippetHtml(text, rawQuery) {
      const lowerText = text.toLowerCase();
      const lowerQ = rawQuery.toLowerCase();
      const idx = lowerText.indexOf(lowerQ);
      if (idx === -1) return escapeHtml(text.slice(0, 48));
      const start = Math.max(0, idx - 14);
      const end = Math.min(text.length, idx + rawQuery.length + 22);
      const prefix = start > 0 ? '…' : '';
      const suffix = end < text.length ? '…' : '';
      const before = escapeHtml(text.slice(start, idx));
      const hit = escapeHtml(text.slice(idx, idx + rawQuery.length));
      const after = escapeHtml(text.slice(idx + rawQuery.length, end));
      return `${prefix}${before}<mark>${hit}</mark>${after}${suffix}`;
    }

    renderSidebar() {
      if (!this.chatHistory) return;
      this.chatHistory.innerHTML = '';

      const rawQuery = this.searchQuery.trim();
      const lowerQuery = rawQuery.toLowerCase();

      const items = Object.keys(this.data).map(title => {
        const room = this.data[title] || {};
        if (!lowerQuery && room.projectId) {
          return { title, matched: false };
        }
        const messages = room.messages || [];
        let titleMatched = !lowerQuery || title.toLowerCase().includes(lowerQuery);
        let matchedMsgIndex = null;
        let matchedSnippet = '';
        let matchCount = 0;

        if (lowerQuery) {
          for (let i = messages.length - 1; i >= 0; i--) {
            const msgText = String(messages[i]?.text || '');
            if (msgText.toLowerCase().includes(lowerQuery)) {
              matchCount++;
              if (matchedMsgIndex === null) {
                matchedMsgIndex = i;
                matchedSnippet = this._buildSearchSnippetHtml(msgText, rawQuery);
              }
            }
          }
        }

        return {
          title,
          pinned: room.pinned || false,
          matched: !lowerQuery || titleMatched || matchCount > 0,
          matchedMsgIndex,
          matchedSnippet,
          matchCount
        };
      }).filter(item => item.matched);

      if (lowerQuery && items.length === 0) {
        const emptyLi = document.createElement('li');
        emptyLi.className = 'chat-search-empty';
        emptyLi.textContent = `找不到符合「${rawQuery}」的對話`;
        this.chatHistory.appendChild(emptyLi);
        return;
      }

      const pinned = items.filter(i => i.pinned);
      const unpinned = items.filter(i => !i.pinned);

      [...pinned, ...unpinned].forEach(item => {
        const isTitling = this.autoTitlingRooms.has(item.title);
        const isMenuOpen = this.activeMenuRoom === item.title;
        const li = document.createElement('li');
        li.className = 'chat-item'
          + (item.pinned ? ' pinned' : '')
          + (item.title === this.currentRoom ? ' active' : '')
          + (item.matchedSnippet ? ' has-snippet' : '')
          + (isTitling ? ' is-titling' : '')
          + (isMenuOpen ? ' menu-open' : '');

        if (isMenuOpen) {
          this.activeMenuRowEl = li;
        }

        const rowTop = document.createElement('div');
        rowTop.className = 'chat-item-row';

        const icon = document.createElement('i');
        icon.className = 'fa fa-message';

        const title = document.createElement('span');
        title.className = 'chat-title';
        title.textContent = isTitling ? `${item.title}（命名中…）` : item.title;
        title.title = item.title;

        const actionsWrap = document.createElement('div');
        actionsWrap.className = 'chat-item-actions';

        if (isTitling) {
          const spinner = document.createElement('i');
          spinner.className = 'fa-solid fa-spinner fa-spin chat-titling-spinner';
          spinner.title = 'AI 正在生成標題...';
          actionsWrap.appendChild(spinner);
        }

        if (item.pinned) {
          const pinIndicator = document.createElement('button');
          pinIndicator.type = 'button';
          pinIndicator.className = 'chat-pin-indicator';
          pinIndicator.title = '已釘選（點擊取消釘選）';
          pinIndicator.innerHTML = '<i class="fa-solid fa-thumbtack"></i>';
          pinIndicator.addEventListener('click', (e) => {
            e.stopPropagation();
            this.closeRoomActionMenu();
            this.togglePin(item.title);
          });
          actionsWrap.appendChild(pinIndicator);
        }

        const moreBtn = document.createElement('button');
        moreBtn.type = 'button';
        moreBtn.className = 'chat-more-btn';
        moreBtn.title = '更多操作';
        moreBtn.setAttribute('aria-haspopup', 'menu');
        moreBtn.setAttribute('aria-expanded', String(isMenuOpen));
        moreBtn.innerHTML = '<i class="fa-solid fa-ellipsis"></i>';
        moreBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          if (this.activeMenuRoom === item.title) {
            this.closeRoomActionMenu();
          } else {
            this.openRoomActionMenu(item.title, moreBtn, li);
          }
        });
        actionsWrap.appendChild(moreBtn);

        rowTop.append(icon, title);
        if (item.matchCount > 0) {
          const countBadge = document.createElement('span');
          countBadge.className = 'chat-search-count';
          countBadge.textContent = `${item.matchCount}`;
          countBadge.title = `此聊天室有 ${item.matchCount} 則相符訊息`;
          rowTop.appendChild(countBadge);
        }
        rowTop.appendChild(actionsWrap);
        li.appendChild(rowTop);

        if (item.matchedSnippet) {
          const snippet = document.createElement('div');
          snippet.className = 'chat-search-snippet';
          snippet.innerHTML = item.matchedSnippet;
          li.appendChild(snippet);
        }

        li.addEventListener('click', (e) => {
          if (e.target.closest('.chat-item-actions, .chat-pin-indicator, .chat-more-btn')) return;
          this.closeRoomActionMenu();
          this.selectRoom(item.title, item.matchedMsgIndex);
        });

        let longPressTimer;
        title.addEventListener('mousedown', () => {
          longPressTimer = setTimeout(() => this.renameRoom(item.title), 600);
        });
        title.addEventListener('mouseup', () => clearTimeout(longPressTimer));
        title.addEventListener('mouseleave', () => clearTimeout(longPressTimer));

        this.chatHistory.appendChild(li);
      });
    }

    _initRoomActionMenu() {
      const menu = this.roomActionMenu;
      if (!menu) return;

      menu.addEventListener('click', (e) => {
        const btn = e.target.closest('.chat-room-menu-item');
        if (!btn || btn.disabled) return;
        e.stopPropagation();
        const action = btn.dataset.action;
        const targetRoom = this.activeMenuRoom;
        this.closeRoomActionMenu();
        if (!targetRoom || !this.data[targetRoom]) return;

        if (action === 'pin') {
          this.togglePin(targetRoom);
        } else if (action === 'rename') {
          this.renameRoom(targetRoom);
        } else if (action === 'auto-title') {
          this.autoGenerateRoomTitle(targetRoom, { force: true });
        } else if (action === 'export') {
          this.exportRoomAsMarkdown(targetRoom);
        } else if (action === 'delete') {
          this.deleteRoom(targetRoom);
        }
      });

      document.addEventListener('click', (e) => {
        if (!this.activeMenuRoom) return;
        if (menu.contains(e.target) || e.target.closest('.chat-more-btn')) return;
        this.closeRoomActionMenu();
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && this.activeMenuRoom) {
          this.closeRoomActionMenu();
        }
      });

      this.chatHistory?.addEventListener('scroll', () => {
        if (this.activeMenuRoom) this.closeRoomActionMenu();
      }, { passive: true });

      window.addEventListener('resize', () => {
        if (this.activeMenuRoom) this.closeRoomActionMenu();
      });

      FloatingMenuManager.register('roomAction', () => {
        if (this.activeMenuRoom) this.closeRoomActionMenu();
      });
      FloatingMenuManager.register('textQuote', () => {
        this._hideSelectionQuotePopover?.();
      });
    }

    openRoomActionMenu(roomTitle, anchorBtn, rowEl) {
      const menu = this.roomActionMenu;
      if (!menu || !roomTitle || !this.data[roomTitle]) return;

      FloatingMenuManager.closeAll('roomAction');
      this.closeRoomActionMenu();
      this.activeMenuRoom = roomTitle;
      this.activeMenuRowEl = rowEl || null;
      this.activeMenuRowEl?.classList.add('menu-open');
      anchorBtn?.setAttribute('aria-expanded', 'true');

      const roomObj = this.data[roomTitle];
      const pinLabel = menu.querySelector('.chat-room-menu-pin-label');
      if (pinLabel) {
        pinLabel.textContent = roomObj.pinned ? '取消釘選' : '釘選對話';
      }

      const autoTitleItem = menu.querySelector('[data-action="auto-title"]');
      if (autoTitleItem) {
        const isTitling = this.autoTitlingRooms.has(roomTitle);
        autoTitleItem.disabled = isTitling;
        autoTitleItem.innerHTML = isTitling
          ? '<i class="fa-solid fa-spinner fa-spin"></i><span>AI 正在命名中…</span>'
          : '<i class="fa-solid fa-wand-magic-sparkles"></i><span>AI 自動生成標題</span>';
      }

      menu.classList.remove('hidden');

      const rect = anchorBtn.getBoundingClientRect();
      const menuW = menu.offsetWidth || 188;
      const menuH = menu.offsetHeight || 200;
      const margin = 10;

      let left = rect.right - menuW;
      if (left < margin) left = Math.min(rect.left, window.innerWidth - menuW - margin);
      if (left + menuW > window.innerWidth - margin) left = window.innerWidth - menuW - margin;

      let top = rect.bottom + 6;
      if (top + menuH > window.innerHeight - margin) {
        top = Math.max(margin, rect.top - menuH - 6);
      }

      menu.style.left = `${Math.round(left)}px`;
      menu.style.top = `${Math.round(top)}px`;
    }

    closeRoomActionMenu() {
      if (this.activeMenuRowEl) {
        this.activeMenuRowEl.classList.remove('menu-open');
        this.activeMenuRowEl.querySelector('.chat-more-btn')?.setAttribute('aria-expanded', 'false');
        this.activeMenuRowEl = null;
      }
      this.activeMenuRoom = null;
      this.roomActionMenu?.classList.add('hidden');
    }

    _syncTempChatUi() {
      const active = this.isTemporaryChat;
      if (this.tempChatBtn) {
        this.tempChatBtn.classList.toggle('active', active);
        this.tempChatBtn.setAttribute('aria-pressed', String(active));
        this.tempChatBtn.title = active
          ? '關閉暫時對話，返回一般聊天室'
          : '暫時對話（不記錄歷史與長期記憶）';
      }
      if (this.chatInput && !this.chatInput.disabled) {
        this.chatInput.placeholder = active
          ? '在暫時對話中聊聊小秘密...（不會留下紀錄）'
          : '想問什麼，或單純聊聊天都可以喔 (・ω・)/';
      }
    }

    async toggleTemporaryChat(forceState = null) {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再切換模式喔～`, 'warning');
        return;
      }
      const nextState = typeof forceState === 'boolean' ? forceState : !this.isTemporaryChat;
      if (nextState === this.isTemporaryChat) return;

      this.stopActiveTypeWriter();
      this._hideSelectionQuotePopover();
      this.isTemporaryChat = nextState;
      this.tempMessages = [];
      this._syncTempChatUi();

      if (nextState) {
        await window.switchMainView?.('chat');
        window.app?.projects?.closeOverview?.();
        window.app?.projects?.syncProjectBannerForRoom?.(null);
        document.querySelectorAll('.chat-item, .project-list-item').forEach(el => el.classList.remove('active'));
        this.renderMessages();
        this.chatInput?.focus();
      } else {
        document.querySelectorAll('.chat-item').forEach(el => {
          const titleEl = el.querySelector('.chat-title');
          el.classList.toggle('active', titleEl?.textContent === this.currentRoom);
        });
        window.app?.projects?.syncProjectBannerForRoom?.(this.data[this.currentRoom] || null);
        this.renderMessages();
      }
      window.app?.contextInspector?.scheduleRefresh?.(150);
    }

    getActiveMessages() {
      if (this.isTemporaryChat) return this.tempMessages;
      return this.data[this.currentRoom]?.messages || [];
    }

    selectRoom(roomTitle, highlightMsgIndex = null) {
      this.stopActiveTypeWriter();
      this._hideSelectionQuotePopover();
      if (this.isTemporaryChat) {
        this.isTemporaryChat = false;
        this.tempMessages = [];
        this._syncTempChatUi();
      }
      window.app?.projects?.closeOverview?.();
      this.currentRoom = roomTitle;
      this.pendingHighlightMsgIndex = typeof highlightMsgIndex === 'number' ? highlightMsgIndex : null;
      const roomObj = this.data[roomTitle] || null;
      document.querySelectorAll('.chat-item').forEach(el => {
        const titleEl = el.querySelector('.chat-title');
        el.classList.toggle('active', titleEl?.textContent === roomTitle);
      });
      window.app?.projects?.syncProjectBannerForRoom?.(roomObj);
      this.renderMessages();
      window.app?.contextInspector?.scheduleRefresh?.(150);
    }

    isNearBottom(threshold = 80) {
      if (!this.chatMessages) return true;
      const distance =
        this.chatMessages.scrollHeight -
        this.chatMessages.scrollTop -
        this.chatMessages.clientHeight;
      return distance <= threshold;
    }

    _initScrollToBottomBtn() {
      if (!this.chatMessages || !this.scrollToBottomBtn) return;

      this.scrollToBottomBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        this.chatMessages.scrollTo({
          top: this.chatMessages.scrollHeight,
          behavior: 'smooth'
        });
      });

      this.chatMessages.addEventListener('scroll', () => {
        this.updateScrollToBottomBtn();
      }, { passive: true });

      // 展開／收合深度思考區塊時同步更新捲動按鈕狀態
      this.chatMessages.addEventListener('toggle', () => {
        requestAnimationFrame(() => this.updateScrollToBottomBtn());
      }, true);

      window.addEventListener('resize', () => {
        this.updateScrollToBottomBtn();
      });

      this.updateScrollToBottomBtn();
    }

    updateScrollToBottomBtn(threshold = 120) {
      if (!this.chatMessages || !this.scrollToBottomBtn) return;
      const distance =
        this.chatMessages.scrollHeight -
        this.chatMessages.scrollTop -
        this.chatMessages.clientHeight;
      const shouldShow =
        !this.chatMessages.classList.contains('hidden') &&
        this.chatMessages.scrollHeight > this.chatMessages.clientHeight + threshold &&
        distance > threshold;

      this.scrollToBottomBtn.classList.toggle('visible', shouldShow);
      this.scrollToBottomBtn.tabIndex = shouldShow ? 0 : -1;
    }

    scrollToBottom(force = false) {
      if (!this.chatMessages) return;
      if (force || this.isNearBottom()) {
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
      }
      this.updateScrollToBottomBtn();
    }

    buildMessageActionsBar(msg, finalAnswer, isLastBotMsg, msgIndex = null, msgDiv = null) {
      const isUser = msg.role === 'user';
      const canEditUser = isUser && typeof msgIndex === 'number' && msgDiv !== null;
      const canBranch = typeof msgIndex === 'number' && !this.isTemporaryChat;
      const hasVersions =
        msg.role === 'bot' &&
        Array.isArray(msg.versions) &&
        msg.versions.length > 1 &&
        typeof msgIndex === 'number';
      const hasStats = msg.role === 'bot' && Boolean(msg.stats);
      if (!finalAnswer && !isLastBotMsg && !hasStats && !canEditUser && !canBranch && !hasVersions) return null;

      const actionsBar = document.createElement('div');
      actionsBar.className = 'chat-message-actions';

      if (hasVersions) {
        const totalVer = msg.versions.length;
        const activeIdx =
          typeof msg.activeVersionIndex === 'number'
            ? Math.min(totalVer - 1, Math.max(0, msg.activeVersionIndex))
            : totalVer - 1;

        const switcher = document.createElement('div');
        switcher.className = 'msg-version-switcher';

        const prevBtn = document.createElement('button');
        prevBtn.type = 'button';
        prevBtn.className = 'msg-version-btn';
        prevBtn.title = '上一個回覆版本';
        prevBtn.disabled = activeIdx <= 0;
        prevBtn.innerHTML = '<i class="fa-solid fa-chevron-left"></i>';
        prevBtn.addEventListener('click', () => this.switchBotVersion(msgIndex, -1));

        const label = document.createElement('span');
        label.className = 'msg-version-label';
        label.textContent = `${activeIdx + 1} / ${totalVer}`;

        const nextBtn = document.createElement('button');
        nextBtn.type = 'button';
        nextBtn.className = 'msg-version-btn';
        nextBtn.title = '下一個回覆版本';
        nextBtn.disabled = activeIdx >= totalVer - 1;
        nextBtn.innerHTML = '<i class="fa-solid fa-chevron-right"></i>';
        nextBtn.addEventListener('click', () => this.switchBotVersion(msgIndex, 1));

        switcher.append(prevBtn, label, nextBtn);
        actionsBar.appendChild(switcher);
      }

      if (canEditUser) {
        const editBtn = document.createElement('button');
        editBtn.type = 'button';
        editBtn.className = 'msg-action-btn msg-edit-trigger-btn';
        editBtn.title = '編輯並重新送出';
        editBtn.innerHTML = '<i class="fa-solid fa-pen"></i>';
        editBtn.addEventListener('click', () => this.startEditMessage(msgIndex, msgDiv));
        actionsBar.appendChild(editBtn);
      }

      if (finalAnswer) {
        const copyBtn = document.createElement('button');
        copyBtn.type = 'button';
        copyBtn.className = 'msg-action-btn';
        copyBtn.title = '複製訊息';
        copyBtn.innerHTML = '<i class="fa-regular fa-copy"></i>';
        copyBtn.addEventListener('click', async () => {
          try {
            await navigator.clipboard.writeText(finalAnswer);
            copyBtn.classList.add('copied');
            copyBtn.innerHTML = isUser
              ? '<i class="fa-solid fa-check"></i>'
              : '<i class="fa-solid fa-check"></i> <span>已複製</span>';
            setTimeout(() => {
              copyBtn.classList.remove('copied');
              copyBtn.innerHTML = '<i class="fa-regular fa-copy"></i>';
            }, 1600);
          } catch {
            showToast('複製失敗，請手動選取複製', 'warning');
          }
        });
        actionsBar.appendChild(copyBtn);
      }

      if (isLastBotMsg) {
        const regenBtn = document.createElement('button');
        regenBtn.type = 'button';
        regenBtn.className = 'msg-action-btn msg-regen-btn';
        regenBtn.title = '重新生成回覆';
        regenBtn.innerHTML = '<i class="fa-solid fa-rotate-right"></i>';
        regenBtn.addEventListener('click', () => this.regenerateLastResponse());
        actionsBar.appendChild(regenBtn);
      }

      if (canBranch) {
        const branchBtn = document.createElement('button');
        branchBtn.type = 'button';
        branchBtn.className = 'msg-action-btn msg-branch-btn';
        branchBtn.title = '從此處建立對話分支';
        branchBtn.innerHTML = '<i class="fa-solid fa-code-branch"></i>';
        branchBtn.addEventListener('click', () => this.branchFromMessage(msgIndex));
        actionsBar.appendChild(branchBtn);
      }

      if (hasStats) {
        const statsBtn = document.createElement('button');
        statsBtn.type = 'button';
        statsBtn.className = 'msg-action-btn msg-stats-btn';
        statsBtn.title = '查看 Request Inspector 與推論效能統計';
        statsBtn.innerHTML = `
          <svg class="stats-inline-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true">
            <rect x="2.2" y="2.2" width="15.6" height="15.6" rx="3.2" stroke="currentColor" stroke-width="1.6"/>
            <path d="M5.5 12.2L8.3 9.2L10.8 11.4L14.5 7.4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <span>Request Inspector</span>
        `;
        statsBtn.addEventListener('click', () => openInferenceStatsModal(msg.stats));
        actionsBar.appendChild(statsBtn);
      }

      return actionsBar;
    }

    switchBotVersion(msgIndex, delta) {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再切換版本喔～`, 'warning');
        return;
      }
      const messages = this.getActiveMessages();
      const msg = messages?.[msgIndex];
      if (!msg || msg.role !== 'bot' || !Array.isArray(msg.versions) || msg.versions.length <= 1) return;

      const curIdx =
        typeof msg.activeVersionIndex === 'number'
          ? msg.activeVersionIndex
          : msg.versions.length - 1;
      const nextIdx = Math.min(msg.versions.length - 1, Math.max(0, curIdx + delta));
      if (nextIdx === curIdx) return;

      const chosen = msg.versions[nextIdx];
      msg.activeVersionIndex = nextIdx;
      msg.text = chosen.text || '';
      msg.thinking = chosen.thinking || '';
      msg.sources = chosen.sources || [];
      msg.stats = chosen.stats || null;
      if (!this.isTemporaryChat && this.data[this.currentRoom]) {
        // 切換舊版本後標記需同步後端短期記憶，確保後續對話接續所選版本
        this.data[this.currentRoom].needsHistorySync = true;
        this.saveData();
      }

      const prevScrollTop = this.chatMessages ? this.chatMessages.scrollTop : 0;
      this.renderMessages();
      if (this.chatMessages) {
        this.chatMessages.scrollTop = prevScrollTop;
      }
    }

    _generateBranchRoomTitle(sourceTitle) {
      const base = String(sourceTitle || '聊天室').replace(/\s*\(分支(?:\s*\d+)?\)\s*$/, '').trim() || '聊天室';
      let candidate = `${base} (分支)`;
      let idx = 2;
      while (this.data[candidate]) {
        candidate = `${base} (分支 ${idx})`;
        idx++;
      }
      return candidate;
    }

    branchFromMessage(msgIndex) {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再建立分支喔～`, 'warning');
        return;
      }
      if (!this.currentRoom || !this.data[this.currentRoom]) return;
      const messages = this.data[this.currentRoom].messages;
      if (!Array.isArray(messages) || msgIndex < 0 || msgIndex >= messages.length) return;

      const sourceRoom = this.data[this.currentRoom];
      const branchedMessages = JSON.parse(JSON.stringify(messages.slice(0, msgIndex + 1)));
      const newRoomTitle = this._generateBranchRoomTitle(this.currentRoom);

      this.data[newRoomTitle] = {
        messages: branchedMessages,
        pinned: false,
        needsHistorySync: true,
        ...(sourceRoom?.projectId ? { projectId: sourceRoom.projectId } : {})
      };
      this.saveData();
      this.renderSidebar();
      window.app?.projects?.renderSidebarProjects?.();
      this.selectRoom(newRoomTitle);
      showToast(`已從第 ${msgIndex + 1} 則訊息建立分支「${newRoomTitle}」`, 'success', 2600);
    }

    _buildPriorHistoryPairs(messagesSlice) {
      const pairs = [];
      let pendingUser = null;
      for (const m of messagesSlice) {
        if (m.role === 'user') {
          const composed = this._composePromptWithQuote(m.text, m.quote);
          pendingUser = composed || (Array.isArray(m.images) && m.images.length > 0 ? '[圖片]' : '');
        } else if (m.role === 'bot' && pendingUser !== null) {
          pairs.push({ user: pendingUser, bot: m.text || '' });
          pendingUser = null;
        }
      }
      return pairs;
    }

    startEditMessage(msgIndex, msgDiv) {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候喔～`, 'warning');
        return;
      }
      const messages = this.getActiveMessages();
      if (!messages || !messages[msgIndex] || messages[msgIndex].role !== 'user') return;
      if (msgDiv.classList.contains('is-editing')) return;

      const origMsg = messages[msgIndex];
      msgDiv.classList.add('is-editing');

      const textNode = msgDiv.querySelector('.chat-answer-text');
      const actionsBar = msgDiv.querySelector('.chat-message-actions');
      if (textNode) textNode.style.display = 'none';
      if (actionsBar) actionsBar.style.display = 'none';

      const editBox = document.createElement('div');
      editBox.className = 'msg-edit-box';

      const textarea = document.createElement('textarea');
      textarea.className = 'msg-edit-textarea';
      textarea.value = origMsg.text || '';
      textarea.rows = Math.min(8, Math.max(2, (origMsg.text || '').split('\n').length));
      textarea.placeholder = '修改訊息內容...';

      const autoResize = () => {
        textarea.style.height = 'auto';
        textarea.style.height = `${Math.min(textarea.scrollHeight, 220)}px`;
      };
      textarea.addEventListener('input', autoResize);

      const btnRow = document.createElement('div');
      btnRow.className = 'msg-edit-actions';

      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'msg-edit-btn cancel';
      cancelBtn.textContent = '取消';
      cancelBtn.addEventListener('click', () => this.renderMessages());

      const saveBtn = document.createElement('button');
      saveBtn.type = 'button';
      saveBtn.className = 'msg-edit-btn save';
      saveBtn.innerHTML = '<i class="fa-solid fa-paper-plane"></i> 儲存並重送';
      saveBtn.addEventListener('click', () => this.submitEditedMessage(msgIndex, textarea.value));

      textarea.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          e.preventDefault();
          this.renderMessages();
        }
      });
      bindEnterWithIME(textarea, () => this.submitEditedMessage(msgIndex, textarea.value), true);

      btnRow.append(cancelBtn, saveBtn);
      editBox.append(textarea, btnRow);
      msgDiv.appendChild(editBox);

      requestAnimationFrame(() => {
        autoResize();
        textarea.focus();
        textarea.setSelectionRange(textarea.value.length, textarea.value.length);
      });
    }

    submitEditedMessage(msgIndex, rawNewText) {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候喔～`, 'warning');
        return;
      }
      const isTemp = this.isTemporaryChat;
      if (!isTemp && (!this.currentRoom || !this.data[this.currentRoom])) return;
      const messages = this.getActiveMessages();
      if (!messages || !messages[msgIndex] || messages[msgIndex].role !== 'user') return;

      const cleanText = (rawNewText || '').trim();
      const origMsg = messages[msgIndex];
      const attachedImages = Array.isArray(origMsg.images) ? [...origMsg.images] : [];
      const preservedQuote = origMsg.quote ? String(origMsg.quote).trim() : '';

      if (!cleanText && !preservedQuote && attachedImages.length === 0) {
        showToast('訊息內容不能為空喔～', 'warning');
        return;
      }
      if (attachedImages.length > 0 && !AppState.supportsVision) {
        showToast('目前模型不支援圖片辨識，無法重新送出附圖對話', 'warning', 3200);
        return;
      }

      const priorSlice = messages.slice(0, msgIndex);
      const priorHistory = this._buildPriorHistoryPairs(priorSlice);
      const nextMessages = [
        ...priorSlice,
        {
          role: 'user',
          text: cleanText,
          quote: preservedQuote || undefined,
          images: attachedImages.length > 0 ? attachedImages : undefined
        }
      ];

      if (isTemp) {
        this.tempMessages = nextMessages;
      } else {
        this.data[this.currentRoom].messages = nextMessages;
        this.saveData();
        this.renderSidebar();
      }
      this.renderMessages();

      AppState.isChatting = true;
      this.disableInput();
      const composedPrompt = this._composePromptWithQuote(cleanText, preservedQuote);
      this.fetchBotResponse(
        composedPrompt || '請幫我看看這張圖片的內容。',
        isTemp ? '__temporary_chat__' : this.currentRoom,
        attachedImages,
        false,
        priorHistory,
        null,
        isTemp
      );
    }

    renderMessages() {
      if (!this.chatMessages) return;
      if (!this.isTemporaryChat && !this.currentRoom) return;
      this.stopActiveTypeWriter();

      const typingIndicator = document.getElementById('typing-indicator');
      const isTyping = typingIndicator && !typingIndicator.classList.contains('hidden');

      Array.from(this.chatMessages.children).forEach(child => {
        if (child.id !== 'typing-indicator') child.remove();
      });

      const messages = this.getActiveMessages();

      if (this.isTemporaryChat && messages.length === 0) {
        const emptyEl = document.createElement('div');
        emptyEl.className = 'temp-chat-empty-state';
        emptyEl.innerHTML = `
          <svg class="temp-chat-empty-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 3.5a8.5 8.5 0 0 1 8.5 8.5" stroke-dasharray="3.6 3.2" />
            <path d="M20.5 12a8.5 8.5 0 0 1-8.5 8.5" stroke-dasharray="3.6 3.2" />
            <path d="M12 20.5c-1.4 0-2.75-.34-3.95-.95L4 20.5l.95-3.85A8.46 8.46 0 0 1 3.5 12" stroke-dasharray="3.6 3.2" />
            <path d="M3.5 12A8.5 8.5 0 0 1 12 3.5" stroke-dasharray="3.6 3.2" />
          </svg>
          <h3>今天的小秘密？</h3>
          <p>這次的聊天不會留下歷史紀錄，月讀醬也不會讀取或更新長期記憶喔～</p>
        `;
        this.chatMessages.appendChild(emptyEl);
      }
      messages.forEach((msg, idx) => {
        const div = document.createElement('div');
        div.className = `chat-message ${msg.role}`;
        div.dataset.msgIndex = String(idx);

        // 顯示使用者附圖縮圖
        if (Array.isArray(msg.images) && msg.images.length > 0) {
          const imgGrid = document.createElement('div');
          imgGrid.className = 'chat-message-images';
          msg.images.forEach((src, imgIdx) => {
            const img = document.createElement('img');
            img.src = src;
            img.alt = `附圖 ${imgIdx + 1}`;
            img.addEventListener('click', () => openImageLightbox(msg.images, imgIdx));
            imgGrid.appendChild(img);
          });
          div.appendChild(imgGrid);
        }

        const parsed = extractClientThinking(msg.text);
        const finalThinking = msg.thinking || parsed.thinking;
        const finalAnswer = parsed.cleanText || msg.text;

        if (finalThinking) {
          const detailsEl = document.createElement('details');
          detailsEl.className = 'chat-thinking-box';

          const summaryEl = document.createElement('summary');
          summaryEl.className = 'chat-thinking-summary';
          summaryEl.innerHTML = '<i class="fa-solid fa-circle-nodes"></i> <span>月讀醬的深度思考過程</span>';

          const contentEl = document.createElement('div');
          contentEl.className = 'chat-thinking-content';
          contentEl.textContent = finalThinking;

          detailsEl.append(summaryEl, contentEl);
          div.appendChild(detailsEl);
        }

        if (msg.quote) {
          const quoteBlock = document.createElement('div');
          quoteBlock.className = 'chat-msg-quote-block';
          const quoteIcon = document.createElement('i');
          quoteIcon.className = 'fa-solid fa-quote-left';
          const quoteText = document.createElement('div');
          quoteText.className = 'chat-msg-quote-text';
          quoteText.textContent = msg.quote;
          quoteBlock.append(quoteIcon, quoteText);
          div.appendChild(quoteBlock);
        }

        if (finalAnswer) {
          const textNode = document.createElement('div');
          textNode.className = 'chat-answer-text';
          if (msg.role === 'bot') {
            renderMarkdownToElement(textNode, finalAnswer);
          } else {
            textNode.textContent = finalAnswer;
          }
          div.appendChild(textNode);
        }

        const sourcesDiv = createSourcesElement(msg.sources);
        if (sourcesDiv) div.appendChild(sourcesDiv);

        // 訊息操作列：編輯（使用者）＋ 複製 ＋ 重新生成（最後一則 Bot）＋ Generation stats（有推理統計的 Bot）
        const isLastBotMsg =
          msg.role === 'bot' &&
          idx === messages.length - 1 &&
          idx > 0 &&
          messages[idx - 1]?.role === 'user';
        const actionsBar = this.buildMessageActionsBar(msg, finalAnswer, isLastBotMsg, idx, div);
        if (actionsBar) div.appendChild(actionsBar);

        this.chatMessages.appendChild(div);
      });

      if (!document.getElementById('typing-indicator')) {
        const indicator = document.createElement('div');
        indicator.id = 'typing-indicator';
        indicator.className = 'chat-message bot typing-indicator hidden';
        indicator.innerHTML =
          '<div class="wave-dots"><span></span><span></span><span></span></div>' +
          '<span class="typing-status-text">月讀醬正在思考中...</span>';
        this.chatMessages.appendChild(indicator);
        this.typingIndicator = indicator;
      } else {
        this.chatMessages.appendChild(typingIndicator);
      }

      if (isTyping) this.showTyping();

      if (typeof this.pendingHighlightMsgIndex === 'number') {
        const targetEl = this.chatMessages.querySelector(
          `.chat-message[data-msg-index="${this.pendingHighlightMsgIndex}"]`
        );
        this.pendingHighlightMsgIndex = null;
        if (targetEl) {
          targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
          targetEl.classList.add('chat-message-highlight');
          setTimeout(() => targetEl.classList.remove('chat-message-highlight'), 2200);
          requestAnimationFrame(() => this.updateScrollToBottomBtn());
          return;
        }
      }
      this.scrollToBottom(true);
    }

    sendMessage() {
      if (window.app?.projects?.isOverviewOpen) {
        return;
      }
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候喔～`, 'warning');
        return;
      }

      const isTemp = this.isTemporaryChat;
      const userMessage = this.chatInput?.value.trim() || '';
      const quotedText = (this.pendingQuote || '').trim();
      const attachedImages = [...this.pendingImages];
      if ((!isTemp && !this.currentRoom) || (!userMessage && !quotedText && attachedImages.length === 0)) return;

      if (attachedImages.length > 0 && !AppState.supportsVision) {
        showToast('目前模型不支援圖片辨識，請先移除圖片或切換至多模態模型', 'warning', 3200);
        return;
      }

      this._hideSelectionQuotePopover();

      let historyOverride = null;
      const userEntry = {
        role: 'user',
        text: userMessage,
        quote: quotedText || undefined,
        images: attachedImages.length > 0 ? attachedImages : undefined
      };

      if (isTemp) {
        historyOverride = this._buildPriorHistoryPairs(this.tempMessages);
        this.tempMessages.push(userEntry);
      } else {
        if (!this.data[this.currentRoom]) {
          this.data[this.currentRoom] = { messages: [], pinned: false };
        }
        const roomObj = this.data[this.currentRoom];
        if (roomObj.needsHistorySync) {
          historyOverride = this._buildPriorHistoryPairs(roomObj.messages || []);
          delete roomObj.needsHistorySync;
        }
        roomObj.messages.push(userEntry);
        this.saveData();
      }

      this.pendingImages = [];
      this.renderImagePreviews();
      this.clearPendingQuote();
      this.renderMessages();

      this.chatInput.value = '';
      this.chatInput.style.height = 'auto';

      AppState.isChatting = true;
      this.disableInput();
      const composedPrompt = this._composePromptWithQuote(userMessage, quotedText);
      this.fetchBotResponse(
        composedPrompt || '請幫我看看這張圖片的內容。',
        isTemp ? '__temporary_chat__' : this.currentRoom,
        attachedImages,
        false,
        historyOverride,
        null,
        isTemp
      );
    }

    regenerateLastResponse() {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候喔～`, 'warning');
        return;
      }
      const isTemp = this.isTemporaryChat;
      if (!isTemp && (!this.currentRoom || !this.data[this.currentRoom])) return;

      const messages = this.getActiveMessages();
      if (!messages || messages.length < 2) return;

      const lastMsg = messages[messages.length - 1];
      const prevUserMsg = messages[messages.length - 2];
      if (lastMsg.role !== 'bot' || prevUserMsg.role !== 'user') return;

      const attachedImages = Array.isArray(prevUserMsg.images) ? [...prevUserMsg.images] : [];
      if (attachedImages.length > 0 && !AppState.supportsVision) {
        showToast('目前模型不支援圖片辨識，無法重新生成附圖對話', 'warning', 3200);
        return;
      }

      // 保留舊回覆版本供重新生成後切換查看
      const prevVersions = Array.isArray(lastMsg.versions) && lastMsg.versions.length > 0
        ? lastMsg.versions.map(v => ({ ...v }))
        : [{
            text: lastMsg.text || '',
            thinking: lastMsg.thinking || '',
            sources: Array.isArray(lastMsg.sources) ? [...lastMsg.sources] : [],
            stats: lastMsg.stats || null
          }];

      // 確認可重送後再移除上一則 Bot 回覆並重新渲染
      messages.pop();
      let historyOverride = null;
      if (isTemp) {
        historyOverride = this._buildPriorHistoryPairs(messages.slice(0, -1));
      } else {
        const roomObj = this.data[this.currentRoom];
        if (roomObj.needsHistorySync) {
          historyOverride = this._buildPriorHistoryPairs(messages.slice(0, -1));
          delete roomObj.needsHistorySync;
        }
        this.saveData();
      }
      this.renderMessages();

      AppState.isChatting = true;
      this.disableInput();
      const composedPrompt = this._composePromptWithQuote(prevUserMsg.text, prevUserMsg.quote);
      this.fetchBotResponse(
        composedPrompt || '請幫我看看這張圖片的內容。',
        isTemp ? '__temporary_chat__' : this.currentRoom,
        attachedImages,
        true,
        historyOverride,
        prevVersions,
        isTemp
      );
    }

    showTyping() {
      if (this.typingIndicator) {
        const statusEl = this.typingIndicator.querySelector('.typing-status-text');
        if (statusEl) {
          statusEl.textContent = this.useWebSearch
            ? '月讀醬正在翻閱網路資料中...'
            : '月讀醬正在思考中...';
        }
        this.typingIndicator.classList.remove('hidden');
        this.chatMessages.appendChild(this.typingIndicator);
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
        this.typingIndicator.querySelectorAll('.wave-dots span').forEach(dot => {
          dot.style.animation = 'none';
          dot.offsetHeight;
          dot.style.animation = null;
        });
      }
    }

    hideTyping() {
      this.typingIndicator?.classList.add('hidden');
    }

    disableInput() {
      const inputArea = document.getElementById('chat-input-area');
      inputArea?.classList.add('is-loading');

      if (this.chatInput) {
        this.chatInput.disabled = true;
        this.chatInput.placeholder = this.useWebSearch
          ? '月讀醬正在翻閱網路資料中...'
          : '月讀醬正在思考中...';
      }
      if (this.sendBtn) {
        this.sendBtn.disabled = false;
        this.sendBtn.classList.remove('send-btn-loading');
        this.sendBtn.classList.add('send-btn-stop');
        this.sendBtn.title = '停止輸出';
        this.sendBtn.innerHTML = '<i class="fa-solid fa-stop"></i>';
      }
      document.querySelectorAll('.nav-center a').forEach(link => link.classList.add('nav-busy'));
    }

    enableInput() {
      const inputArea = document.getElementById('chat-input-area');
      inputArea?.classList.remove('is-loading');

      if (this.chatInput) {
        this.chatInput.disabled = false;
        this.chatInput.placeholder = this.isTemporaryChat
          ? '在暫時對話中聊聊小秘密...（不會留下紀錄）'
          : '想問什麼，或單純聊聊天都可以喔 (・ω・)/';
      }
      if (this.sendBtn) {
        this.sendBtn.disabled = false;
        this.sendBtn.classList.remove('send-btn-loading', 'send-btn-stop', 'generating');
        this.sendBtn.title = '送出';
        this.sendBtn.innerHTML = '<i class="fas fa-paper-plane"></i>';
      }
      document.querySelectorAll('.nav-center a').forEach(link => link.classList.remove('nav-busy'));
    }

    async fetchBotResponse(
      message,
      targetRoom,
      images = [],
      isRegenerate = false,
      historyOverride = null,
      existingVersions = null,
      isTemporary = false
    ) {
      this.showTyping();

      const isActiveView = () =>
        isTemporary ? this.isTemporaryChat : (!this.isTemporaryChat && this.currentRoom === targetRoom);

      const getTargetMessages = () => {
        if (isTemporary) return this.tempMessages;
        if (!this.data[targetRoom]) {
          this.data[targetRoom] = { messages: [], pinned: false };
        }
        return this.data[targetRoom].messages;
      };

      const buildVersionedBotMsg = (versionObj) => {
        const msg = {
          role: 'bot',
          text: versionObj.text,
          thinking: versionObj.thinking || '',
          sources: versionObj.sources || [],
          stats: versionObj.stats || null
        };
        if (Array.isArray(existingVersions) && existingVersions.length > 0) {
          msg.versions = [...existingVersions, { ...versionObj }];
          msg.activeVersionIndex = msg.versions.length - 1;
        }
        return msg;
      };

      const bubble = document.createElement('div');
      bubble.className = 'chat-message bot';
      bubble.style.display = 'none';

      const detailsEl = document.createElement('details');
      detailsEl.className = 'chat-thinking-box';
      detailsEl.style.display = 'none';
      detailsEl.open = true;

      const summaryEl = document.createElement('summary');
      summaryEl.className = 'chat-thinking-summary is-thinking';
      summaryEl.innerHTML = '<i class="fa-solid fa-circle-nodes"></i> <span>月讀醬正在深度思考中...</span>';

      const thinkingContentEl = document.createElement('div');
      thinkingContentEl.className = 'chat-thinking-content';
      detailsEl.append(summaryEl, thinkingContentEl);

      const answerNode = document.createElement('div');
      answerNode.className = 'chat-answer-text';

      bubble.append(detailsEl, answerNode);
      this.chatMessages.insertBefore(bubble, this.typingIndicator);

      let rawAccumulated = "";
      let lastMdRenderTime = 0;
      let finalSources = [];
      let sourcesEl = null;
      let thinkingFinished = false;

      const handleStreamLine = (line) => {
        if (!line.trim()) return;
        const event = JSON.parse(line);

        if (event.type === 'meta') {
          if (event.search_warning) {
            showToast(event.search_warning, 'warning', 4000);
          }
          if (event.context_usage) {
            window.app?.contextInspector?.applyUsage?.(event.context_usage, '本次對話實測');
          }
          finalSources = event.sources || [];
          const sourcesDiv = createSourcesElement(finalSources);
          if (sourcesDiv) {
            sourcesEl = sourcesDiv;
            bubble.appendChild(sourcesDiv);
          }
        } else if (event.type === 'token') {
          const shouldScroll = isActiveView() && this.isNearBottom();
          this.hideTyping();
          if (isActiveView()) {
            bubble.style.display = '';
          }

          rawAccumulated += event.text;
          const state = parseStreamingContent(rawAccumulated);

          if (state.thinking) {
            detailsEl.style.display = '';
            thinkingContentEl.textContent = state.thinking;
            thinkingContentEl.scrollTop = thinkingContentEl.scrollHeight;
          }

          if (!state.isThinking && state.thinking && !thinkingFinished) {
            thinkingFinished = true;
            detailsEl.open = false;
            summaryEl.classList.remove('is-thinking');
            summaryEl.innerHTML = '<i class="fa-solid fa-circle-nodes"></i> <span>月讀醬的深度思考過程</span>';
          }

          if (state.answer) {
            const now = performance.now();
            if (now - lastMdRenderTime > 60) {
              renderMarkdownToElement(answerNode, state.answer);
              lastMdRenderTime = now;
            }
          }

          if (shouldScroll) {
            this.scrollToBottom(true);
          } else {
            this.updateScrollToBottomBtn();
          }
        } else if (event.type === 'done') {
          const detectedEmotion = extractEmotionTag(event.reply || rawAccumulated);
          if (detectedEmotion) {
            window.app?.live2d?.playEmotion(detectedEmotion);
          }

          const cleanReply = removeEmotionTag(event.reply || '');
          const cleanThinking = event.thinking || '';
          const resolvedSources = event.sources || finalSources;

          const botMsg = buildVersionedBotMsg({
            text: cleanReply,
            thinking: cleanThinking,
            sources: resolvedSources,
            stats: event.stats || null
          });
          const msgs = getTargetMessages();
          msgs.push(botMsg);
          if (!isTemporary) {
            this.saveData();
          }

          if (isActiveView()) {
            // 增量完成現有氣泡，避免重建整個聊天室 DOM 與重跑全部 KaTeX/Highlight
            const shouldScroll = this.isNearBottom();
            this.hideTyping();
            bubble.style.display = '';

            if (cleanThinking) {
              detailsEl.style.display = '';
              detailsEl.open = false;
              summaryEl.classList.remove('is-thinking');
              summaryEl.innerHTML = '<i class="fa-solid fa-circle-nodes"></i> <span>月讀醬的深度思考過程</span>';
              thinkingContentEl.textContent = cleanThinking;
            } else {
              detailsEl.remove();
            }

            if (cleanReply) {
              renderMarkdownToElement(answerNode, cleanReply);
            } else {
              answerNode.remove();
            }

            if (Array.isArray(resolvedSources) && resolvedSources.length > 0 && !sourcesEl) {
              sourcesEl = createSourcesElement(resolvedSources);
              if (sourcesEl) bubble.appendChild(sourcesEl);
            }

            // 移除舊訊息上的「重新生成」按鈕，只保留在最新一則 Bot 回覆
            this.chatMessages?.querySelectorAll('.msg-regen-btn').forEach(btn => btn.remove());
            bubble.dataset.msgIndex = String(msgs.length - 1);
            const isLastBotMsg = msgs.length >= 2 && msgs[msgs.length - 2]?.role === 'user';
            const actionsBar = this.buildMessageActionsBar(botMsg, cleanReply, isLastBotMsg, msgs.length - 1, bubble);
            if (actionsBar) bubble.appendChild(actionsBar);

            if (shouldScroll) {
              this.scrollToBottom(true);
            } else {
              this.updateScrollToBottomBtn();
            }
          } else {
            bubble.remove();
          }

          if (!isTemporary && this.searchQuery.trim()) {
            this.renderSidebar();
          }

          if (!isTemporary) {
            this.maybeAutoGenerateRoomTitle(targetRoom);
          }

          if (event.audio_url) {
            lastAudioUrl = event.audio_url;
            safePlayAudio(lastAudioUrl);
          }
          if (!isTemporary && typeof event.intimacy === "number") {
            intimacyLevel = event.intimacy;
            updateIntimacyDisplay();
            localStorage.setItem("intimacyLevel", intimacyLevel);
          }
        } else if (event.type === 'audio') {
          if (event.audio_url) {
            lastAudioUrl = event.audio_url;
            safePlayAudio(lastAudioUrl);
          }
        } else if (event.type === 'error') {
          throw new Error(event.error);
        }
      };

      try {
        this.abortController = new AbortController();

        const fileMgr = window.app?.file;
        const activeFiles = fileMgr?.getActiveFiles
          ? fileMgr.getActiveFiles()
          : (fileMgr?.files?.map(f => f.name) || []);

        const roomProjectId = !isTemporary ? (this.data[targetRoom]?.projectId || null) : null;

        const requestBody = {
          message: message,
          images: images,
          room_id: isTemporary ? '__temporary__' : targetRoom,
          use_search: this.useWebSearch,
          use_local_rag: roomProjectId ? true : activeFiles.length > 0,
          active_files: activeFiles,
          regenerate: isRegenerate,
          thinking_level: this.thinkingLevel,
          temporary: isTemporary,
          project_id: roomProjectId
        };
        if (window.__tsukuyomiInferenceParams) {
          requestBody.temperature = window.__tsukuyomiInferenceParams.temperature;
          requestBody.top_p = window.__tsukuyomiInferenceParams.topP;
        }
        if (Array.isArray(historyOverride)) {
          requestBody.history_override = historyOverride;
        }

        const res = await fetch('/chat/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: this.abortController.signal,
          body: JSON.stringify(requestBody)
        });

        if (!res.ok || !res.body) {
          throw new Error(`HTTP ${res.status}`);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) {
            buffer += decoder.decode();
            if (buffer.trim()) handleStreamLine(buffer);
            break;
          }

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n');
          buffer = lines.pop();

          for (const line of lines) {
            handleStreamLine(line);
          }
        }
      } catch (err) {
        if (err.name === 'AbortError') {
          const state = parseStreamingContent(rawAccumulated);
          const partialAnswer = state.answer
            ? `${state.answer}\n\n(You have stopped the output.)`
            : '(You have stopped the output.)';

          getTargetMessages().push(
            buildVersionedBotMsg({
              text: partialAnswer,
              thinking: state.thinking || '',
              sources: finalSources,
              stats: null
            })
          );
          if (!isTemporary) this.saveData();

          if (isActiveView()) {
            this.renderMessages();
          } else {
            bubble.remove();
          }
          showToast('已停止月讀醬的輸出', 'info', 1800);
        } else {
          console.error("串流 API 發生錯誤：", err);
          bubble.remove();
          if (Array.isArray(existingVersions) && existingVersions.length > 0) {
            // 重新生成失敗時還原舊版本，避免遺失先前的回覆
            const lastVer = existingVersions[existingVersions.length - 1];
            const restoredMsg = {
              role: 'bot',
              text: lastVer.text || '',
              thinking: lastVer.thinking || '',
              sources: lastVer.sources || [],
              stats: lastVer.stats || null
            };
            if (existingVersions.length > 1) {
              restoredMsg.versions = existingVersions;
              restoredMsg.activeVersionIndex = existingVersions.length - 1;
            }
            getTargetMessages().push(restoredMsg);
            showToast(err.message || '重新生成失敗，已保留舊回覆', 'error', 3000);
          } else {
            getTargetMessages().push({
              role: 'bot',
              text: err.message || '出錯了喔！'
            });
          }
          if (!isTemporary) this.saveData();
          if (isActiveView()) {
            this.renderMessages();
          }
        }
      } finally {
        this.abortController = null;
        AppState.isChatting = false;
        this.enableInput();
        this.hideTyping();
      }
    }

    _isDefaultPlaceholderTitle(title) {
      const t = String(title || '').trim();
      return /^(新對話|新聊天室|未命名對話)(\s*\(\d+\))?$/.test(t);
    }

    _ensureUniqueRoomTitle(baseTitle, excludeTitle = null) {
      const cleanBase = String(baseTitle || '').replace(/\s+/g, ' ').trim() || '新對話';
      if (!this.data[cleanBase] || cleanBase === excludeTitle) {
        return cleanBase;
      }
      let idx = 2;
      let candidate = `${cleanBase} (${idx})`;
      while (this.data[candidate] && candidate !== excludeTitle) {
        idx += 1;
        candidate = `${cleanBase} (${idx})`;
      }
      return candidate;
    }

    _applyRoomRename(oldTitle, desiredNewTitle, options = {}) {
      if (!oldTitle || !this.data[oldTitle]) return null;
      const roomObj = this.data[oldTitle];
      const cleanTitle = this._ensureUniqueRoomTitle(desiredNewTitle, oldTitle);

      roomObj.autoTitlePending = false;
      if (options.autoTitled) {
        roomObj.autoTitled = true;
      }

      if (cleanTitle !== oldTitle) {
        // 保留既有聊天室在資料結構中的順序，避免更名時側邊欄位置跳動
        const nextData = {};
        Object.keys(this.data).forEach((k) => {
          if (k === oldTitle) {
            nextData[cleanTitle] = roomObj;
          } else {
            nextData[k] = this.data[k];
          }
        });
        this.data = nextData;

        if (this.currentRoom === oldTitle) {
          this.currentRoom = cleanTitle;
        }
        roomObj.needsHistorySync = true;

        // 同步遷移該聊天室的 Artifacts 工作區與後端短期對話歷史
        window.app?.artifacts?.renameRoomKey?.(oldTitle, cleanTitle);
        fetch('/api/chat/rename-room', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ old_room_id: oldTitle, new_room_id: cleanTitle })
        }).catch(() => {});
      }

      this.saveData();
      this.renderSidebar();
      if (roomObj.projectId) {
        window.app?.projects?.renderSidebarProjects?.();
        if (window.app?.projects?.isOverviewOpen && window.app?.projects?.activeProjectId === roomObj.projectId) {
          window.app.projects.renderProjectRooms(roomObj.projectId);
        }
      }
      return cleanTitle;
    }

    _isAutoTitleEnabled() {
      if (typeof window.__tsukuyomiAutoTitleEnabled === 'boolean') {
        return window.__tsukuyomiAutoTitleEnabled;
      }
      try {
        const saved = JSON.parse(localStorage.getItem('tsukuyomi_settings') || '{}');
        if (typeof saved.autoGenerateTitle === 'boolean') {
          return saved.autoGenerateTitle;
        }
      } catch {}
      return true;
    }

    maybeAutoGenerateRoomTitle(roomTitle) {
      if (!this._isAutoTitleEnabled()) return;
      if (!roomTitle || !this.data[roomTitle]) return;
      const roomObj = this.data[roomTitle];
      const msgs = Array.isArray(roomObj.messages) ? roomObj.messages : [];
      const userMsgCount = msgs.filter(m => m && m.role === 'user' && String(m.text || '').trim()).length;

      const shouldAutoTitle =
        userMsgCount === 1 &&
        (roomObj.autoTitlePending === true || this._isDefaultPlaceholderTitle(roomTitle));

      if (!shouldAutoTitle) return;
      this.autoGenerateRoomTitle(roomTitle, { force: false, silent: false });
    }

    async autoGenerateRoomTitle(roomTitle, { force = false, silent = false } = {}) {
      if (!roomTitle || !this.data[roomTitle]) return null;
      if (this.autoTitlingRooms.has(roomTitle)) return null;

      const roomObj = this.data[roomTitle];
      const rawMsgs = Array.isArray(roomObj.messages) ? roomObj.messages : [];
      const validMsgs = rawMsgs
        .filter(m => m && (m.role === 'user' || m.role === 'bot') && String(m.text || '').trim())
        .slice(0, 6)
        .map(m => ({ role: m.role, text: String(m.text || '').trim() }));

      if (!validMsgs.some(m => m.role === 'user')) {
        if (force && !silent) {
          showToast('這個聊天室還沒有對話內容可以生成標題喔', 'warning');
        }
        return null;
      }

      this.autoTitlingRooms.add(roomTitle);
      this.renderSidebar();
      if (roomObj.projectId && window.app?.projects?.isOverviewOpen && window.app?.projects?.activeProjectId === roomObj.projectId) {
        window.app.projects.renderProjectRooms(roomObj.projectId);
      }

      let renamedTitle = null;
      try {
        const res = await fetch('/api/chat/generate-title', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: validMsgs,
            current_title: roomTitle
          })
        });
        const data = await res.json();
        if (!res.ok || !data.success || !data.title) {
          throw new Error(data.detail || '無法生成標題');
        }

        // 若等待期間使用者已手動更名或刪除該聊天室，避免覆蓋
        const latestRoom = this.data[roomTitle];
        if (!latestRoom) return null;
        if (!force && latestRoom.autoTitlePending === false && !this._isDefaultPlaceholderTitle(roomTitle)) {
          return null;
        }

        renamedTitle = this._applyRoomRename(roomTitle, data.title, { autoTitled: true });
        if (renamedTitle && !silent) {
          showToast(`✨ 已自動命名為「${renamedTitle}」`, 'success', 2400);
        }
      } catch (err) {
        console.warn('[AutoTitle] 生成標題失敗:', err);
        if (force && !silent) {
          showToast(err.message || '自動生成標題失敗', 'error');
        }
      } finally {
        this.autoTitlingRooms.delete(roomTitle);
        this.renderSidebar();
        const activeObj = this.data[renamedTitle || roomTitle];
        if (activeObj?.projectId && window.app?.projects?.isOverviewOpen && window.app?.projects?.activeProjectId === activeObj.projectId) {
          window.app.projects.renderProjectRooms(activeObj.projectId);
        }
      }
      return renamedTitle;
    }

    async createNewRoom() {
      const autoEnabled = this._isAutoTitleEnabled();
      const title = await showCustomPrompt({
        title: '新增聊天室',
        message: autoEnabled
          ? '可輸入自訂名稱，或留空按「確定」讓 AI 依首輪對話自動命名'
          : '請幫聊天室取個名字（留空將以「新對話」建立）',
        defaultValue: '',
        placeholder: autoEnabled
          ? '留空將自動命名（例如：上課筆記、讀書計畫...）'
          : '例如：上課筆記、今晚讀書計畫...'
      });
      if (title === null) return;

      const trimmed = title.trim();
      const useAutoTitle = !trimmed || this._isDefaultPlaceholderTitle(trimmed);

      let cleanTitle = trimmed;
      if (useAutoTitle) {
        cleanTitle = this._ensureUniqueRoomTitle(trimmed || '新對話');
      } else if (this.data[cleanTitle]) {
        showToast('聊天室名稱已存在！', 'warning');
        return;
      }

      this.data[cleanTitle] = {
        messages: [],
        pinned: false,
        autoTitlePending: autoEnabled && useAutoTitle
      };
      this.saveData();
      this.renderSidebar();
      this.selectRoom(cleanTitle);
      this.chatInput?.focus();
    }

    async renameRoom(oldTitle) {
      const newTitle = await showCustomPrompt({
        title: '重新命名聊天室',
        message: `將「${oldTitle}」修改為：`,
        defaultValue: oldTitle,
        placeholder: '請輸入新的聊天室名稱...'
      });
      if (!newTitle || !newTitle.trim() || newTitle.trim() === oldTitle) return;

      const cleanTitle = newTitle.trim();
      if (this.data[cleanTitle]) {
        showToast('聊天室名稱已存在！', 'warning');
        return;
      }
      this._applyRoomRename(oldTitle, cleanTitle, { autoTitled: false });
      this.selectRoom(cleanTitle);
    }

    async deleteRoom(title) {
      const ok = await showCustomConfirm({
        title: '刪除聊天室',
        message: `確定要刪除聊天室「${title}」嗎？此操作無法復原。`,
        confirmText: '確定刪除',
        danger: true
      });
      if (!ok) return;

      delete this.data[title];
      this.saveData();
      this.renderSidebar();
      if (this.currentRoom === title) {
        this.selectFirstRoom();
      }
    }

    togglePin(title) {
      if (!this.data[title]) return;
      this.data[title].pinned = !this.data[title].pinned;
      this.saveData();
      this.renderSidebar();
      this.selectRoom(title);
    }

    selectFirstRoom() {
      const normalRooms = Object.keys(this.data).filter(title => !this.data[title]?.projectId);
      if (normalRooms.length > 0) {
        this.selectRoom(normalRooms[0]);
      } else {
        const defaultRoom = '日常閒聊';
        this.data[defaultRoom] = {
          pinned: false,
          messages: [
            {
              role: 'bot',
              text: '主人歡迎回來～今天想跟月讀聊聊天、查最新資料，還是要丟資料給我讓我幫你看看呢？(•ω•)/'
            }
          ]
        };
        this.saveData();
        this.renderSidebar();
        this.selectRoom(defaultRoom);
      }
    }

    async clearSession() {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再清除記憶喔～`, 'warning');
        return;
      }
      if (!this.currentRoom) return;

      const ok = await showCustomConfirm({
        title: '清除對話記憶',
        message: '確定要清除短期記憶嗎？這會讓月讀醬忘記剛剛聊的內容喔！',
        confirmText: '清除短期記憶',
        danger: true
      });
      if (!ok) return;

      this.stopActiveTypeWriter();
      this.data[this.currentRoom].messages = [
        {
          role: 'bot',
          text: '嗚...剛剛聊了什麼我好像有點忘記了呢，主人我們重新開始聊吧～'
        }
      ];
      this.saveData();
      this.renderMessages();
      fetch('/clear_session', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ room_id: this.currentRoom })
      }).catch(() => {});
    }

    async clearAllMemory() {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再清除記憶喔～`, 'warning');
        return;
      }

      const ok = await showCustomConfirm({
        title: '清除所有記憶',
        message: '確定要清除所有長期與短期記憶嗎？月讀醬會忘記所有過去的事情喔！',
        confirmText: '全部清除',
        danger: true
      });
      if (!ok) return;

      this.stopActiveTypeWriter();
      this.data = {};
      this.currentRoom = null;
      this.saveData();
      fetch('/clear_memory', { method: 'POST' }).catch(() => {});
      this.selectFirstRoom();
    }
  }

  // =================== Researcher 介面 ===================

  class SearchSuggestionManager {
    constructor() {
      this.input = document.getElementById('researchInput');
      this.suggestionsContainer = document.getElementById('searchSuggestions');
      this.suggestionHistory = this.loadHistory();
      this.popularTopics = [
        { text: '大型語言模型最新發展', icon: 'fa-brain' },
        { text: '台灣半導體產業趨勢', icon: 'fa-microchip' },
        { text: '永續能源技術創新', icon: 'fa-leaf' },
      ];
      this.init();
    }

    init() {
      if (!this.input || !this.suggestionsContainer) return;

      this.input.addEventListener('input', (e) => this.handleInput(e));
      this.input.addEventListener('focus', () => {
        const currentValue = this.input.value.trim();
        if (currentValue.length === 0) {
          this.showDefaultSuggestions();
        } else {
          this.updateSuggestions(currentValue);
        }
      });

      document.addEventListener('click', (e) => {
        if (!e.target.closest('.search-box-wrapper')) {
          this.hideSuggestions();
        }
      });
    }

    handleInput(e) {
      const query = e.target.value.trim();
      if (query.length > 0) {
        this.updateSuggestions(query);
      } else {
        this.showDefaultSuggestions();
      }
    }

    updateSuggestions(query) {
      const lowerQuery = query.toLowerCase();
      const filtered = this.popularTopics.filter(topic =>
        topic.text.toLowerCase().includes(lowerQuery)
      );
      const historyMatches = this.suggestionHistory
        .filter(item => item.toLowerCase().includes(lowerQuery))
        .slice(0, 3);

      this.renderSuggestions([...historyMatches, ...filtered]);
    }

    showDefaultSuggestions() {
      this.renderSuggestions(this.popularTopics);
    }

    renderSuggestions(items) {
      if (!this.suggestionsContainer) return;
      this.suggestionsContainer.innerHTML = '';

      items.forEach(item => {
        const li = document.createElement('li');
        li.className = 'search-suggestion-item';

        const text = typeof item === 'string' ? item : item.text;
        const icon = typeof item === 'string' ? 'fa-history' : item.icon;

        li.innerHTML = `
          <i class="fas ${icon}"></i>
          <span class="suggestion-text">${escapeHtml(text)}</span>
        `;

        li.addEventListener('click', () => {
          this.input.value = text;
          this.hideSuggestions();
          this.saveToHistory(text);
          document.getElementById('startResearchBtn')?.click();
        });

        this.suggestionsContainer.appendChild(li);
      });

      this.showSuggestions();
    }

    showSuggestions() {
      this.suggestionsContainer?.classList.remove('hidden');
    }

    hideSuggestions() {
      this.suggestionsContainer?.classList.add('hidden');
    }

    saveToHistory(query) {
      if (!this.suggestionHistory.includes(query)) {
        this.suggestionHistory.unshift(query);
        this.suggestionHistory = this.suggestionHistory.slice(0, 10);
        localStorage.setItem('search_history', JSON.stringify(this.suggestionHistory));
      }
    }

    loadHistory() {
      try {
        return JSON.parse(localStorage.getItem('search_history') || '[]');
      } catch {
        return [];
      }
    }
  }

  class AccordionManager {
    constructor() {
      this.toggle = document.getElementById('advancedOptionsToggle');
      this.content = document.getElementById('advancedOptionsContent');
      this.init();
    }

    init() {
      if (!this.toggle || !this.content) return;
      this.toggle.addEventListener('click', () => {
        const isExpanded = this.content.classList.contains('expanded');
        this.content.classList.toggle('expanded', !isExpanded);
        this.content.classList.toggle('collapsed', isExpanded);
        this.toggle.classList.toggle('active', !isExpanded);
      });
    }
  }

  class ProgressManager {
    constructor() {
      this.indicator = document.getElementById('progressIndicator');
      this.bar = document.getElementById('progressBar');
      this.text = document.getElementById('progressText');
      this.details = document.getElementById('progressDetails');
    }

    start() {
      if (!this.indicator) return;
      this.indicator.classList.remove('hidden');
      this.updateProgress(0, '準備中...', '正在初始化研究流程...');
    }

    updateProgress(percent, phase, message) {
      if (this.bar) {
        this.bar.style.width = `${Math.min(100, Math.max(0, percent))}%`;
      }
      if (this.text) {
        this.text.textContent = phase || '研究進行中...';
      }
      if (this.details) {
        this.details.textContent = message || '';
      }
    }

    complete() {
      this.updateProgress(100, '完成', '研究報告已生成');
      setTimeout(() => {
        this.indicator?.classList.add('hidden');
        this.reset();
      }, 1500);
    }

    stop() {
      this.indicator?.classList.add('hidden');
      this.reset();
    }

    reset() {
      if (this.bar) this.bar.style.width = '0%';
    }
  }

  class ViewManager {
    constructor() {
      this.viewButtons = document.querySelectorAll('.view-btn');
      this.resultsContainer = document.getElementById('resultsContainer');
      this.currentView = 'detailed';
      this.init();
    }

    init() {
      this.viewButtons.forEach(btn => {
        btn.addEventListener('click', (e) => {
          this.switchView(e.currentTarget.dataset.view);
        });
      });
    }

    switchView(view) {
      this.viewButtons.forEach(btn => {
        btn.classList.toggle('active', btn.dataset.view === view);
      });
      if (this.resultsContainer) {
        this.resultsContainer.className = `results-container view-${view}`;
      }
      this.currentView = view;
    }
  }

  class ResearchHistoryManager {
    constructor() {
      this.storageKey = 'research_history';
      this.historyList = document.getElementById('researchHistoryList');
      this.clearBtn = document.getElementById('clearHistoryBtn');
      this.history = this.loadHistory();
      this.init();
    }

    init() {
      this.renderHistory();
      this.clearBtn?.addEventListener('click', () => this.clearAll());
    }

    loadHistory() {
      try {
        return JSON.parse(localStorage.getItem(this.storageKey) || '[]');
      } catch {
        return [];
      }
    }

    saveHistory() {
      localStorage.setItem(this.storageKey, JSON.stringify(this.history));
    }

    addItem(query, result, markdown = '') {
      const item = {
        id: Date.now(),
        query: query,
        timestamp: new Date().toISOString(),
        summary: result.substring(0, 100) + '...',
        fullResult: result,
        markdown: markdown || ''
      };

      this.history.unshift(item);
      this.history = this.history.slice(0, 50);
      this.saveHistory();
      this.renderHistory();
    }

    renderHistory() {
      if (!this.historyList) return;
      this.historyList.innerHTML = '';

      if (this.history.length === 0) {
        this.historyList.innerHTML = `
          <div class="empty-state" style="padding: 20px;">
            <p style="font-size: 0.9rem; color: var(--text-secondary);">尚無研究紀錄</p>
          </div>
        `;
        return;
      }

      this.history.forEach(item => {
        const li = document.createElement('li');
        li.className = 'history-item';

        const timeStr = this.formatTimeAgo(new Date(item.timestamp));

        li.innerHTML = `
          <div class="history-title">
            <i class="fas fa-file-alt"></i>
            <span>${escapeHtml(item.query)}</span>
          </div>
          <div class="history-meta">
            <span>${timeStr}</span>
            <div class="history-actions">
              <button class="history-action-btn" data-action="reload" title="重新執行">
                <i class="fas fa-redo"></i>
              </button>
              <button class="history-action-btn" data-action="delete" title="刪除">
                <i class="fas fa-trash"></i>
              </button>
            </div>
          </div>
        `;

        li.querySelector('[data-action="reload"]').addEventListener('click', (e) => {
          e.stopPropagation();
          const input = document.getElementById('researchInput');
          if (input) {
            input.value = item.query;
            window.switchMainView?.('research');
            document.getElementById('startResearchBtn')?.click();
          }
        });

        li.querySelector('[data-action="delete"]').addEventListener('click', (e) => {
          e.stopPropagation();
          this.deleteItem(item.id);
        });

        li.addEventListener('click', () => {
          window.switchMainView?.('research');
          this.loadResult(item);
        });

        this.historyList.appendChild(li);
      });
    }

    formatTimeAgo(date) {
      const diffMs = Date.now() - date;
      const diffMins = Math.floor(diffMs / 60000);
      const diffHours = Math.floor(diffMs / 3600000);
      const diffDays = Math.floor(diffMs / 86400000);

      if (diffMins < 1) return '剛才';
      if (diffMins < 60) return `${diffMins} 分鐘前`;
      if (diffHours < 24) return `${diffHours} 小時前`;
      if (diffDays < 7) return `${diffDays} 天前`;
      return date.toLocaleDateString('zh-TW');
    }

    deleteItem(id) {
      this.history = this.history.filter(item => item.id !== id);
      this.saveHistory();
      this.renderHistory();
    }

    async clearAll() {
      const ok = await showCustomConfirm({
        title: '清除研究紀錄',
        message: '確定要清除所有研究紀錄嗎？此操作無法復原。',
        confirmText: '確定清除',
        danger: true
      });
      if (ok) {
        this.history = [];
        this.saveHistory();
        this.renderHistory();
      }
    }

    loadResult(item) {
      const resultsContainer = document.getElementById('resultsContainer');
      const emptyState = document.getElementById('emptyState');
      if (resultsContainer) {
        resultsContainer.dataset.topic = item.query || '未命名研究';
        resultsContainer.dataset.markdown = item.markdown || '';
        resultsContainer.innerHTML = sanitizeHtml(item.fullResult || '');
        resultsContainer.scrollTop = 0;
      }
      emptyState?.classList.add('hidden');
    }
  }

  class ExportManager {
    constructor() {
      this.exportBtn = document.getElementById('exportResultsBtn');
      this.init();
    }

    init() {
      this.exportBtn?.addEventListener('click', () => this.showExportMenu());
    }

    showExportMenu() {
      const menu = document.createElement('div');
      menu.className = 'export-menu';
      menu.innerHTML = `
        <div class="export-menu-content">
          <h4>選擇匯出格式</h4>
          <button class="export-option" data-format="pdf">
            <i class="fas fa-file-pdf"></i> PDF 格式
          </button>
          <button class="export-option" data-format="markdown">
            <i class="fas fa-file-code"></i> Markdown
          </button>
          <button class="export-option" data-format="json">
            <i class="fas fa-file-code"></i> JSON 資料
          </button>
          <button class="export-option" data-format="txt">
            <i class="fas fa-file-alt"></i> 純文字
          </button>
        </div>
      `;

      document.body.appendChild(menu);

      menu.addEventListener('click', (e) => {
        if (e.target === menu) menu.remove();
      });

      menu.querySelectorAll('.export-option').forEach(btn => {
        btn.addEventListener('click', () => {
          this.exportData(btn.dataset.format);
          menu.remove();
        });
      });
    }

    exportData(format) {
      const resultsContainer = document.getElementById('resultsContainer');
      const hasInvalidState =
        !resultsContainer ||
        resultsContainer.querySelector('.loading-state, .error-state') ||
        !resultsContainer.innerText.trim();

      if (hasInvalidState) {
        showToast('目前沒有可匯出的研究報告內容喔～', 'warning');
        return;
      }

      const input = document.getElementById('researchInput');
      const query =
        resultsContainer.dataset.topic ||
        input?.value.trim() ||
        '未命名研究';

      // 複製節點並移除上方統計列與空狀態，只保留乾淨報告本體
      const cloned = resultsContainer.cloneNode(true);
      cloned.querySelectorAll('.research-stats, .empty-state').forEach(el => el.remove());

      if (format === 'pdf') {
        exportResearchToPDF(query, cloned.innerHTML.trim());
        return;
      }

      const content = cloned.innerText.trim();
      const rawMarkdown = (resultsContainer.dataset.markdown || '').trim();
      const timestamp = new Date().toISOString().split('T')[0];

      let data, filename, mimeType;

      switch (format) {
        case 'markdown':
          data = `# ${query}\n\n**生成時間:** ${new Date().toLocaleString('zh-TW')}\n\n---\n\n${rawMarkdown || content}\n`;
          filename = `research_${timestamp}.md`;
          mimeType = 'text/markdown';
          break;
        case 'json':
          data = JSON.stringify({ query, timestamp: new Date().toISOString(), results: content }, null, 2);
          filename = `research_${timestamp}.json`;
          mimeType = 'application/json';
          break;
        case 'txt':
          data = `研究主題: ${query}\n\n生成時間: ${new Date().toLocaleString('zh-TW')}\n\n${content}`;
          filename = `research_${timestamp}.txt`;
          mimeType = 'text/plain';
          break;
        default:
          return;
      }

      this.downloadFile(data, filename, mimeType);
    }

    downloadFile(data, filename, mimeType) {
      const blob = new Blob([data], { type: mimeType });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }
  }

  function initExampleQueries() {
    document.querySelectorAll('.example-query-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const query = btn.dataset.query;
        const input = document.getElementById('researchInput');
        if (input) input.value = query;
        document.getElementById('startResearchBtn')?.click();
      });
    });
  }

  // ========== 研究模式管理器（連接後端 API） ==========
  class ResearchManager {
    constructor() {
      this.input = document.getElementById('researchInput');
      this.btn = document.getElementById('startResearchBtn');
      this.resultsContainer = document.getElementById('resultsContainer');
      this.emptyState = document.getElementById('emptyState');

      this.initResearchEvents();
    }

    initResearchEvents() {
      this.btn?.addEventListener('click', () => this.performResearch());
      bindEnterWithIME(this.input, () => this.performResearch(), false);
    }

    async performResearch() {
      const query = this.input?.value.trim();
      if (!query) {
        showToast('請先輸入研究主題喔 (´;ω;`)', 'warning');
        return;
      }

      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍等一下喔 (´;ω;\`)`, 'warning');
        return;
      }

      AppState.isResearching = true;
      this.emptyState?.classList.add('hidden');
      this.disableControls();

      const progressMgr = window.researcherManagers?.progressManager;
      progressMgr?.start();
      this.showLoading(query);

      try {
        const depth = document.getElementById('searchDepth')?.value || 'standard';
        const maxResults = depth === 'deep' ? 25 : 15;
        const activeFiles = window.app?.file?.getActiveFiles?.() || [];

        const startResp = await fetch('/research/start', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            topic: query,
            max_results: maxResults,
            active_files: activeFiles
          })
        });

        if (!startResp.ok) {
          throw new Error(`HTTP ${startResp.status}:${startResp.statusText}`);
        }

        const startData = await startResp.json();
        if (startData.success === false) {
          throw new Error(startData.error || '無法啟動任務');
        }
        if (!startData.job_id) {
          throw new Error('無法啟動研究任務：未返回 job_id');
        }

        await this.pollProgress(startData.job_id, query, progressMgr);

      } catch (error) {
        console.error('[Research] 錯誤:', error);
        this.showError(error.message || '網路連接失敗，請檢查網路狀態 (´;ω;`)');
        AppState.isResearching = false;
        this.enableControls();
        progressMgr?.stop();
      }
    }

    async pollProgress(jobId, query, progressMgr) {
      const maxPolls = 1200; // 20 分鐘
      const delay = (ms) => new Promise((r) => setTimeout(r, ms));

      for (let pollCount = 1; pollCount <= maxPolls; pollCount++) {
        await delay(1000);
        try {
          const resp = await fetch(`/research/progress/${jobId}`);
          if (!resp.ok) continue;

          const progress = await resp.json();
          if (progress.status === 'not_found') {
            throw new Error('查無此研究任務');
          }

          const total = progress.total || 1;
          const current = progress.current || 0;
          const percent = Math.round((current / total) * 100);

          progressMgr?.updateProgress(
            percent,
            progress.phase || '研究中',
            progress.message || `正在處理 ${current}/${total} 個項目...`
          );

          if (progress.status === "completed") {
            const stats = progress.stats || {
              successRate: percent,
              successItems: current,
              totalItems: total,
              wordCount: progress.result_html ? progress.result_html.length : 0
            };

            const hasContent = progress.result_html && progress.result_html.trim().length > 0;
            const resultMarkdown = progress.result_markdown || '';
            if (hasContent) {
              this.showResults({
                success: true,
                html: progress.result_html,
                markdown: resultMarkdown,
                stats: stats,
                topic: query
              });

              window.researcherManagers?.historyManager?.addItem(
                query,
                progress.result_html,
                resultMarkdown
              );
              window.researcherManagers?.searchSuggestion?.saveToHistory(query);
              showToast("研究完成！✨", "success");
            } else {
              this.showError("後端回傳的研究報告內容為空");
            }

            progressMgr?.complete();
            AppState.isResearching = false;
            this.enableControls();
            return;
          } else if (progress.status === 'failed') {
            const errorMsg = progress.error || '研究過程發生未知錯誤';
            this.showError(errorMsg);
            progressMgr?.stop();
            AppState.isResearching = false;
            this.enableControls();
            throw new Error(errorMsg);
          }
        } catch (err) {
          if (err?.message === '查無此研究任務' || !AppState.isResearching) {
            throw err;
          }
          console.error('[Progress] 查詢進度失敗:', err);
        }
      }

      throw new Error('研究任務超時（超過 20 分鐘）');
    }

    showLoading(query) {
      if (!this.resultsContainer) return;
      this.resultsContainer.innerHTML = `
        <div class="loading-state">
          <div class="loading-animation">
            <div class="loading-spinner"></div>
            <div class="loading-text">
              <h3>月讀醬正在努力研究中～</h3>
              <p>主題：${escapeHtml(query)}</p>
              <p class="loading-hint">這可能需要一些時間，請耐心等待喔 ✨</p>
            </div>
          </div>
        </div>
      `;
    }

    showResults(data) {
      if (!this.resultsContainer) return;
      if (data.topic) this.resultsContainer.dataset.topic = data.topic;
      this.resultsContainer.dataset.markdown = data.markdown || '';

      const stats = data.stats || {};
      const successRate = typeof stats.successRate === 'number'
        ? `${stats.successRate.toFixed(1)}%`
        : escapeHtml(stats.successRate || "0.0%");
      const wordCount = Number(stats.wordCount) || 0;
      const successItems = Number(stats.successItems) || 0;
      const totalItems = Number(stats.totalItems) || 0;

      const statsHtml = `
        <div class="research-stats">
          <div class="stat-item">
            <i class="fas fa-check-circle"></i>
            <span>${successRate}</span>
          </div>
          <div class="stat-item">
            <i class="fas fa-file-alt"></i>
            <span>${wordCount} 字</span>
          </div>
          <div class="stat-item">
            <i class="fas fa-list"></i>
            <span>${successItems}/${totalItems}</span>
          </div>
        </div>
      `;

      this.resultsContainer.innerHTML = statsHtml + sanitizeHtml(data.html || "");
      this.resultsContainer.scrollTop = 0;
    }

    showError(message) {
      if (!this.resultsContainer) return;
      this.resultsContainer.innerHTML = `
        <div class="error-state">
          <div class="error-icon">
            <i class="fas fa-exclamation-triangle"></i>
          </div>
          <h3>哎呀～看起來出了點問題 ∑(￣□￣;)</h3>
          <p>${escapeHtml(message)}</p>
          <button class="retry-btn" onclick="window.app.research.performResearch()">
            <i class="fas fa-redo"></i> 重試一次
          </button>
        </div>
      `;
    }

    disableControls() {
      if (this.btn) {
        this.btn.disabled = true;
        this.btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> 研究中...';
      }
      if (this.input) this.input.disabled = true;
      document.querySelectorAll('.nav-center a').forEach(link => link.classList.add('nav-busy'));
    }

    enableControls() {
      if (this.btn) {
        this.btn.disabled = false;
        this.btn.innerHTML = '<i class="fas fa-search"></i> 開始研究';
      }
      if (this.input) this.input.disabled = false;
      document.querySelectorAll('.nav-center a').forEach(link => link.classList.remove('nav-busy'));
    }
  }

  // ========== 端側混合檢索檔案管理 (Hybrid Local RAG) ==========
  class FileManager {
    constructor() {
      this.files = [];
      this.selectedFiles = new Set(JSON.parse(localStorage.getItem('rag_selected_files') || '[]'));
      this.hasInitializedSelection = localStorage.getItem('rag_selected_files') !== null;
      this.filePanel = document.getElementById('filePanel');
      this.toggleBtn = document.getElementById('toggleFilePanel');
      this.researchToggleBtn = document.getElementById('researchFilePanelBtn');
      this.researchBadge = document.getElementById('researchRagCountBadge');
      this.quickMenu = document.getElementById('attachQuickMenu');
      this.quickUploadFileBtn = document.getElementById('quickUploadFileBtn');
      this.quickUploadFolderBtn = document.getElementById('quickUploadFolderBtn');
      this.quickTogglePanelBtn = document.getElementById('quickTogglePanelBtn');
      this.closeBtn = document.querySelector('.close-panel-btn');
      this.fileInput = document.getElementById('fileUpload');
      this.folderInput = document.getElementById('folderUpload');
      this.fileList = document.querySelector('.file-list');
      this.allowedExts = new Set([
        '.pdf', '.cpp', '.cc', '.cxx', '.c', '.h', '.hpp',
        '.py', '.js', '.ts', '.md', '.tex', '.txt', '.json'
      ]);
      this.initEventListeners();
      this.syncFilesFromServer();
    }

    saveSelectedState() {
      this.hasInitializedSelection = true;
      localStorage.setItem('rag_selected_files', JSON.stringify(Array.from(this.selectedFiles)));
    }

    getActiveFiles() {
      return this.files
        .map(f => f.name)
        .filter(name => this.selectedFiles.has(name));
    }

    toggleFileSelection(filename) {
      if (this.selectedFiles.has(filename)) {
        this.selectedFiles.delete(filename);
      } else {
        this.selectedFiles.add(filename);
      }
      this.saveSelectedState();
      this.renderFiles();
      this.updatePaperclipBadge();
    }

    closeQuickMenu() {
      this.quickMenu?.classList.add('hidden');
      this.toggleBtn?.classList.remove('menu-open');
    }

    initEventListeners() {
      FloatingMenuManager.register('attachQuick', () => this.closeQuickMenu());

      // 1. 點擊左側「+」號：切換快速選單
      this.toggleBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        if (!this.quickMenu) {
          this.filePanel?.classList.toggle('collapsed');
          return;
        }
        const willOpen = this.quickMenu.classList.contains('hidden');
        if (willOpen) {
          FloatingMenuManager.closeAll('attachQuick');
        }
        this.quickMenu.classList.toggle('hidden', !willOpen);
        this.toggleBtn.classList.toggle('menu-open', willOpen);
      });

      // 2. 快速選單：上傳檔案並展開右側 Local RAG 面板
      this.quickUploadFileBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.closeQuickMenu();
        this.filePanel?.classList.remove('collapsed');
        this.fileInput?.click();
      });

      // 3. 快速選單：上傳整個專案資料夾並展開右側面板
      this.quickUploadFolderBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.closeQuickMenu();
        this.filePanel?.classList.remove('collapsed');
        this.folderInput?.click();
      });

      // 4. 快速選單 & 研究介面知識庫按鈕：開關右側共用的 Local RAG 檔案管理面板
      this.quickTogglePanelBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.closeQuickMenu();
        this.filePanel?.classList.toggle('collapsed');
      });

      this.researchToggleBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.filePanel?.classList.toggle('collapsed');
      });

      document.getElementById('quickRagPanelBtn')?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.closeQuickMenu();
        this.filePanel?.classList.toggle('collapsed');
      });

      // 5. 點擊畫面空白處時：自動收合快速選單與展開中的 Local RAG 面板
      document.addEventListener('click', (e) => {
        const clickedInsideMenu =
          e.target.closest('.attach-menu-wrapper') ||
          e.target.closest('#toggleFilePanel') ||
          e.target.closest('#quickRagPanelBtn') ||
          e.target.closest('#researchFilePanelBtn');
        const clickedInsidePanel = this.filePanel && this.filePanel.contains(e.target);

        if (!clickedInsideMenu) {
          this.closeQuickMenu();
        }

        if (
          this.filePanel &&
          !this.filePanel.classList.contains('collapsed') &&
          !clickedInsidePanel &&
          !clickedInsideMenu
        ) {
          this.filePanel.classList.add('collapsed');
        }
      });

      // 6. 按下 Esc 鍵快速收合選單與面板
      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          this.closeQuickMenu();
          this.filePanel?.classList.add('collapsed');
        }
      });

      this.closeBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        this.filePanel?.classList.add('collapsed');
      });

      this.fileInput?.addEventListener('change', (e) => this.handleFileUpload(e.target.files));
      this.folderInput?.addEventListener('change', (e) => this.handleFileUpload(e.target.files));
    }

    async syncFilesFromServer() {
      try {
        const res = await fetch('/api/files');
        if (res.ok) {
          const data = await res.json();
          const prevNames = new Set(this.files.map(f => f.name));
          this.files = data.files || [];

          if (!this.hasInitializedSelection) {
            this.files.forEach(f => this.selectedFiles.add(f.name));
          } else {
            const currentNames = new Set(this.files.map(f => f.name));
            this.files.forEach(f => {
              if (!prevNames.has(f.name) && prevNames.size > 0) {
                this.selectedFiles.add(f.name);
              }
            });
            for (const name of Array.from(this.selectedFiles)) {
              if (!currentNames.has(name)) this.selectedFiles.delete(name);
            }
          }
          this.saveSelectedState();
          this.renderFiles();
          this.updatePaperclipBadge();
        }
      } catch (err) {
        console.warn('無法同步端側知識庫檔案:', err);
      }
    }

    updatePaperclipBadge() {
      const activeCount = this.getActiveFiles().length;

      if (this.toggleBtn) {
        this.toggleBtn.querySelector('.rag-file-count-badge')?.remove();
        if (activeCount > 0) {
          this.toggleBtn.classList.add('has-active-files');
          this.toggleBtn.title = `端側混合檢索已啟用 (${activeCount}/${this.files.length} 個檔案)`;
          const badge = document.createElement('span');
          badge.className = 'rag-file-count-badge';
          badge.textContent = activeCount;
          this.toggleBtn.appendChild(badge);
        } else {
          this.toggleBtn.classList.remove('has-active-files');
          this.toggleBtn.title = this.files.length > 0
            ? '目前未勾選任何 RAG 檔案（開啟右側面板勾選）'
            : '附加圖片、檔案或管理知識庫';
        }
      }

      if (this.researchToggleBtn) {
        this.researchToggleBtn.classList.toggle('has-active-files', activeCount > 0);
        this.researchToggleBtn.title = activeCount > 0
          ? `研究時將納入 ${activeCount}/${this.files.length} 個本地知識庫檔案`
          : '管理並勾選要納入研究的本地知識庫檔案';
      }
      if (this.researchBadge) {
        this.researchBadge.textContent = activeCount;
        this.researchBadge.classList.toggle('hidden', activeCount === 0);
      }
    }

    async handleFileUpload(fileListObj) {
      if (!fileListObj || fileListObj.length === 0) return;
      const formData = new FormData();
      const uploadedNames = [];
      let validCount = 0;

      for (const file of fileListObj) {
        const ext = '.' + file.name.split('.').pop().toLowerCase();
        const relPath = file.webkitRelativePath || file.name;
        if (relPath.includes('/.git/') || relPath.includes('/build/') || relPath.includes('/node_modules/')) {
          continue;
        }
        if (!this.allowedExts.has(ext)) continue;

        formData.append('files', file, relPath);
        uploadedNames.push(relPath);
        validCount++;
      }

      if (validCount === 0) {
        showToast('未偵測到支援的論文 (.pdf/.tex) 或程式碼 (.cpp/.h/.py) 檔案喔！', 'warning');
        return;
      }

      showToast(`月讀醬正在為 ${validCount} 個檔案建立 BGE + BM25 端側索引...`, 'info', 4000);

      try {
        const res = await fetch('/api/files/upload', {
          method: 'POST',
          body: formData
        });
        const data = await res.json();
        if (data.files) {
          this.files = data.files;
          uploadedNames.forEach(name => this.selectedFiles.add(name));
          this.saveSelectedState();
          this.renderFiles();
          this.updatePaperclipBadge();
          showToast(`✨ 成功建立端側混合檢索索引！共載入 ${this.files.length} 個檔案`, 'success');
        }
      } catch (err) {
        console.error('上傳索引失敗:', err);
        showToast('建立端側索引失敗 (´;ω;`)', 'error');
      } finally {
        if (this.fileInput) this.fileInput.value = '';
        if (this.folderInput) this.folderInput.value = '';
      }
    }

    async deleteFile(filename) {
      try {
        const res = await fetch(`/api/files/${encodeURIComponent(filename)}`, {
          method: 'DELETE'
        });
        const data = await res.json();
        this.files = data.files || [];
        this.selectedFiles.delete(filename);
        this.saveSelectedState();
        this.renderFiles();
        this.updatePaperclipBadge();
        showToast(`已從知識庫移除 ${filename}`, 'info');
      } catch (err) {
        showToast('刪除失敗', 'error');
      }
    }

    renderFiles() {
      if (!this.fileList) return;
      this.fileList.innerHTML = '';

      if (this.files.length === 0) {
        this.fileList.innerHTML = `
          <li class="file-empty-hint" style="text-align:center;padding:24px 12px;color:rgba(255,255,255,0.45);font-size:0.85rem;">
            尚未載入任何檔案，點擊右上角圖示上傳
          </li>
        `;
        return;
      }

      // 頂部狀態與全選/取消工具列
      const activeCount = this.getActiveFiles().length;
      const allSelected = activeCount === this.files.length;
      const toolbarLi = document.createElement('li');
      toolbarLi.className = 'file-list-toolbar';
      toolbarLi.innerHTML = `
        <span class="file-selected-summary">已勾選檢索：<strong>${activeCount}</strong> / ${this.files.length}</span>
        <button type="button" class="file-select-all-btn">${allSelected ? '全部取消' : '全選'}</button>
      `;
      toolbarLi.querySelector('.file-select-all-btn').addEventListener('click', (e) => {
        e.stopPropagation();
        if (allSelected) {
          this.selectedFiles.clear();
        } else {
          this.files.forEach(f => this.selectedFiles.add(f.name));
        }
        this.saveSelectedState();
        this.renderFiles();
        this.updatePaperclipBadge();
      });
      this.fileList.appendChild(toolbarLi);

      // 各檔案項目（含勾選開關）
      this.files.forEach((file) => {
        const isSelected = this.selectedFiles.has(file.name);
        const isPdf = file.name.toLowerCase().endsWith('.pdf');

        const li = document.createElement('li');
        li.className = `file-item ${isSelected ? 'is-selected' : 'is-unselected'}`;
        li.title = `${file.name}\n（點擊切換是否納入本次對話檢索）`;

        li.innerHTML = `
          <span class="file-select-check" aria-hidden="true">
            <i class="fa-solid ${isSelected ? 'fa-circle-check' : 'fa-regular fa-circle'}"></i>
          </span>
          <i class="fa ${isPdf ? 'fa-file-pdf' : 'fa-file-code'}" style="margin-right:8px;color:#ae8ddd;flex-shrink:0;"></i>
          <span class="file-name">${escapeHtml(file.name)}</span>
          <span class="file-chunk-badge">${file.chunks} chunks</span>
          <button type="button" class="delete-file" title="移除索引"><i class="fa fa-trash"></i></button>
        `;

        // 點擊整列切換勾選狀態
        li.addEventListener('click', (e) => {
          e.stopPropagation();
          this.toggleFileSelection(file.name);
        });

        // 點擊刪除按鈕僅刪除檔案，不觸發切換也不收合面板
        li.querySelector('.delete-file').addEventListener('click', (e) => {
          e.stopPropagation();
          this.deleteFile(file.name);
        });

        this.fileList.appendChild(li);
      });
    }
  }

  // ========== 長期記憶筆記管理 (Memory Inspector) ==========
  class MemoryManager {
    constructor() {
      this.facts = [];
      this.maxFacts = DEFAULT_MAX_FACTS;
      this.editingIndex = null;

      this.modal = document.getElementById('memoryModal');
      this.openBtn = document.getElementById('openMemoryModalBtn');
      this.closeBtn = document.getElementById('closeMemoryModalBtn');
      this.doneBtn = document.getElementById('doneMemoryModalBtn');
      this.newInput = document.getElementById('newMemoryInput');
      this.addBtn = document.getElementById('addMemoryBtn');
      this.listEl = document.getElementById('memoryFactsList');
      this.countBadge = document.getElementById('memoryCountBadge');
      this.clearAllBtn = document.getElementById('modalClearAllMemoryBtn');

      this.initEvents();
    }

    initEvents() {
      this.openBtn?.addEventListener('click', () => this.open());
      this.closeBtn?.addEventListener('click', () => this.close());
      this.doneBtn?.addEventListener('click', () => this.close());

      this.modal?.addEventListener('click', (e) => {
        if (e.target === this.modal) this.close();
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && this.modal && !this.modal.classList.contains('hidden')) {
          this.close();
        }
      });

      this.addBtn?.addEventListener('click', () => this.addFact());
      bindEnterWithIME(this.newInput, () => this.addFact(), false);

      this.clearAllBtn?.addEventListener('click', async () => {
        if (AppState.isBusy()) {
          showToast(`${AppState.getBusyReason()}，請稍候喔～`, 'warning');
          return;
        }
        const ok = await showCustomConfirm({
          title: '清空長期記憶',
          message: '確定要清空月讀醬的所有長期記憶嗎？此操作無法復原。',
          confirmText: '確定清空',
          danger: true
        });
        if (!ok) return;
        try {
          await fetch('/clear_memory', { method: 'POST' });
          this.facts = [];
          this.editingIndex = null;
          this.render();
          showToast('已清空所有長期記憶', 'info');
        } catch {
          showToast('清空失敗', 'error');
        }
      });
    }

    async open() {
      if (!this.modal) return;
      this.editingIndex = null;
      this.modal.classList.remove('hidden');
      await this.loadFacts();
    }

    close() {
      this.editingIndex = null;
      this.modal?.classList.add('hidden');
    }

    async loadFacts() {
      try {
        const res = await fetch('/api/memory');
        if (res.ok) {
          const data = await res.json();
          this.facts = data.facts || [];
          this.maxFacts = data.max_facts || DEFAULT_MAX_FACTS;
          this.render();
        }
      } catch (e) {
        console.error('載入長期記憶失敗:', e);
        showToast('無法載入記憶筆記', 'error');
      }
    }

    async addFact() {
      const text = this.newInput?.value.trim();
      if (!text) return;

      try {
        const res = await fetch('/api/memory', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fact: text })
        });
        const data = await res.json();
        if (data.success) {
          this.facts = data.facts || [];
          this.newInput.value = '';
          this.render();
          showToast('已寫入月讀醬的記憶筆記 ✨', 'success', 2000);
        } else {
          showToast(data.error || '新增失敗', 'warning');
        }
      } catch {
        showToast('新增記憶失敗', 'error');
      }
    }

    async saveEditedFact(index, newText) {
      const clean = newText.trim();
      if (!clean) {
        showToast('記憶內容不能為空', 'warning');
        return;
      }
      try {
        const res = await fetch(`/api/memory/${index}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ fact: clean })
        });
        const data = await res.json();
        if (data.success) {
          this.facts = data.facts || [];
          this.editingIndex = null;
          this.render();
          showToast('記憶已更新', 'success', 1800);
        }
      } catch {
        showToast('更新失敗', 'error');
      }
    }

    async deleteFact(index) {
      try {
        const res = await fetch(`/api/memory/${index}`, { method: 'DELETE' });
        const data = await res.json();
        if (data.success) {
          this.facts = data.facts || [];
          if (this.editingIndex === index) this.editingIndex = null;
          this.render();
          showToast('已移除該條記憶', 'info', 1800);
        }
      } catch {
        showToast('刪除失敗', 'error');
      }
    }

    render() {
      if (this.countBadge) {
        this.countBadge.textContent = `${this.facts.length} / ${this.maxFacts}`;
      }
      if (!this.listEl) return;
      this.listEl.innerHTML = '';

      if (this.facts.length === 0) {
        this.listEl.innerHTML = `
          <li class="memory-empty-state">
            月讀醬目前還沒有記下任何長期筆記喔～<br>
            多跟她聊聊天，或在上方輸入框手動新增吧 (•ω•)/
          </li>
        `;
        return;
      }

      this.facts.forEach((fact, idx) => {
        const li = document.createElement('li');
        li.className = 'memory-fact-item';

        const numSpan = document.createElement('span');
        numSpan.className = 'memory-fact-index';
        numSpan.textContent = `#${idx + 1}`;
        li.appendChild(numSpan);

        if (this.editingIndex === idx) {
          const editInput = document.createElement('input');
          editInput.type = 'text';
          editInput.className = 'memory-fact-edit-input';
          editInput.value = fact;
          editInput.maxLength = 200;

          const actions = document.createElement('div');
          actions.className = 'memory-fact-actions';

          const saveBtn = document.createElement('button');
          saveBtn.type = 'button';
          saveBtn.className = 'memory-icon-btn save';
          saveBtn.title = '儲存修改';
          saveBtn.innerHTML = '<i class="fa-solid fa-check"></i>';
          saveBtn.addEventListener('click', () => this.saveEditedFact(idx, editInput.value));

          const cancelBtn = document.createElement('button');
          cancelBtn.type = 'button';
          cancelBtn.className = 'memory-icon-btn';
          cancelBtn.title = '取消';
          cancelBtn.innerHTML = '<i class="fa-solid fa-xmark"></i>';
          cancelBtn.addEventListener('click', () => {
            this.editingIndex = null;
            this.render();
          });

          bindEnterWithIME(editInput, () => this.saveEditedFact(idx, editInput.value), false);
          actions.append(saveBtn, cancelBtn);
          li.append(editInput, actions);
          requestAnimationFrame(() => editInput.focus());
        } else {
          const textSpan = document.createElement('span');
          textSpan.className = 'memory-fact-text';
          textSpan.textContent = fact;

          const actions = document.createElement('div');
          actions.className = 'memory-fact-actions';

          const editBtn = document.createElement('button');
          editBtn.type = 'button';
          editBtn.className = 'memory-icon-btn';
          editBtn.title = '編輯此條記憶';
          editBtn.innerHTML = '<i class="fa-solid fa-pen"></i>';
          editBtn.addEventListener('click', () => {
            this.editingIndex = idx;
            this.render();
          });

          const delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'memory-icon-btn delete';
          delBtn.title = '刪除此條記憶';
          delBtn.innerHTML = '<i class="fa-solid fa-trash"></i>';
          delBtn.addEventListener('click', () => this.deleteFact(idx));

          actions.append(editBtn, delBtn);
          li.append(textSpan, actions);
        }

        this.listEl.appendChild(li);
      });
    }
  }

  // ========== UI 控制器 ==========
  class UIController {
    constructor() {
      this.initTabs();
      this.initExpandToggle();
      this.initIntimacyAlignment();
      this.initModals();
    }

    initTabs() {
      document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', function () {
          document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
          this.classList.add('active');

          const chatTab = document.getElementById('sidebar-chat');
          const fileTab = document.getElementById('sidebar-file');
          const historyTab = document.getElementById('sidebar-research-history');

          if (chatTab) chatTab.style.display = this.dataset.tab === 'chat' ? '' : 'none';
          if (fileTab) fileTab.style.display = this.dataset.tab === 'file' ? '' : 'none';
          if (historyTab) historyTab.style.display = this.dataset.tab === 'research-history' ? '' : 'none';
        });
      });
    }

    initExpandToggle() {
      const btn = document.querySelector('.edge-toggle-btn');
      const container = document.querySelector('.container');
      const btnIcon = btn?.querySelector('i');
      if (!btn || !container || !btnIcon) return;

      const updateState = (isExpanded) => {
        container.classList.toggle('chat-expanded', isExpanded);
        btn.classList.toggle('collapsed', isExpanded);
        btn.title = isExpanded ? "展開Live2D" : "收合Live2D";
        btnIcon.className = isExpanded ? 'fa fa-chevron-right' : 'fa fa-chevron-left';
        localStorage.setItem('chat_expanded', isExpanded);

        const intimacy = document.getElementById('intimacy-display');
        if (intimacy) intimacy.style.left = '';

        requestAnimationFrame(() => {
          window.app?.live2d?.handleResize();
          window._syncRenderPauseState?.();
        });
        setTimeout(() => {
          window.app?.live2d?.handleResize();
          window._syncRenderPauseState?.();
        }, 400);
      };

      const savedState = localStorage.getItem('chat_expanded') === 'true';
      updateState(savedState);

      btn.addEventListener('click', () => {
        updateState(!container.classList.contains('chat-expanded'));
      });
    }

    alignIntimacy() {
      const intimacy = document.getElementById('intimacy-display');
      if (intimacy) intimacy.style.left = '';
    }

    initIntimacyAlignment() {
      this.alignIntimacy();
    }

    initModals() {
      const overlay = document.getElementById("audio-permission-overlay");
      if (overlay) {
        overlay.style.display = localStorage.getItem("hasVisited") ? "none" : "flex";
      }
      document.getElementById("startChatBtn")?.addEventListener("click", initAudioPermission);
      document.getElementById("showTermsBtn")?.addEventListener("click", showTerms);
      document.getElementById("aboutBtn")?.addEventListener("click", showTerms);
      document.getElementById("closeTermsBtn")?.addEventListener("click", closeTerms);

      const termsModal = document.getElementById("termsModal");
      termsModal?.addEventListener("click", (e) => {
        if (e.target === termsModal) closeTerms();
      });
    }
  }

  // ========== 專案空間管理器 (Projects) ==========
  class ProjectManager {
    constructor(chatManager) {
      this.chatManager = chatManager;
      this.projects = [];
      this.activeProjectId = null;
      this.isOverviewOpen = false;
      this.projectFiles = [];

      // Sidebar elements
      this.newProjectBtn = document.getElementById('newProjectBtn');
      this.projectListEl = document.getElementById('projectList');

      // Banner & Overview elements
      this.chatMessagesEl = document.getElementById('chat-messages');
      this.chatInputAreaEl = document.getElementById('chat-input-area');
      this.bannerEl = document.getElementById('projectChatBanner');
      this.backToOverviewBtn = document.getElementById('backToProjectOverviewBtn');
      this.bannerNameEl = document.getElementById('projectBannerName');
      this.bannerTagsEl = document.getElementById('projectBannerTags');

      this.overviewPanelEl = document.getElementById('projectOverviewPanel');
      this.overviewNameEl = document.getElementById('projectOverviewName');
      this.renameProjectBtn = document.getElementById('renameProjectBtn');
      this.deleteProjectBtn = document.getElementById('deleteProjectBtn');

      this.filesCardBtn = document.getElementById('projectFilesCardBtn');
      this.fileCountLabelEl = document.getElementById('projectFileCountLabel');
      this.instructionsCardBtn = document.getElementById('projectInstructionsCardBtn');
      this.instructionsStatusLabelEl = document.getElementById('projectInstructionsStatusLabel');

      this.filesDrawerEl = document.getElementById('projectFilesDrawer');
      this.fileUploadInput = document.getElementById('projectFileUploadInput');
      this.filesListEl = document.getElementById('projectFilesList');

      this.editInstructionsBtn = document.getElementById('editProjectInstructionsBtn');
      this.instructionsPreviewEl = document.getElementById('projectInstructionsPreview');
      this.instructionsEditorEl = document.getElementById('projectInstructionsEditor');
      this.instructionsTextarea = document.getElementById('projectInstructionsTextarea');
      this.overridePersonaCheck = document.getElementById('projectOverridePersonaCheck');
      this.cancelInstructionsBtn = document.getElementById('cancelProjectInstructionsBtn');
      this.saveInstructionsBtn = document.getElementById('saveProjectInstructionsBtn');

      this.toggleMemoryScopeBtn = document.getElementById('toggleProjectMemoryScopeBtn');
      this.projectRoomsListEl = document.getElementById('projectRoomsList');
      this.newChatInput = document.getElementById('projectNewChatInput');
      this.newChatSendBtn = document.getElementById('projectNewChatSendBtn');

      this.initEvents();
      this.loadProjects();
    }

    initEvents() {
      this.newProjectBtn?.addEventListener('click', () => this.createProject());
      this.backToOverviewBtn?.addEventListener('click', () => {
        const currentRoomObj = this.chatManager?.data?.[this.chatManager.currentRoom];
        const pid = currentRoomObj?.projectId || this.activeProjectId;
        if (pid) this.openProjectOverview(pid);
      });

      this.renameProjectBtn?.addEventListener('click', () => this.renameActiveProject());
      this.deleteProjectBtn?.addEventListener('click', () => this.deleteActiveProject());

      this.filesCardBtn?.addEventListener('click', () => {
        if (!this.filesDrawerEl) return;
        const willOpen = this.filesDrawerEl.classList.contains('hidden');
        this.filesDrawerEl.classList.toggle('hidden', !willOpen);
        if (willOpen && this.activeProjectId) {
          this.loadProjectFiles(this.activeProjectId);
        }
      });

      this.fileUploadInput?.addEventListener('change', (e) => {
        const files = Array.from(e.target.files || []);
        e.target.value = '';
        if (files.length > 0) this.uploadProjectFiles(files);
      });

      this.instructionsCardBtn?.addEventListener('click', () => this.openInstructionsEditor());
      this.editInstructionsBtn?.addEventListener('click', () => this.openInstructionsEditor());
      this.cancelInstructionsBtn?.addEventListener('click', () => this.closeInstructionsEditor());
      this.saveInstructionsBtn?.addEventListener('click', () => this.saveInstructions());

      this.toggleMemoryScopeBtn?.addEventListener('click', () => this.toggleMemoryScope());

      this.newChatSendBtn?.addEventListener('click', () => this.startNewChatInProject());
      bindEnterWithIME(this.newChatInput, () => this.startNewChatInProject());
    }

    getProjectById(projectId) {
      if (!projectId) return null;
      return this.projects.find(p => p.id === projectId) || null;
    }

    getProjectRoomTitles(projectId) {
      const data = this.chatManager?.data || {};
      return Object.keys(data).filter(title => data[title]?.projectId === projectId);
    }

    async loadProjects() {
      try {
        const res = await fetch('/api/projects');
        if (!res.ok) return;
        const payload = await res.json();
        this.projects = Array.isArray(payload.projects) ? payload.projects : [];
        this.renderSidebarProjects();

        if (this.isOverviewOpen && this.activeProjectId) {
          if (this.getProjectById(this.activeProjectId)) {
            this.renderOverview();
          } else {
            this.closeOverview();
          }
        } else {
          const currentRoomObj = this.chatManager?.data?.[this.chatManager.currentRoom] || null;
          this.syncProjectBannerForRoom(currentRoomObj);
        }
      } catch (err) {
        console.error('載入專案列表失敗:', err);
      }
    }

    renderSidebarProjects() {
      if (!this.projectListEl) return;
      this.projectListEl.innerHTML = '';

      if (this.projects.length === 0) {
        const empty = document.createElement('li');
        empty.className = 'project-list-empty';
        empty.textContent = '尚無專案，點擊 + 建立';
        this.projectListEl.appendChild(empty);
        return;
      }

      const activeRoomProjectId =
        !this.isOverviewOpen && !this.chatManager?.isTemporaryChat
          ? this.chatManager?.data?.[this.chatManager.currentRoom]?.projectId
          : null;

      this.projects.forEach(project => {
        const li = document.createElement('li');
        const isActive =
          (this.isOverviewOpen && this.activeProjectId === project.id) ||
          activeRoomProjectId === project.id;
        li.className = 'project-list-item' + (isActive ? ' active' : '');
        li.dataset.projectId = project.id;

        const left = document.createElement('div');
        left.className = 'project-list-item-left';

        const icon = document.createElement('i');
        icon.className = 'fa-regular fa-folder';

        const nameSpan = document.createElement('span');
        nameSpan.className = 'project-list-item-name';
        nameSpan.textContent = project.name;
        nameSpan.title = project.name;

        left.append(icon, nameSpan);

        const roomCount = this.getProjectRoomTitles(project.id).length;
        const meta = document.createElement('span');
        meta.className = 'project-list-item-meta';
        meta.textContent = roomCount > 0 ? `${roomCount}` : '';

        li.append(left, meta);
        li.addEventListener('click', () => this.openProjectOverview(project.id));
        this.projectListEl.appendChild(li);
      });
    }

    async createProject() {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再建立專案喔～`, 'warning');
        return;
      }
      const name = await showCustomPrompt({
        title: '新增專案空間',
        message: '為這個專案取個名稱（將擁有獨立參考文件、專案指令與記憶隔離）',
        defaultValue: '',
        placeholder: '例如：ML 實驗分析、碩士論文研究...'
      });
      if (!name || !name.trim()) return;

      try {
        const res = await fetch('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: name.trim(), memory_scope: 'project' })
        });
        const data = await res.json();
        if (!res.ok || !data.project) {
          throw new Error(data.detail || '建立專案失敗');
        }
        this.projects.unshift(data.project);
        this.renderSidebarProjects();
        await this.openProjectOverview(data.project.id);
        showToast(`已建立專案「${data.project.name}」`, 'success');
      } catch (err) {
        showToast(err.message || '建立專案失敗', 'error');
      }
    }

    async openProjectOverview(projectId) {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再切換專案喔～`, 'warning');
        return;
      }
      const project = this.getProjectById(projectId);
      if (!project) return;

      this.chatManager?.stopActiveTypeWriter?.();
      if (this.chatManager?.isTemporaryChat) {
        this.chatManager.isTemporaryChat = false;
        this.chatManager.tempMessages = [];
        this.chatManager._syncTempChatUi?.();
      }

      await window.switchMainView?.('chat');

      this.activeProjectId = projectId;
      this.isOverviewOpen = true;

      this.chatMessagesEl?.classList.add('hidden');
      this.chatInputAreaEl?.classList.add('hidden');
      this.bannerEl?.classList.add('hidden');
      this.overviewPanelEl?.classList.remove('hidden');
      this.filesDrawerEl?.classList.add('hidden');
      this.closeInstructionsEditor();

      document.querySelectorAll('.chat-item').forEach(el => el.classList.remove('active'));
      this.renderSidebarProjects();
      this.renderOverview();
      await this.loadProjectFiles(projectId);
    }

    closeOverview() {
      this.isOverviewOpen = false;
      this.overviewPanelEl?.classList.add('hidden');
      this.chatMessagesEl?.classList.remove('hidden');
      this.chatInputAreaEl?.classList.remove('hidden');
    }

    renderOverview() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project) return;

      if (this.overviewNameEl) this.overviewNameEl.textContent = project.name;
      if (this.fileCountLabelEl) {
        const count = Number(project.file_count || 0);
        this.fileCountLabelEl.textContent = `${count} 份文件`;
      }

      const hasInstr = Boolean((project.instructions || '').trim());
      if (this.instructionsStatusLabelEl) {
        if (hasInstr && project.override_persona) {
          this.instructionsStatusLabelEl.textContent = '已設定・純專業模式';
        } else if (hasInstr) {
          this.instructionsStatusLabelEl.textContent = '已設定';
        } else {
          this.instructionsStatusLabelEl.textContent = '未設定';
        }
      }

      if (this.instructionsPreviewEl) {
        this.instructionsPreviewEl.textContent = hasInstr
          ? project.instructions
          : '尚未設定專案指令，點擊「編輯」為此專案自訂回覆風格或研究規範。';
      }

      if (this.toggleMemoryScopeBtn) {
        this.toggleMemoryScopeBtn.textContent =
          project.memory_scope === 'global' ? '共用全域記憶' : '僅限此專案';
      }

      this.renderProjectRooms(project.id);
    }

    renderProjectRooms(projectId) {
      if (!this.projectRoomsListEl) return;
      this.projectRoomsListEl.innerHTML = '';

      const roomTitles = this.getProjectRoomTitles(projectId);
      if (roomTitles.length === 0) {
        const empty = document.createElement('li');
        empty.className = 'project-list-empty';
        empty.textContent = '此專案還沒有對話，在下方輸入問題即可開始新對話。';
        this.projectRoomsListEl.appendChild(empty);
        return;
      }

      roomTitles.forEach(title => {
        const isTitling = this.chatManager.autoTitlingRooms?.has(title);
        const li = document.createElement('li');
        li.className = 'project-room-row' + (isTitling ? ' is-titling' : '');

        const left = document.createElement('div');
        left.className = 'project-room-row-left';

        const icon = document.createElement('i');
        icon.className = 'fa-regular fa-message';

        const titleSpan = document.createElement('span');
        titleSpan.className = 'project-room-title';
        titleSpan.textContent = isTitling ? `${title}（命名中…）` : title;
        titleSpan.style.overflow = 'hidden';
        titleSpan.style.textOverflow = 'ellipsis';
        titleSpan.style.whiteSpace = 'nowrap';

        left.append(icon, titleSpan);

        const right = document.createElement('div');
        right.style.display = 'flex';
        right.style.alignItems = 'center';
        right.style.gap = '8px';

        const autoTitleBtn = document.createElement('button');
        autoTitleBtn.type = 'button';
        autoTitleBtn.className = 'project-file-row-del';
        autoTitleBtn.title = isTitling ? 'AI 正在生成標題...' : 'AI 自動生成標題';
        autoTitleBtn.disabled = Boolean(isTitling);
        autoTitleBtn.innerHTML = isTitling
          ? '<i class="fa-solid fa-spinner fa-spin"></i>'
          : '<i class="fa-solid fa-wand-magic-sparkles"></i>';
        autoTitleBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          this.chatManager.autoGenerateRoomTitle(title, { force: true });
        });

        const exportBtn = document.createElement('button');
        exportBtn.type = 'button';
        exportBtn.className = 'project-file-row-del';
        exportBtn.title = '匯出此對話 (.md)';
        exportBtn.innerHTML = '<i class="fa-solid fa-download"></i>';
        exportBtn.addEventListener('click', (e) => {
          e.stopPropagation();
          this.chatManager.exportRoomAsMarkdown(title);
        });

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'project-file-row-del';
        delBtn.title = '刪除此對話';
        delBtn.innerHTML = '<i class="fa-solid fa-trash"></i>';
        delBtn.addEventListener('click', async (e) => {
          e.stopPropagation();
          const ok = await showCustomConfirm({
            title: '刪除專案對話',
            message: `確定要刪除專案內的對話「${title}」嗎？`,
            confirmText: '確定刪除',
            cancelText: '取消',
            danger: true
          });
          if (!ok) return;
          delete this.chatManager.data[title];
          this.chatManager.saveData();
          this.renderProjectRooms(projectId);
          this.renderSidebarProjects();
        });

        const chevron = document.createElement('i');
        chevron.className = 'fa-solid fa-chevron-right project-room-row-chevron';

        right.append(autoTitleBtn, exportBtn, delBtn, chevron);
        li.append(left, right);
        li.addEventListener('click', () => {
          this.chatManager.selectRoom(title);
        });
        this.projectRoomsListEl.appendChild(li);
      });
    }

    async loadProjectFiles(projectId) {
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/files`);
        if (!res.ok) return;
        const data = await res.json();
        this.projectFiles = Array.isArray(data.files) ? data.files : [];
        const project = this.getProjectById(projectId);
        if (project) {
          project.file_count = this.projectFiles.length;
        }
        if (this.fileCountLabelEl) {
          this.fileCountLabelEl.textContent = `${this.projectFiles.length} 份文件`;
        }
        this.renderProjectFiles();
      } catch (err) {
        console.error('載入專案文件失敗:', err);
      }
    }

    renderProjectFiles() {
      if (!this.filesListEl) return;
      this.filesListEl.innerHTML = '';

      if (this.projectFiles.length === 0) {
        const empty = document.createElement('li');
        empty.className = 'project-list-empty';
        empty.textContent = '尚未上傳參考文件。上傳後此專案內的所有對話都會自動檢索。';
        this.filesListEl.appendChild(empty);
        return;
      }

      this.projectFiles.forEach(file => {
        const li = document.createElement('li');
        li.className = 'project-file-row';

        const nameSpan = document.createElement('span');
        nameSpan.textContent = file.name;
        nameSpan.style.overflow = 'hidden';
        nameSpan.style.textOverflow = 'ellipsis';
        nameSpan.style.whiteSpace = 'nowrap';

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'project-file-row-del';
        delBtn.title = '移除文件';
        delBtn.innerHTML = '<i class="fa-solid fa-xmark"></i>';
        delBtn.addEventListener('click', () => this.deleteProjectFile(file.name));

        li.append(nameSpan, delBtn);
        this.filesListEl.appendChild(li);
      });
    }

    async uploadProjectFiles(files) {
      const projectId = this.activeProjectId;
      if (!projectId || !files.length) return;

      const formData = new FormData();
      files.forEach(file => formData.append('files', file));

      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(projectId)}/files`, {
          method: 'POST',
          body: formData
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || data.detail || '上傳失敗');
        }

        const results = Array.isArray(data.results) ? data.results : [];
        const succeeded = results.filter(r => r && r.success !== false).length;
        const failed = results.filter(r => r && r.success === false);

        failed.forEach(r => {
          showToast(`${r.filename || '檔案'} 上傳失敗：${r.error || '未知錯誤'}`, 'error');
        });
        if (succeeded > 0) {
          showToast(`已上傳 ${succeeded} 份專案參考文件`, 'success');
        }

        if (Array.isArray(data.files)) {
          this.projectFiles = data.files;
          const project = this.getProjectById(projectId);
          if (project) project.file_count = this.projectFiles.length;
          if (this.fileCountLabelEl) {
            this.fileCountLabelEl.textContent = `${this.projectFiles.length} 份文件`;
          }
          this.renderProjectFiles();
        } else {
          await this.loadProjectFiles(projectId);
        }
      } catch (err) {
        showToast(err.message || '上傳專案文件失敗', 'error');
      }
    }

    async deleteProjectFile(filename) {
      const projectId = this.activeProjectId;
      if (!projectId) return;
      try {
        const res = await fetch(
          `/api/projects/${encodeURIComponent(projectId)}/files/${encodeURIComponent(filename)}`,
          { method: 'DELETE' }
        );
        if (!res.ok) throw new Error('刪除文件失敗');
        showToast(`已移除「${filename}」`, 'success');
        await this.loadProjectFiles(projectId);
      } catch (err) {
        showToast(err.message || '刪除文件失敗', 'error');
      }
    }

    openInstructionsEditor() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project || !this.instructionsEditorEl) return;
      if (this.instructionsTextarea) this.instructionsTextarea.value = project.instructions || '';
      if (this.overridePersonaCheck) this.overridePersonaCheck.checked = Boolean(project.override_persona);
      this.instructionsPreviewEl?.classList.add('hidden');
      this.instructionsEditorEl.classList.remove('hidden');
      this.instructionsTextarea?.focus();
    }

    closeInstructionsEditor() {
      this.instructionsEditorEl?.classList.add('hidden');
      this.instructionsPreviewEl?.classList.remove('hidden');
    }

    async saveInstructions() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project) return;
      const instructions = (this.instructionsTextarea?.value || '').trim();
      const overridePersona = Boolean(this.overridePersonaCheck?.checked);

      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(project.id)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            instructions,
            override_persona: overridePersona
          })
        });
        const data = await res.json();
        if (!res.ok || !data.project) throw new Error(data.detail || '儲存專案指令失敗');
        Object.assign(project, data.project);
        this.closeInstructionsEditor();
        this.renderOverview();
        showToast('已更新專案指令', 'success');
      } catch (err) {
        showToast(err.message || '儲存專案指令失敗', 'error');
      }
    }

    async toggleMemoryScope() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project) return;
      const nextScope = project.memory_scope === 'global' ? 'project' : 'global';

      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(project.id)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ memory_scope: nextScope })
        });
        const data = await res.json();
        if (!res.ok || !data.project) throw new Error(data.detail || '切換記憶範圍失敗');
        Object.assign(project, data.project);
        this.renderOverview();
        showToast(
          nextScope === 'project' ? '記憶範圍已設為「僅限此專案」' : '記憶範圍已設為「共用全域記憶」',
          'success'
        );
      } catch (err) {
        showToast(err.message || '切換記憶範圍失敗', 'error');
      }
    }

    async renameActiveProject() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project) return;
      const nextName = await showCustomPrompt({
        title: '重新命名專案',
        message: `將「${project.name}」修改為：`,
        defaultValue: project.name,
        placeholder: '輸入新的專案名稱...'
      });
      if (!nextName || !nextName.trim() || nextName.trim() === project.name) return;

      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(project.id)}`, {
          method: 'PUT',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ name: nextName.trim() })
        });
        const data = await res.json();
        if (!res.ok || !data.project) throw new Error(data.detail || '重新命名失敗');
        Object.assign(project, data.project);
        this.renderSidebarProjects();
        this.renderOverview();
        showToast(`專案已更名為「${project.name}」`, 'success');
      } catch (err) {
        showToast(err.message || '重新命名失敗', 'error');
      }
    }

    async deleteActiveProject() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project) return;
      const ok = await showCustomConfirm({
        title: '刪除專案空間',
        message: `確定要刪除「${project.name}」嗎？此專案內的參考文件、專屬記憶與專案對話都將一併移除。`,
        confirmText: '確定刪除',
        cancelText: '取消',
        danger: true
      });
      if (!ok) return;

      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(project.id)}`, {
          method: 'DELETE'
        });
        if (!res.ok) throw new Error('刪除專案失敗');

        // 移除屬於此專案的本機聊天室
        Object.keys(this.chatManager.data).forEach(title => {
          if (this.chatManager.data[title]?.projectId === project.id) {
            delete this.chatManager.data[title];
          }
        });
        this.chatManager.saveData();

        this.projects = this.projects.filter(p => p.id !== project.id);
        this.activeProjectId = null;
        this.closeOverview();
        this.syncProjectBannerForRoom(null);
        this.renderSidebarProjects();
        this.chatManager.renderSidebar();
        this.chatManager.selectFirstRoom();
        showToast(`已刪除專案「${project.name}」`, 'success');
      } catch (err) {
        showToast(err.message || '刪除專案失敗', 'error');
      }
    }

    _generateProjectRoomTitle(promptText) {
      const base = promptText.replace(/\s+/g, ' ').trim().slice(0, 18) || '專案對話';
      let candidate = base;
      let idx = 2;
      while (this.chatManager.data[candidate]) {
        candidate = `${base} (${idx})`;
        idx++;
      }
      return candidate;
    }

    startNewChatInProject() {
      const project = this.getProjectById(this.activeProjectId);
      if (!project) return;
      const text = (this.newChatInput?.value || '').trim();
      if (!text) {
        this.newChatInput?.focus();
        return;
      }

      const roomTitle = this._generateProjectRoomTitle(text);
      this.chatManager.data[roomTitle] = {
        messages: [],
        pinned: false,
        projectId: project.id,
        autoTitlePending: true
      };
      this.chatManager.saveData();
      this.newChatInput.value = '';

      this.renderSidebarProjects();
      this.chatManager.selectRoom(roomTitle);
      if (this.chatManager.chatInput) {
        this.chatManager.chatInput.value = text;
        this.chatManager.sendMessage();
      }
    }

    syncProjectBannerForRoom(roomObj) {
      if (!this.bannerEl) return;
      const projectId =
        !this.isOverviewOpen && !this.chatManager?.isTemporaryChat
          ? roomObj?.projectId
          : null;
      const project = this.getProjectById(projectId);

      if (!project) {
        this.bannerEl.classList.add('hidden');
        this.renderSidebarProjects();
        return;
      }

      this.activeProjectId = project.id;
      this.bannerEl.classList.remove('hidden');
      if (this.bannerNameEl) {
        this.bannerNameEl.textContent = `返回專案：${project.name}`;
      }
      if (this.bannerTagsEl) {
        this.bannerTagsEl.innerHTML = '';
        const tags = [];
        if ((project.instructions || '').trim()) tags.push('專案指令');
        if (project.override_persona) tags.push('純專業模式');
        tags.push(project.memory_scope === 'global' ? '共用記憶' : '獨立記憶');
        if (Number(project.file_count || 0) > 0) tags.push(`${project.file_count} 份文件`);

        tags.forEach(label => {
          const span = document.createElement('span');
          span.className = 'project-banner-tag';
          span.textContent = label;
          this.bannerTagsEl.appendChild(span);
        });
      }
      this.renderSidebarProjects();
    }
  }

  // ========== Context Window Inspector 管理器 ==========
  class ContextInspectorManager {
    constructor(chatManager) {
      this.chatManager = chatManager;
      this.circumference = 2 * Math.PI * 10.5;
      this.refreshTimer = null;
      this.lastUsage = null;
      this.isOpen = false;

      this.btn = document.getElementById('contextInspectorBtn');
      this.ringProgress = document.getElementById('contextRingProgress');
      this.ringPctLabel = document.getElementById('contextRingPctLabel');
      this.popover = document.getElementById('contextInspectorPopover');
      this.statusEl = document.getElementById('ctxInspectorStatus');
      this.usedEl = document.getElementById('ctxUsedTokens');
      this.maxEl = document.getElementById('ctxMaxTokens');
      this.pctEl = document.getElementById('ctxUsagePercent');
      this.modelNameEl = document.getElementById('ctxModelName');

      this.bars = {
        system: document.getElementById('ctxBarSystem'),
        history: document.getElementById('ctxBarHistory'),
        memory: document.getElementById('ctxBarMemory'),
        rag: document.getElementById('ctxBarRag'),
        current: document.getElementById('ctxBarCurrent')
      };

      this.vals = {
        system: document.getElementById('ctxValSystem'),
        history: document.getElementById('ctxValHistory'),
        memory: document.getElementById('ctxValMemory'),
        rag: document.getElementById('ctxValRag'),
        current: document.getElementById('ctxValCurrent'),
        remaining: document.getElementById('ctxValRemaining')
      };

      this.initEvents();
      this.scheduleRefresh(450);
    }

    initEvents() {
      FloatingMenuManager.register('contextInspector', () => {
        if (this.isOpen) this.setOpen(false);
      });

      this.btn?.addEventListener('click', (e) => {
        e.stopPropagation();
        const nextOpen = !this.isOpen;
        this.setOpen(nextOpen);
        if (nextOpen) {
          this.refresh('即時檢視');
        }
      });

      this.popover?.addEventListener('click', (e) => e.stopPropagation());

      document.addEventListener('click', () => {
        if (this.isOpen) this.setOpen(false);
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && this.isOpen) {
          this.setOpen(false);
        }
      });

      this.chatManager?.chatInput?.addEventListener('input', () => {
        this.scheduleRefresh(450);
      });
    }

    setOpen(open) {
      const nextOpen = Boolean(open);
      if (nextOpen) {
        FloatingMenuManager.closeAll('contextInspector');
      }
      this.isOpen = nextOpen;
      this.popover?.classList.toggle('hidden', !this.isOpen);
      this.btn?.classList.toggle('active', this.isOpen);
      this.btn?.setAttribute('aria-expanded', String(this.isOpen));
    }

    scheduleRefresh(delayMs = 300) {
      if (this.refreshTimer) clearTimeout(this.refreshTimer);
      this.refreshTimer = setTimeout(() => {
        this.refreshTimer = null;
        this.refresh('即時監控');
      }, delayMs);
    }

    _fmt(num) {
      return Number(num || 0).toLocaleString('en-US');
    }

    applyUsage(usage, statusLabel = '即時監控') {
      if (!usage || !usage.breakdown) return;
      this.lastUsage = usage;

      const maxTokens = Math.max(1, Number(usage.max_tokens || 8192));
      const usedTokens = Math.max(0, Number(usage.used_tokens || 0));
      const pct = Math.min(100, Math.max(0, Number(usage.usage_percent || 0)));
      const b = usage.breakdown;

      // 更新圓形進度環與右側百分比
      if (this.ringProgress) {
        const offset = this.circumference * (1 - pct / 100);
        this.ringProgress.style.strokeDasharray = `${this.circumference.toFixed(2)}`;
        this.ringProgress.style.strokeDashoffset = `${offset.toFixed(2)}`;
        this.ringProgress.classList.toggle('warn', pct >= 75 && pct < 90);
        this.ringProgress.classList.toggle('danger', pct >= 90);
      }
      if (this.ringPctLabel) {
        this.ringPctLabel.textContent = `${Math.round(pct)}%`;
      }

      if (this.btn) {
        this.btn.title = `Context Window: ${this._fmt(usedTokens)} / ${this._fmt(maxTokens)} tokens (${pct.toFixed(1)}%)`;
      }

      if (this.statusEl) this.statusEl.textContent = statusLabel;
      if (this.usedEl) this.usedEl.textContent = this._fmt(usedTokens);
      if (this.maxEl) this.maxEl.textContent = this._fmt(maxTokens);
      if (this.pctEl) this.pctEl.textContent = `${pct.toFixed(1)}%`;
      if (this.modelNameEl) this.modelNameEl.textContent = usage.model_name || 'Local LLM';

      const pctOf = (val) => `${Math.min(100, Math.max(0, (Number(val || 0) / maxTokens) * 100)).toFixed(2)}%`;
      if (this.bars.system) this.bars.system.style.width = pctOf(b.system_prompt);
      if (this.bars.history) this.bars.history.style.width = pctOf(b.chat_history);
      if (this.bars.memory) this.bars.memory.style.width = pctOf(b.long_term_memory);
      if (this.bars.rag) this.bars.rag.style.width = pctOf(b.retrieved_docs);
      if (this.bars.current) this.bars.current.style.width = pctOf(b.current_message);

      if (this.vals.system) this.vals.system.textContent = this._fmt(b.system_prompt);
      if (this.vals.history) this.vals.history.textContent = this._fmt(b.chat_history);
      if (this.vals.memory) this.vals.memory.textContent = this._fmt(b.long_term_memory);
      if (this.vals.rag) this.vals.rag.textContent = this._fmt(b.retrieved_docs);
      if (this.vals.current) this.vals.current.textContent = this._fmt(b.current_message);
      if (this.vals.remaining) this.vals.remaining.textContent = this._fmt(b.remaining_context);
    }

    async refresh(statusLabel = '即時監控') {
      if (!this.chatManager) return;
      try {
        const isTemp = Boolean(this.chatManager.isTemporaryChat);
        const currentRoom = this.chatManager.currentRoom || '';
        const roomObj = !isTemp ? this.chatManager.data?.[currentRoom] : null;
        const projectId = roomObj?.projectId || null;
        const rawDraft = (this.chatManager.chatInput?.value || '').trim();
        const draftMsg = typeof this.chatManager._composePromptWithQuote === 'function'
          ? this.chatManager._composePromptWithQuote(rawDraft, this.chatManager.pendingQuote)
          : rawDraft;
        const activeMessages = this.chatManager.getActiveMessages?.() || [];
        const historyPairs = !isTemp && typeof this.chatManager._buildPriorHistoryPairs === 'function'
          ? this.chatManager._buildPriorHistoryPairs(activeMessages)
          : [];

        const fileMgr = window.app?.file;
        const activeFiles = fileMgr?.getActiveFiles
          ? fileMgr.getActiveFiles()
          : (fileMgr?.files?.map(f => f.name) || []);

        const res = await fetch('/api/context/inspect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            room_id: isTemp ? '__temporary__' : currentRoom,
            project_id: projectId,
            temporary: isTemp,
            draft_message: draftMsg,
            history_override: historyPairs,
            active_files: activeFiles
          })
        });
        if (!res.ok) return;
        const data = await res.json();
        if (data?.context_usage) {
          this.applyUsage(data.context_usage, statusLabel);
        }
      } catch (err) {
        console.debug('Context Inspector 更新略過:', err);
      }
    }
  }

  // ========== Artifacts 獨立工作區管理器 ==========
  class ArtifactManager {
    constructor(chatManager) {
      this.chatManager = chatManager;
      this.storageKey = 'tsukuyomi_artifacts_v1';
      this.widthStorageKey = 'tsukuyomi_artifact_width_v1';
      this.store = this._loadStore(); // { [roomKey]: [{ id, filename, lang, displayLang, versions: [{ code, createdAt }], activeVersionIndex }] }
      this.activeRoomKey = null;
      this.activeArtifactId = null;
      this.activeMode = 'preview'; // 'editor' | 'preview'
      this.isDirty = false;
      this.isFullscreen = false;

      this.chatViewEl = document.getElementById('chat-view');
      this.resizerEl = document.getElementById('artifactResizer');
      this.panelEl = document.getElementById('artifactWorkspacePanel');
      this.titleGroupEl = document.getElementById('artifactTitleGroup');
      this.filenameEl = document.getElementById('artifactFilename');
      this.newBtn = document.getElementById('artifactNewBtn');
      this.copyBtn = document.getElementById('artifactCopyBtn');
      this.downloadBtn = document.getElementById('artifactDownloadBtn');
      this.fullscreenBtn = document.getElementById('artifactFullscreenBtn');
      this.closeBtn = document.getElementById('artifactCloseBtn');
      this.quickOpenBtn = document.getElementById('quickOpenArtifactBtn');

      this.tabEditorBtn = document.getElementById('artifactTabEditor');
      this.tabPreviewBtn = document.getElementById('artifactTabPreview');
      this.prevVerBtn = document.getElementById('artifactPrevVerBtn');
      this.nextVerBtn = document.getElementById('artifactNextVerBtn');
      this.verLabelEl = document.getElementById('artifactVerLabel');

      this.editorViewEl = document.getElementById('artifactEditorView');
      this.editorGutterEl = document.getElementById('artifactEditorGutter');
      this.codeTextarea = document.getElementById('artifactCodeTextarea');

      this.previewViewEl = document.getElementById('artifactPreviewView');
      this.codePreviewEl = document.getElementById('artifactCodePreview');
      this.mdPreviewEl = document.getElementById('artifactMarkdownPreview');
      this.framePreviewEl = document.getElementById('artifactPreviewFrame');

      this.footerMetaEl = document.getElementById('artifactFooterMeta');
      this.saveVerBtn = document.getElementById('artifactSaveVerBtn');
      this.sendToChatBtn = document.getElementById('artifactSendToChatBtn');

      this.initEvents();
      this._initResizer();
    }

    _loadStore() {
      try {
        const raw = localStorage.getItem(this.storageKey);
        const parsed = raw ? JSON.parse(raw) : {};
        return parsed && typeof parsed === 'object' ? parsed : {};
      } catch {
        return {};
      }
    }

    _saveStore() {
      try {
        localStorage.setItem(this.storageKey, JSON.stringify(this.store));
      } catch (e) {
        console.warn('儲存 Artifacts 失敗:', e);
      }
    }

    _getRoomKey() {
      if (this.chatManager?.isTemporaryChat) return '__temporary__';
      return this.chatManager?.currentRoom || '__default__';
    }

    renameRoomKey(oldTitle, newTitle) {
      if (!oldTitle || !newTitle || oldTitle === newTitle) return;
      if (!Object.prototype.hasOwnProperty.call(this.store, oldTitle)) return;
      const oldList = Array.isArray(this.store[oldTitle]) ? this.store[oldTitle] : [];
      const existing = Array.isArray(this.store[newTitle]) ? this.store[newTitle] : [];
      this.store[newTitle] = [...existing, ...oldList];
      delete this.store[oldTitle];
      this._saveStore();
    }

    _normalizeLangInfo(rawLang, code = '') {
      const low = String(rawLang || '').trim().toLowerCase();
      const map = {
        cpp: { lang: 'cpp', display: 'C++', ext: 'cpp' },
        'c++': { lang: 'cpp', display: 'C++', ext: 'cpp' },
        cc: { lang: 'cpp', display: 'C++', ext: 'cpp' },
        cxx: { lang: 'cpp', display: 'C++', ext: 'cpp' },
        c: { lang: 'c', display: 'C', ext: 'c' },
        h: { lang: 'cpp', display: 'C/C++ Header', ext: 'h' },
        hpp: { lang: 'cpp', display: 'C++ Header', ext: 'hpp' },
        python: { lang: 'python', display: 'Python', ext: 'py' },
        py: { lang: 'python', display: 'Python', ext: 'py' },
        javascript: { lang: 'javascript', display: 'JavaScript', ext: 'js' },
        js: { lang: 'javascript', display: 'JavaScript', ext: 'js' },
        jsx: { lang: 'javascript', display: 'JSX', ext: 'jsx' },
        typescript: { lang: 'typescript', display: 'TypeScript', ext: 'ts' },
        ts: { lang: 'typescript', display: 'TypeScript', ext: 'ts' },
        tsx: { lang: 'typescript', display: 'TSX', ext: 'tsx' },
        html: { lang: 'html', display: 'HTML', ext: 'html' },
        htm: { lang: 'html', display: 'HTML', ext: 'html' },
        svg: { lang: 'svg', display: 'SVG', ext: 'svg' },
        css: { lang: 'css', display: 'CSS', ext: 'css' },
        markdown: { lang: 'markdown', display: 'Markdown', ext: 'md' },
        md: { lang: 'markdown', display: 'Markdown', ext: 'md' },
        json: { lang: 'json', display: 'JSON', ext: 'json' },
        sql: { lang: 'sql', display: 'SQL', ext: 'sql' },
        rust: { lang: 'rust', display: 'Rust', ext: 'rs' },
        rs: { lang: 'rust', display: 'Rust', ext: 'rs' },
        go: { lang: 'go', display: 'Go', ext: 'go' },
        java: { lang: 'java', display: 'Java', ext: 'java' },
        bash: { lang: 'bash', display: 'Shell', ext: 'sh' },
        sh: { lang: 'bash', display: 'Shell', ext: 'sh' },
        zsh: { lang: 'bash', display: 'Shell', ext: 'sh' },
        yaml: { lang: 'yaml', display: 'YAML', ext: 'yaml' },
        yml: { lang: 'yaml', display: 'YAML', ext: 'yml' },
        latex: { lang: 'latex', display: 'LaTeX', ext: 'tex' },
        tex: { lang: 'latex', display: 'LaTeX', ext: 'tex' }
      };
      if (map[low]) return map[low];

      const trimmed = String(code || '').trim();
      if (/^<!doctype html|^<html[\s>]/i.test(trimmed)) return map.html;
      if (/^<svg[\s>]/i.test(trimmed)) return map.svg;
      return { lang: low || 'plaintext', display: rawLang ? rawLang.toUpperCase() : 'Code', ext: 'txt' };
    }

    _inferFilename(code, langInfo) {
      const text = String(code || '');
      const ext = langInfo.ext || 'txt';

      // 嘗試從 HTML <title> 推斷
      if (langInfo.lang === 'html') {
        const m = text.match(/<title>([^<]{1,40})<\/title>/i);
        if (m) {
          const slug = m[1].trim().toLowerCase().replace(/[^a-z0-9\u4e00-\u9fff]+/g, '_').replace(/^_|_$/g, '');
          if (slug) return `${slug}.html`;
        }
        return 'index.html';
      }

      // 嘗試從 class / struct / def / function 推斷檔名（例如 class BST -> bst.cpp）
      const patterns = [
        /\bclass\s+([A-Za-z_][A-Za-z0-9_]*)/,
        /\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)/,
        /\bdef\s+([A-Za-z_][A-Za-z0-9_]*)/,
        /\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)/
      ];
      for (const re of patterns) {
        const m = text.match(re);
        if (m && m[1] && m[1].toLowerCase() !== 'main') {
          return `${m[1].toLowerCase()}.${ext}`;
        }
      }

      const defaults = {
        cpp: 'main.cpp',
        c: 'main.c',
        python: 'script.py',
        javascript: 'script.js',
        typescript: 'index.ts',
        svg: 'graphic.svg',
        markdown: 'document.md',
        css: 'style.css',
        json: 'data.json'
      };
      return defaults[langInfo.lang] || `snippet.${ext}`;
    }

    initEvents() {
      this.closeBtn?.addEventListener('click', () => this.close());
      this.fullscreenBtn?.addEventListener('click', () => this.toggleFullscreen());
      this.newBtn?.addEventListener('click', () => this.createBlankDraftPrompt());
      this.sendToChatBtn?.addEventListener('click', () => this.sendToChat());

      this.quickOpenBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        window.app?.file?.closeQuickMenu?.();
        this.openFromQuickMenu();
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && this.isFullscreen) {
          this.toggleFullscreen(false);
        }
      });

      this.copyBtn?.addEventListener('click', async () => {
        const content = this._getCurrentDisplayedCode();
        try {
          await navigator.clipboard.writeText(content);
          this.copyBtn.innerHTML = '<i class="fa-solid fa-check"></i>';
          setTimeout(() => {
            this.copyBtn.innerHTML = '<i class="fa-regular fa-copy"></i>';
          }, 1500);
          showToast('已複製工作區內容', 'success', 1800);
        } catch {
          showToast('複製失敗，請手動選取', 'warning');
        }
      });

      this.downloadBtn?.addEventListener('click', () => {
        const artifact = this.getActiveArtifact();
        if (!artifact) return;
        const content = this._getCurrentDisplayedCode();
        const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = artifact.filename || 'artifact.txt';
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      });

      this.titleGroupEl?.addEventListener('click', async () => {
        const artifact = this.getActiveArtifact();
        if (!artifact) return;
        const nextName = await showCustomPrompt({
          title: '重新命名檔案',
          message: '請輸入新的檔案名稱（含副檔名可自動切換語言高亮）：',
          defaultValue: artifact.filename,
          placeholder: '例如：bst.cpp、script.py、index.html、notes.md...'
        });
        if (!nextName || !nextName.trim()) return;
        const cleanName = nextName.trim();
        artifact.filename = cleanName;
        const extMatch = cleanName.match(/\.([A-Za-z0-9+]+)$/);
        if (extMatch) {
          const langInfo = this._normalizeLangInfo(extMatch[1], this._getCurrentDisplayedCode());
          artifact.lang = langInfo.lang;
          artifact.displayLang = langInfo.display;
        }
        this._saveStore();
        this.render();
      });

      this.tabEditorBtn?.addEventListener('click', () => this.setMode('editor'));
      this.tabPreviewBtn?.addEventListener('click', () => this.setMode('preview'));

      this.prevVerBtn?.addEventListener('click', () => this.stepVersion(-1));
      this.nextVerBtn?.addEventListener('click', () => this.stepVersion(1));

      this.codeTextarea?.addEventListener('input', () => {
        this._updateLineGutter(this.codeTextarea.value);
        const artifact = this.getActiveArtifact();
        const curVer = artifact?.versions?.[artifact.activeVersionIndex];
        this.isDirty = Boolean(curVer && this.codeTextarea.value !== curVer.code);
        this.saveVerBtn?.classList.toggle('hidden', !this.isDirty);
      });

      this.codeTextarea?.addEventListener('scroll', () => {
        if (this.editorGutterEl) {
          this.editorGutterEl.scrollTop = this.codeTextarea.scrollTop;
        }
      });

      // 支援 Tab 鍵插入兩個空白
      this.codeTextarea?.addEventListener('keydown', (e) => {
        if (e.key === 'Tab') {
          e.preventDefault();
          const start = this.codeTextarea.selectionStart;
          const end = this.codeTextarea.selectionEnd;
          const val = this.codeTextarea.value;
          this.codeTextarea.value = val.slice(0, start) + '  ' + val.slice(end);
          this.codeTextarea.selectionStart = this.codeTextarea.selectionEnd = start + 2;
          this.codeTextarea.dispatchEvent(new Event('input'));
        }
      });

      this.saveVerBtn?.addEventListener('click', () => this.saveEditedAsNewVersion());
    }

    _initResizer() {
      if (!this.resizerEl || !this.panelEl) return;

      let isDragging = false;

      const onPointerMove = (e) => {
        if (!isDragging || !this.chatViewEl || this.isFullscreen) return;
        const rect = this.chatViewEl.getBoundingClientRect();
        const minW = 320;
        const maxW = Math.max(minW, Math.floor(rect.width - 280));
        const rawW = Math.round(rect.right - e.clientX);
        const clamped = Math.min(maxW, Math.max(minW, rawW));
        this.panelEl.style.width = `${clamped}px`;
      };

      const onPointerUp = () => {
        if (!isDragging) return;
        isDragging = false;
        this.resizerEl.classList.remove('dragging');
        document.body.classList.remove('artifact-resizing');
        window.removeEventListener('pointermove', onPointerMove);
        window.removeEventListener('pointerup', onPointerUp);
        if (this.panelEl.style.width) {
          try {
            localStorage.setItem(this.widthStorageKey, this.panelEl.style.width);
          } catch {}
        }
      };

      this.resizerEl.addEventListener('pointerdown', (e) => {
        if (this.isFullscreen) return;
        e.preventDefault();
        isDragging = true;
        this.resizerEl.classList.add('dragging');
        document.body.classList.add('artifact-resizing');
        window.addEventListener('pointermove', onPointerMove);
        window.addEventListener('pointerup', onPointerUp);
      });

      // 雙擊分隔線還原預設寬度
      this.resizerEl.addEventListener('dblclick', () => {
        this.panelEl.style.width = '';
        try {
          localStorage.removeItem(this.widthStorageKey);
        } catch {}
        showToast('已重設工作區預設寬度', 'info', 1600);
      });
    }

    toggleFullscreen(forceState = null) {
      const next = typeof forceState === 'boolean' ? forceState : !this.isFullscreen;
      this.isFullscreen = next;
      this.panelEl?.classList.toggle('fullscreen', next);
      this.resizerEl?.classList.toggle('hidden', next || this.panelEl?.classList.contains('hidden'));
      if (this.fullscreenBtn) {
        this.fullscreenBtn.innerHTML = next
          ? '<i class="fa-solid fa-compress"></i>'
          : '<i class="fa-solid fa-expand"></i>';
        this.fullscreenBtn.title = next ? '退出全螢幕（Esc）' : '全螢幕模式';
      }
    }

    openFromQuickMenu() {
      const roomKey = this._getRoomKey();
      const roomList = this.store[roomKey];
      if (Array.isArray(roomList) && roomList.length > 0) {
        const lastArt = roomList[roomList.length - 1];
        this.activeRoomKey = roomKey;
        this.activeArtifactId = lastArt.id;
        this.isDirty = false;
        this.activeMode = 'editor';
        this.open();
        this.render();
        this.codeTextarea?.focus();
        return;
      }
      this._createBlankDraft('draft.md');
    }

    async createBlankDraftPrompt() {
      const name = await showCustomPrompt({
        title: '建立新的工作區文件',
        message: '輸入檔案名稱與副檔名（例如 main.cpp、script.py、index.html、notes.md）：',
        defaultValue: 'draft.md',
        placeholder: '例如：main.cpp、script.py、draft.md...'
      });
      if (!name || !name.trim()) return;
      this._createBlankDraft(name.trim());
    }

    _createBlankDraft(filename) {
      const roomKey = this._getRoomKey();
      const extMatch = filename.match(/\.([A-Za-z0-9+]+)$/);
      const langInfo = this._normalizeLangInfo(extMatch ? extMatch[1] : 'md', '');

      if (!Array.isArray(this.store[roomKey])) {
        this.store[roomKey] = [];
      }
      const art = {
        id: `art_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        filename,
        lang: langInfo.lang,
        displayLang: langInfo.display,
        versions: [{ code: '', createdAt: Date.now() }],
        activeVersionIndex: 0
      };
      this.store[roomKey].push(art);
      this._saveStore();

      this.activeRoomKey = roomKey;
      this.activeArtifactId = art.id;
      this.isDirty = false;
      this.activeMode = 'editor';
      this.open();
      this.render();
      if (this.codeTextarea) {
        this.codeTextarea.value = '';
        this._updateLineGutter('');
        this.codeTextarea.focus();
      }
    }

    sendToChat() {
      if (AppState.isBusy()) {
        showToast(`${AppState.getBusyReason()}，請稍候再傳送喔～`, 'warning');
        return;
      }
      const artifact = this.getActiveArtifact();
      const rawContent = this._getCurrentDisplayedCode().trim();
      if (!rawContent) {
        showToast('工作區內容是空的，請先輸入文字或程式碼喔～', 'warning');
        this.setMode('editor');
        this.codeTextarea?.focus();
        return;
      }

      // 若編輯器有未儲存的修改，先同步進目前版本或存為新版本
      if (artifact && this.isDirty) {
        const curVer = artifact.versions[artifact.activeVersionIndex];
        if (curVer && !curVer.code.trim()) {
          curVer.code = this._getCurrentDisplayedCode();
        } else {
          artifact.versions.push({ code: this._getCurrentDisplayedCode(), createdAt: Date.now() });
          artifact.activeVersionIndex = artifact.versions.length - 1;
        }
        this.isDirty = false;
        this._saveStore();
        this.render();
      }

      if (this.isFullscreen) {
        this.toggleFullscreen(false);
      }

      const filename = artifact?.filename || 'snippet.txt';
      const lang = artifact?.lang || 'plaintext';
      const isPlainDoc = lang === 'markdown' || lang === 'plaintext';
      const formattedBlock = isPlainDoc
        ? rawContent
        : `\`\`\`${lang}\n${rawContent}\n\`\`\``;

      const existingPrompt = (this.chatManager?.chatInput?.value || '').trim();
      let finalMessage = '';
      if (existingPrompt) {
        finalMessage = `${existingPrompt}\n\n${formattedBlock}`;
      } else if (isPlainDoc) {
        finalMessage = rawContent;
      } else {
        finalMessage = `以下是我在工作區編輯的 \`${filename}\`，請幫我檢視：\n\n${formattedBlock}`;
      }

      if (this.chatManager?.chatInput) {
        this.chatManager.chatInput.value = finalMessage;
        this.chatManager.sendMessage();
      }
    }

    getActiveArtifact() {
      if (!this.activeRoomKey || !this.activeArtifactId) return null;
      const list = this.store[this.activeRoomKey] || [];
      return list.find(a => a.id === this.activeArtifactId) || null;
    }

    _getCurrentDisplayedCode() {
      if (this.activeMode === 'editor' && this.codeTextarea) {
        return this.codeTextarea.value;
      }
      const artifact = this.getActiveArtifact();
      const ver = artifact?.versions?.[artifact.activeVersionIndex];
      return ver?.code || '';
    }

    openFromCodeBlock({ code, lang, filename = null }) {
      const cleanCode = String(code || '').replace(/\n$/, '');
      if (!cleanCode.trim()) return;

      const roomKey = this._getRoomKey();
      const langInfo = this._normalizeLangInfo(lang, cleanCode);
      const inferredName = filename || this._inferFilename(cleanCode, langInfo);

      if (!Array.isArray(this.store[roomKey])) {
        this.store[roomKey] = [];
      }
      const roomList = this.store[roomKey];

      // 1. 若同聊天室中已有完全相同內容的 Artifact，直接切到該版本
      for (const art of roomList) {
        const matchIdx = art.versions.findIndex(v => v.code === cleanCode);
        if (matchIdx !== -1) {
          art.activeVersionIndex = matchIdx;
          this.activeRoomKey = roomKey;
          this.activeArtifactId = art.id;
          this.isDirty = false;
          this.activeMode = 'preview';
          this.open();
          this.render();
          return;
        }
      }

      // 2. 若同檔名或同語言已有 Artifact，自動追加為新版本（支援 < 1/2 > 版本切換）
      let target = roomList.find(a => a.filename === inferredName) || roomList.find(a => a.lang === langInfo.lang);
      if (target) {
        target.versions.push({ code: cleanCode, createdAt: Date.now() });
        target.activeVersionIndex = target.versions.length - 1;
      } else {
        target = {
          id: `art_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          filename: inferredName,
          lang: langInfo.lang,
          displayLang: langInfo.display,
          versions: [{ code: cleanCode, createdAt: Date.now() }],
          activeVersionIndex: 0
        };
        roomList.push(target);
      }

      this._saveStore();
      this.activeRoomKey = roomKey;
      this.activeArtifactId = target.id;
      this.isDirty = false;
      this.activeMode = 'preview';
      this.open();
      this.render();
    }

    saveEditedAsNewVersion() {
      const artifact = this.getActiveArtifact();
      if (!artifact || !this.codeTextarea) return;
      const edited = this.codeTextarea.value;
      artifact.versions.push({ code: edited, createdAt: Date.now() });
      artifact.activeVersionIndex = artifact.versions.length - 1;
      this.isDirty = false;
      this._saveStore();
      this.render();
      showToast(`已儲存為 Version ${artifact.versions.length}`, 'success', 2000);
    }

    stepVersion(delta) {
      const artifact = this.getActiveArtifact();
      if (!artifact || artifact.versions.length <= 1) return;
      const nextIdx = Math.min(artifact.versions.length - 1, Math.max(0, artifact.activeVersionIndex + delta));
      if (nextIdx === artifact.activeVersionIndex) return;
      artifact.activeVersionIndex = nextIdx;
      this.isDirty = false;
      this._saveStore();
      this.render();
    }

    setMode(mode) {
      this.activeMode = mode === 'editor' ? 'editor' : 'preview';
      this.render();
    }

    open() {
      if (this.panelEl && !this.isFullscreen) {
        try {
          const savedW = localStorage.getItem(this.widthStorageKey);
          if (savedW) this.panelEl.style.width = savedW;
        } catch {}
      }
      this.panelEl?.classList.remove('hidden');
      if (!this.isFullscreen) {
        this.resizerEl?.classList.remove('hidden');
      }
    }

    close() {
      if (this.isFullscreen) {
        this.toggleFullscreen(false);
      }
      this.panelEl?.classList.add('hidden');
      this.resizerEl?.classList.add('hidden');
    }

    _updateLineGutter(text) {
      if (!this.editorGutterEl) return;
      const lineCount = Math.max(1, String(text || '').split('\n').length);
      const nums = [];
      for (let i = 1; i <= lineCount; i++) nums.push(String(i));
      this.editorGutterEl.textContent = nums.join('\n');
    }

    _renderCodePreview(code, lang) {
      if (!this.codePreviewEl) return;
      let highlighted = '';
      try {
        if (window.hljs && lang && window.hljs.getLanguage(lang)) {
          highlighted = window.hljs.highlight(code, { language: lang, ignoreIllegals: true }).value;
        } else if (window.hljs) {
          highlighted = window.hljs.highlightAuto(code).value;
        } else {
          highlighted = escapeHtml(code);
        }
      } catch {
        highlighted = escapeHtml(code);
      }

      const lines = highlighted.split('\n');
      this.codePreviewEl.innerHTML = lines
        .map(
          (lineHtml, idx) =>
            `<div class="artifact-code-line"><span class="artifact-code-ln">${idx + 1}</span><span class="artifact-code-src">${lineHtml || ' '}</span></div>`
        )
        .join('');
    }

    render() {
      const artifact = this.getActiveArtifact();
      if (!artifact) return;

      const total = artifact.versions.length;
      const idx = Math.min(total - 1, Math.max(0, artifact.activeVersionIndex || 0));
      artifact.activeVersionIndex = idx;
      const currentCode = artifact.versions[idx]?.code || '';

      if (this.filenameEl) this.filenameEl.textContent = artifact.filename;
      if (this.verLabelEl) this.verLabelEl.textContent = `${idx + 1}/${total}`;
      if (this.prevVerBtn) this.prevVerBtn.disabled = idx <= 0;
      if (this.nextVerBtn) this.nextVerBtn.disabled = idx >= total - 1;
      if (this.footerMetaEl) {
        this.footerMetaEl.textContent = `${artifact.displayLang || 'Code'} · Version ${idx + 1}`;
      }

      const isEditor = this.activeMode === 'editor';
      this.tabEditorBtn?.classList.toggle('active', isEditor);
      this.tabEditorBtn?.setAttribute('aria-selected', String(isEditor));
      this.tabPreviewBtn?.classList.toggle('active', !isEditor);
      this.tabPreviewBtn?.setAttribute('aria-selected', String(!isEditor));

      this.editorViewEl?.classList.toggle('hidden', !isEditor);
      this.previewViewEl?.classList.toggle('hidden', isEditor);
      this.saveVerBtn?.classList.toggle('hidden', !(isEditor && this.isDirty));

      if (isEditor) {
        if (this.codeTextarea && !this.isDirty) {
          this.codeTextarea.value = currentCode;
        }
        this._updateLineGutter(this.codeTextarea ? this.codeTextarea.value : currentCode);
      } else {
        const previewCode = this.isDirty && this.codeTextarea ? this.codeTextarea.value : currentCode;
        this.codePreviewEl?.classList.add('hidden');
        this.mdPreviewEl?.classList.add('hidden');
        this.framePreviewEl?.classList.add('hidden');

        if (artifact.lang === 'html' || artifact.lang === 'svg') {
          if (this.framePreviewEl) {
            this.framePreviewEl.classList.remove('hidden');
            this.framePreviewEl.srcdoc =
              artifact.lang === 'svg'
                ? `<!DOCTYPE html><html><body style="margin:0;display:flex;align-items:center;justify-content:center;min-height:100vh;background:#111116;">${previewCode}</body></html>`
                : previewCode;
          }
        } else if (artifact.lang === 'markdown') {
          if (this.mdPreviewEl) {
            this.mdPreviewEl.classList.remove('hidden');
            renderMarkdownToElement(this.mdPreviewEl, previewCode);
          }
        } else {
          this.codePreviewEl?.classList.remove('hidden');
          this._renderCodePreview(previewCode, artifact.lang);
        }
      }
    }
  }

  // ========== RAG 引用原文預覽抽屜管理器（Citation Preview Drawer） ==========
  class CitationDrawerManager {
    constructor(chatManager) {
      this.chatManager = chatManager;
      this.sources = [];
      this.activeIndex = 0;
      this.isOpen = false;

      this.backdrop = document.getElementById('citationDrawerBackdrop');
      this.drawer = document.getElementById('citationPreviewDrawer');
      this.countBadge = document.getElementById('citationCountBadge');
      this.closeBtn = document.getElementById('citationDrawerCloseBtn');
      this.tabsList = document.getElementById('citationTabsList');
      this.titleEl = document.getElementById('citationDetailTitle');
      this.locationEl = document.getElementById('citationDetailLocation');
      this.metaEl = document.getElementById('citationDetailMeta');
      this.bodyEl = document.getElementById('citationExcerptBody');
      this.copyBtn = document.getElementById('citationCopyBtn');
      this.openUrlBtn = document.getElementById('citationOpenUrlBtn');
      this.quoteBtn = document.getElementById('citationQuoteToChatBtn');

      this.initEvents();
    }

    initEvents() {
      this.closeBtn?.addEventListener('click', () => this.close());
      this.backdrop?.addEventListener('click', () => this.close());

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && this.isOpen) {
          this.close();
        }
      });

      this.copyBtn?.addEventListener('click', async () => {
        const text = this._getActivePlainText();
        if (!text) return;
        try {
          await navigator.clipboard.writeText(text);
          showToast('已複製引用原文片段', 'success', 2000);
        } catch (err) {
          console.error('[CitationDrawer] 複製失敗:', err);
          showToast('複製失敗，請手動選取文字', 'error');
        }
      });

      this.quoteBtn?.addEventListener('click', () => {
        const src = this._getActiveSource();
        const rawText = this._getActivePlainText();
        if (!src || !rawText) return;

        const label = src.title || src.filename || src.url || '參考來源';
        const trimmed = rawText.length > 1100 ? `${rawText.slice(0, 1100)}...` : rawText;
        const quoteText = `[來源：${label}]\n${trimmed}`;

        this.chatManager?.setPendingQuote?.(quoteText);
        this.close();
        this.chatManager?.chatInput?.focus();
        showToast('已帶入引用原文至輸入框', 'success', 2000);
      });
    }

    open(sources, initialIndex = 0) {
      if (!this.drawer || !Array.isArray(sources) || sources.length === 0) return;
      this.sources = sources.filter(Boolean);
      if (this.sources.length === 0) return;

      this.activeIndex = Math.max(0, Math.min(Number(initialIndex) || 0, this.sources.length - 1));
      this.isOpen = true;
      this.backdrop?.classList.remove('hidden');
      this.drawer.classList.remove('hidden');
      this.render();
    }

    close() {
      if (!this.isOpen) return;
      this.isOpen = false;
      this.backdrop?.classList.add('hidden');
      this.drawer?.classList.add('hidden');
    }

    _getActiveSource() {
      return this.sources[this.activeIndex] || null;
    }

    _getChunksForSource(src) {
      if (!src) return [];
      if (Array.isArray(src.chunks) && src.chunks.length > 0) {
        return src.chunks.map(c => String(c || '').trim()).filter(Boolean);
      }
      const snippet = String(src.snippet || '').trim();
      return snippet ? [snippet] : [];
    }

    _getActivePlainText() {
      const chunks = this._getChunksForSource(this._getActiveSource());
      return chunks.join('\n\n---\n\n');
    }

    _extractQueryTerms(query) {
      const q = String(query || '').trim();
      if (!q) return [];

      const terms = new Set();

      // 英文／程式碼識別字（長度 >= 3）
      const enStop = new Set(['the', 'and', 'for', 'with', 'that', 'this', 'from', 'what', 'how', 'why', 'are', 'was', 'were', 'can', 'you', 'please']);
      const enMatches = q.match(/[A-Za-z0-9_.-]{3,}/g) || [];
      enMatches.forEach((word) => {
        if (!enStop.has(word.toLowerCase())) {
          terms.add(word);
        }
      });

      // 中日文切詞：以常見助詞與停用詞切開後保留 2~8 字詞組
      const cjkSegments = q
        .replace(/[^\u4e00-\u9fff\u3040-\u30ff]+/g, ' ')
        .split(/\s+/)
        .filter(Boolean);
      const stopSplitRe = /(?:請問|幫我|可以|一下|這個|那個|什麼|怎麼|如何|為什麼|哪些|關於|裡面|是否|以及|或是|或者|但是|因為|所以|的|了|嗎|呢|吧|啊|喔|是|在|有|和|與|跟|這|那|把|被|給|對|從|到|中|上|下)/g;

      cjkSegments.forEach((seg) => {
        seg.split(stopSplitRe).forEach((part) => {
          const clean = part.trim();
          if (clean.length >= 2 && clean.length <= 8) {
            terms.add(clean);
          } else if (clean.length > 8) {
            terms.add(clean.slice(0, 4));
            terms.add(clean.slice(-4));
          }
        });
      });

      return Array.from(terms)
        .sort((a, b) => b.length - a.length)
        .slice(0, 12);
    }

    _highlightHtml(rawText, query) {
      const escaped = escapeHtml(String(rawText || ''));
      const terms = this._extractQueryTerms(query);
      if (terms.length === 0) return escaped;

      const pattern = terms
        .map((t) => escapeHtml(t).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
        .filter(Boolean)
        .join('|');
      if (!pattern) return escaped;

      try {
        const re = new RegExp(`(${pattern})`, 'gi');
        return escaped.replace(re, '<mark class="citation-hl">$1</mark>');
      } catch {
        return escaped;
      }
    }

    _renderChunkCard(chunkText, chunkIndex, totalChunks, docType, query) {
      const card = document.createElement('div');
      card.className = 'citation-chunk-card';

      if (totalChunks > 1) {
        const badge = document.createElement('div');
        badge.className = 'citation-chunk-badge';
        badge.textContent = `命中片段 #${chunkIndex + 1}`;
        card.appendChild(badge);
      }

      const lines = String(chunkText || '').split(/\r?\n/);
      const linePattern = /^\s*(\d+)\s*\|\s?(.*)$/;
      const nonEmptyLines = lines.filter(l => l.trim().length > 0);
      const matchedCount = nonEmptyLines.filter(l => linePattern.test(l)).length;
      const isLineNumberedCode =
        nonEmptyLines.length > 0 &&
        (matchedCount / nonEmptyLines.length >= 0.5 || (docType === 'code' && matchedCount > 0));

      if (isLineNumberedCode) {
        const codeWrap = document.createElement('div');
        codeWrap.className = 'citation-code-content';

        lines.forEach((line) => {
          const row = document.createElement('div');
          row.className = 'citation-code-row';

          const m = line.match(linePattern);
          const lnSpan = document.createElement('span');
          lnSpan.className = 'citation-code-ln';
          const txtSpan = document.createElement('span');
          txtSpan.className = 'citation-code-txt';

          if (m) {
            lnSpan.textContent = m[1];
            txtSpan.innerHTML = this._highlightHtml(m[2], query);
          } else {
            lnSpan.textContent = '';
            txtSpan.innerHTML = this._highlightHtml(line, query);
          }

          row.appendChild(lnSpan);
          row.appendChild(txtSpan);
          codeWrap.appendChild(row);
        });

        card.appendChild(codeWrap);
      } else {
        const prose = document.createElement('div');
        prose.className = 'citation-prose-content';
        prose.innerHTML = this._highlightHtml(chunkText, query);
        card.appendChild(prose);
      }

      return card;
    }

    render() {
      const src = this._getActiveSource();
      if (!src) return;

      if (this.countBadge) {
        this.countBadge.textContent = `${this.sources.length} 筆`;
      }

      // 渲染上方來源切換分頁
      if (this.tabsList) {
        this.tabsList.innerHTML = '';
        this.sources.forEach((item, idx) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = `citation-tab-btn${idx === this.activeIndex ? ' active' : ''}`;
          btn.setAttribute('role', 'tab');
          btn.setAttribute('aria-selected', String(idx === this.activeIndex));

          const isWeb = Boolean(item.url && isSafeHttpUrl(item.url));
          const icon = isWeb
            ? '<i class="fa-solid fa-globe"></i>'
            : (item.doc_type === 'code'
              ? '<i class="fa-regular fa-file-code"></i>'
              : '<i class="fa-regular fa-file-lines"></i>');
          const label = item.title || item.filename || item.url || `來源 ${idx + 1}`;
          btn.innerHTML = `${icon}<span>${escapeHtml(label)}</span>`;
          btn.title = label;
          btn.addEventListener('click', () => {
            this.activeIndex = idx;
            this.render();
          });
          this.tabsList.appendChild(btn);

          if (idx === this.activeIndex) {
            btn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
          }
        });
      }

      const isWeb = Boolean(src.url && isSafeHttpUrl(src.url));
      const displayTitle = src.filename || src.title || src.url || '未知來源';
      const displayLoc = src.location || (isWeb ? '網頁來源' : '');

      if (this.titleEl) {
        this.titleEl.textContent = displayTitle;
      }
      if (this.locationEl) {
        this.locationEl.textContent = displayLoc;
        this.locationEl.classList.toggle('hidden', !displayLoc);
      }

      const chunks = this._getChunksForSource(src);
      const metaParts = [];
      metaParts.push(isWeb ? '聯網搜尋結果' : '本地知識庫檢索');
      if (typeof src.score === 'number' && src.score > 0) {
        metaParts.push(`相關度 RRF ${src.score.toFixed(4)}`);
      }
      if (chunks.length > 1) {
        metaParts.push(`共 ${chunks.length} 個命中片段`);
      }
      if (src.query) {
        const shortQ = String(src.query).trim();
        metaParts.push(`檢索關鍵字：「${shortQ.length > 36 ? shortQ.slice(0, 36) + '…' : shortQ}」`);
      }
      if (this.metaEl) {
        this.metaEl.textContent = metaParts.join(' · ');
      }

      // 渲染原文片段
      if (this.bodyEl) {
        this.bodyEl.innerHTML = '';
        if (chunks.length === 0) {
          const empty = document.createElement('div');
          empty.className = 'citation-empty-note';
          empty.textContent = isWeb
            ? '此網頁來源未附帶文字摘要，可點擊下方「開啟網頁」查看完整內容。'
            : '此為舊版紀錄，未保存檢索原文片段；重新提問即可檢視完整引用原文。';
          this.bodyEl.appendChild(empty);
        } else {
          chunks.forEach((chunk, idx) => {
            this.bodyEl.appendChild(
              this._renderChunkCard(chunk, idx, chunks.length, src.doc_type, src.query)
            );
          });
        }
      }

      // 頁尾按鈕狀態
      const hasContent = chunks.length > 0;
      if (this.copyBtn) this.copyBtn.disabled = !hasContent;
      if (this.quoteBtn) this.quoteBtn.disabled = !hasContent;

      if (this.openUrlBtn) {
        if (isWeb) {
          this.openUrlBtn.href = src.url;
          this.openUrlBtn.classList.remove('hidden');
        } else {
          this.openUrlBtn.removeAttribute('href');
          this.openUrlBtn.classList.add('hidden');
        }
      }
    }
  }

  // ========== 應用初始化 ==========
  document.addEventListener('DOMContentLoaded', function () {
    const live2dController = new Live2DController();
    const chatManager = new ChatManager();
    const projectManager = new ProjectManager(chatManager);
    const contextInspector = new ContextInspectorManager(chatManager);
    const artifactManager = new ArtifactManager(chatManager);
    const citationDrawer = new CitationDrawerManager(chatManager);
    const fileManager = new FileManager();
    const memoryManager = new MemoryManager();
    const uiController = new UIController();
    const researchManager = new ResearchManager();

    const searchSuggestion = new SearchSuggestionManager();
    const accordion = new AccordionManager();
    const progressManager = new ProgressManager();
    const viewManager = new ViewManager();
    const historyManager = new ResearchHistoryManager();
    const exportManager = new ExportManager();

    initExampleQueries();
    live2dController.init();

    // Live2D 動作控制
    document.querySelectorAll('#controls .control-item').forEach(item => {
      const motionName = item.dataset.motion;
      if (motionName) {
        item.addEventListener('click', () => live2dController.playMotion(motionName));
      }
    });

    // 記憶與語音控制（單一綁定）
    document.getElementById('replayAudio')?.addEventListener('click', replayLastAudio);
    document.getElementById('clearSession')?.addEventListener('click', () => chatManager.clearSession());
    document.getElementById('clearAllMemory')?.addEventListener('click', () => chatManager.clearAllMemory());
    document.getElementById('voiceInputBtn')?.addEventListener('click', () => {
      showToast('語音輸入功能還沒開發好 (´;ω;`)', 'warning');
    });

    // Live2D 點擊互動
    document.getElementById('live2d-area')?.addEventListener('click', () => {
      live2dController.playMotion('Tap');
    });

    window.app = {
      live2d: live2dController,
      chat: chatManager,
      projects: projectManager,
      contextInspector: contextInspector,
      artifacts: artifactManager,
      citationDrawer: citationDrawer,
      file: fileManager,
      memory: memoryManager,
      ui: uiController,
      research: researchManager
    };

    window.researcherManagers = {
      searchSuggestion,
      accordion,
      progressManager,
      viewManager,
      historyManager,
      exportManager
    };

    updateIntimacyDisplay();
    syncIntimacyFromServer();
    chatManager.updateBackupStats();
  });
})();

// =================== 視圖切換功能（單一來源版） ===================
(function () {
  'use strict';

  function setNavActive(viewName) {
    document.getElementById('nav-chat')?.classList.toggle('active', viewName === 'chat');
    document.getElementById('nav-research')?.classList.toggle('active', viewName === 'research');
  }

  window.switchMainView = async function (viewName) {
    if (viewName === 'chat' && window.AppState?.isResearching) {
      const ok = await showCustomConfirm({
        title: '研究進行中',
        message: '月讀醬正在進行研究中，確定要切換嗎？\n（研究會在背景繼續進行）',
        confirmText: '仍要切換'
      });
      if (!ok) return;
    }
    if (viewName === 'research' && window.AppState?.isChatting) {
      const ok = await showCustomConfirm({
        title: '等待回覆中',
        message: '正在等待月讀醬的回覆，確定要切換嗎？',
        confirmText: '仍要切換'
      });
      if (!ok) return;
    }

    const currentView = localStorage.getItem('currentView');
    if (currentView && currentView !== 'settings') {
      localStorage.setItem('previousView', currentView);
    }

    document.querySelectorAll('.view-section').forEach(section => {
      section.style.display = 'none';
      section.classList.remove('active');
      section.classList.add('hidden');
    });

    const targetView = document.getElementById(`${viewName}-view`);
    if (!targetView) return;

    targetView.style.display = 'flex';
    targetView.classList.add('active');
    targetView.classList.remove('hidden');

    setNavActive(viewName);
    localStorage.setItem('currentView', viewName);
    window._syncRenderPauseState?.();
  };

  document.addEventListener('DOMContentLoaded', function () {
    document.getElementById('settingsBtn')?.addEventListener('click', (e) => {
      e.preventDefault();
      window.switchMainView('settings');
    });

    document.getElementById('backToChatBtn')?.addEventListener('click', (e) => {
      e.preventDefault();
      const previousView = localStorage.getItem('previousView') || 'chat';
      window.switchMainView(previousView);
    });

    document.getElementById('nav-chat')?.addEventListener('click', (e) => {
      e.preventDefault();
      window.switchMainView('chat');
    });

    document.getElementById('nav-research')?.addEventListener('click', (e) => {
      e.preventDefault();
      window.switchMainView('research');
    });

    const savedView = localStorage.getItem('currentView') || 'chat';
    window.switchMainView(savedView === 'settings' ? 'chat' : savedView);
  });
})();

// =================== 設定頁面與模型快速切換器 ===================
(function () {
  'use strict';

  const SETTINGS_KEY = 'tsukuyomi_settings';

  const INFERENCE_PRESETS = {
    precise: { label: '精準嚴謹', shortLabel: '精準', temperature: 0.15, topP: 0.70 },
    balanced: { label: '平衡日常', shortLabel: '平衡', temperature: 0.35, topP: 0.85 },
    creative: { label: '創意發想', shortLabel: '創意', temperature: 0.80, topP: 0.95 },
    deterministic: { label: '極致確定', shortLabel: '確定', temperature: 0.00, topP: 0.50 }
  };

  function clampSampling(value, min, max, fallback) {
    const num = Number(value);
    if (!Number.isFinite(num)) return fallback;
    return Math.round(Math.max(min, Math.min(max, num)) * 100) / 100;
  }

  function detectInferencePreset(temperature, topP) {
    for (const [key, preset] of Object.entries(INFERENCE_PRESETS)) {
      if (
        Math.abs(preset.temperature - temperature) < 0.005 &&
        Math.abs(preset.topP - topP) < 0.005
      ) {
        return key;
      }
    }
    return 'custom';
  }

  function getPresetDisplayLabel(presetKey) {
    return INFERENCE_PRESETS[presetKey]?.label || '自訂';
  }

  function getPresetShortLabel(presetKey) {
    return INFERENCE_PRESETS[presetKey]?.shortLabel || '自訂';
  }

  function syncInferenceParamsUI(temperature, topP) {
    const temp = clampSampling(temperature, 0.0, 1.5, 0.35);
    const tp = clampSampling(topP, 0.1, 1.0, 0.85);
    const presetKey = detectInferencePreset(temp, tp);
    const presetLabel = getPresetDisplayLabel(presetKey);
    const shortLabel = getPresetShortLabel(presetKey);
    const tempStr = temp.toFixed(2);
    const topPStr = tp.toFixed(2);

    window.__tsukuyomiInferenceParams = {
      temperature: temp,
      topP: tp,
      preset: presetKey
    };

    // 同步聊天右上角工具列與彈出面板
    const chatTempSlider = document.getElementById('chatTempSlider');
    const chatTempValue = document.getElementById('chatTempValue');
    const chatTopPSlider = document.getElementById('chatTopPSlider');
    const chatTopPValue = document.getElementById('chatTopPValue');
    const chatPresetBadge = document.getElementById('chatPresetBadge');
    const shortLabelEl = document.getElementById('inferencePresetShortLabel');
    const paramsBtn = document.getElementById('inferenceParamsBtn');
    const customDot = document.getElementById('inferenceCustomDot');

    if (chatTempSlider) chatTempSlider.value = tempStr;
    if (chatTempValue) chatTempValue.textContent = tempStr;
    if (chatTopPSlider) chatTopPSlider.value = topPStr;
    if (chatTopPValue) chatTopPValue.textContent = topPStr;
    if (chatPresetBadge) chatPresetBadge.textContent = presetLabel;
    if (shortLabelEl) shortLabelEl.textContent = shortLabel;

    document.querySelectorAll('#chatInferencePresets .inference-preset-card').forEach((card) => {
      card.classList.toggle('active', card.dataset.preset === presetKey);
    });

    const isNonDefault = presetKey !== 'balanced';
    paramsBtn?.classList.toggle('is-custom-active', isNonDefault);
    customDot?.classList.toggle('hidden', !isNonDefault);
    if (paramsBtn) {
      paramsBtn.title = `推論參數：${presetLabel} (T=${tempStr} · Top-P=${topPStr})`;
    }

    // 同步設定頁滑桿與預設檔膠囊
    const settingsTempSlider = document.getElementById('temperature-input');
    const settingsTempValue = document.getElementById('temperature-value');
    const settingsTopPSlider = document.getElementById('top-p-input');
    const settingsTopPValue = document.getElementById('top-p-value');
    const settingsPresetBadge = document.getElementById('settingsPresetBadge');

    if (settingsTempSlider) settingsTempSlider.value = tempStr;
    if (settingsTempValue) settingsTempValue.textContent = tempStr;
    if (settingsTopPSlider) settingsTopPSlider.value = topPStr;
    if (settingsTopPValue) settingsTopPValue.textContent = topPStr;
    if (settingsPresetBadge) settingsPresetBadge.textContent = presetLabel;

    document.querySelectorAll('#settingsInferencePresets .settings-preset-chip').forEach((chip) => {
      chip.classList.toggle('active', chip.dataset.preset === presetKey);
    });

    return { temperature: temp, topP: tp, preset: presetKey, label: presetLabel };
  }

  const defaultSettings = {
    theme: 'dark',
    fontSize: 16,
    tavilyApiKey: '',
    smartLLM: DEFAULT_RESEARCH_MODEL,
    smallLLM: DEFAULT_CHAT_MODEL,
    memoryLLM: DEFAULT_MEMORY_MODEL,
    maxTokens: DEFAULT_MAX_TOKENS,
    maxMemory: DEFAULT_MAX_MEMORY,
    maxFactsPerUser: DEFAULT_MAX_FACTS,
    autoGenerateTitle: true,
    temperature: 0.35,
    topP: 0.85,
    inferencePreset: 'balanced'
  };

  async function loadSettings(syncVision = true) {
    try {
      const response = await fetch('/api/settings', {
        method: 'GET',
        headers: { 'Content-Type': 'application/json' }
      });

      if (response.ok) {
        const serverSettings = await response.json();
        if (serverSettings && typeof serverSettings === 'object') {
          const temp = clampSampling(serverSettings.temperature, 0.0, 1.5, 0.35);
          const tp = clampSampling(serverSettings.topP, 0.1, 1.0, 0.85);
          const validSettings = {
            theme: serverSettings.theme || 'dark',
            fontSize: Number(serverSettings.fontSize) || 16,
            tavilyApiKey: serverSettings.tavilyApiKey || '',
            smartLLM: serverSettings.smartLLM || DEFAULT_RESEARCH_MODEL,
            smallLLM: serverSettings.smallLLM || DEFAULT_CHAT_MODEL,
            memoryLLM: serverSettings.memoryLLM || DEFAULT_MEMORY_MODEL,
            maxTokens: Number(serverSettings.maxTokens) || DEFAULT_MAX_TOKENS,
            maxMemory: Number(serverSettings.maxMemory) || DEFAULT_MAX_MEMORY,
            maxFactsPerUser: Number(serverSettings.maxFactsPerUser) || DEFAULT_MAX_FACTS,
            autoGenerateTitle:
              typeof serverSettings.autoGenerateTitle === 'boolean'
                ? serverSettings.autoGenerateTitle
                : true,
            temperature: temp,
            topP: tp,
            inferencePreset: detectInferencePreset(temp, tp)
          };
          window.__tsukuyomiAutoTitleEnabled = validSettings.autoGenerateTitle;
          syncInferenceParamsUI(validSettings.temperature, validSettings.topP);
          localStorage.setItem(SETTINGS_KEY, JSON.stringify(validSettings));
          if (syncVision) {
            updateVisionCapability(
              validSettings.smallLLM,
              typeof serverSettings.visionSupported === 'boolean' ? serverSettings.visionSupported : null
            );
            updateThinkingCapability(
              validSettings.smallLLM,
              typeof serverSettings.thinkingSupported === 'boolean' ? serverSettings.thinkingSupported : null
            );
          }
          return validSettings;
        }
      }
    } catch (e) {
      console.warn('從伺服器載入設定失敗，嘗試讀取本地快取:', e);
    }

    try {
      const saved = localStorage.getItem(SETTINGS_KEY);
      if (saved) {
        const parsed = { ...defaultSettings, ...JSON.parse(saved) };
        parsed.temperature = clampSampling(parsed.temperature, 0.0, 1.5, 0.35);
        parsed.topP = clampSampling(parsed.topP, 0.1, 1.0, 0.85);
        parsed.inferencePreset = detectInferencePreset(parsed.temperature, parsed.topP);
        window.__tsukuyomiAutoTitleEnabled = parsed.autoGenerateTitle !== false;
        syncInferenceParamsUI(parsed.temperature, parsed.topP);
        if (syncVision) {
          updateVisionCapability(parsed.smallLLM);
          updateThinkingCapability(parsed.smallLLM);
        }
        return parsed;
      }
    } catch (e) {
      console.warn('localStorage 解析失敗:', e);
    }
    window.__tsukuyomiAutoTitleEnabled = defaultSettings.autoGenerateTitle;
    syncInferenceParamsUI(defaultSettings.temperature, defaultSettings.topP);
    if (syncVision) {
      updateVisionCapability(defaultSettings.smallLLM);
      updateThinkingCapability(defaultSettings.smallLLM);
    }
    return { ...defaultSettings };
  }

  async function saveSettings(settings) {
    if (!settings || typeof settings !== 'object') return false;
    settings.temperature = clampSampling(settings.temperature, 0.0, 1.5, 0.35);
    settings.topP = clampSampling(settings.topP, 0.1, 1.0, 0.85);
    settings.inferencePreset = detectInferencePreset(settings.temperature, settings.topP);
    window.__tsukuyomiAutoTitleEnabled = settings.autoGenerateTitle !== false;
    syncInferenceParamsUI(settings.temperature, settings.topP);
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
    } catch (e) {
      console.warn('localStorage 儲存失敗:', e);
    }

    try {
      const res = await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ settings })
      });
      if (res.ok) {
        const data = await res.json().catch(() => ({}));
        updateVisionCapability(
          settings.smallLLM,
          typeof data.visionSupported === 'boolean' ? data.visionSupported : null
        );
        updateThinkingCapability(
          settings.smallLLM,
          typeof data.thinkingSupported === 'boolean' ? data.thinkingSupported : null
        );
        window.app?.contextInspector?.scheduleRefresh?.(50);
      }
      return res.ok;
    } catch (err) {
      console.warn('伺服器同步設定失敗（已儲存於本地）:', err);
      return true;
    }
  }

  function applyTheme(theme) {
    document.body.classList.toggle('light-theme', theme === 'light');
  }

  function applyFontSize(size) {
    const fontSize = parseInt(size, 10) || 16;
    document.documentElement.style.setProperty('--chat-font-size', `${fontSize}px`);
  }

  async function initSettingsPage() {
    const settings = await loadSettings();

    applyTheme(settings.theme);
    applyFontSize(settings.fontSize);
    updateChatModelBadge(settings.smallLLM || DEFAULT_CHAT_MODEL, false);
    syncInferenceParamsUI(settings.temperature, settings.topP);

    const themeSelect = document.getElementById('theme-select');
    if (themeSelect) {
      themeSelect.value = settings.theme;
      themeSelect.addEventListener('change', (e) => {
        settings.theme = e.target.value;
        applyTheme(settings.theme);
        saveSettings(settings);
        showToast('主題已更新', 'success');
      });
    }

    const fontSizeSlider = document.getElementById('font-size-slider');
    const fontSizeValue = document.getElementById('font-size-value');
    if (fontSizeSlider && fontSizeValue) {
      fontSizeSlider.value = settings.fontSize;
      fontSizeValue.textContent = `${settings.fontSize}px`;

      fontSizeSlider.addEventListener('input', (e) => {
        const size = parseInt(e.target.value, 10);
        fontSizeValue.textContent = `${size}px`;
        applyFontSize(size);
      });

      fontSizeSlider.addEventListener('change', (e) => {
        settings.fontSize = parseInt(e.target.value, 10);
        saveSettings(settings);
      });
    }

    const autoTitleToggle = document.getElementById('auto-title-toggle');
    if (autoTitleToggle) {
      autoTitleToggle.checked = settings.autoGenerateTitle !== false;
      autoTitleToggle.addEventListener('change', (e) => {
        settings.autoGenerateTitle = Boolean(e.target.checked);
        window.__tsukuyomiAutoTitleEnabled = settings.autoGenerateTitle;
        saveSettings(settings);
        showToast(
          settings.autoGenerateTitle
            ? '已開啟自動生成聊天室標題'
            : '已關閉自動生成聊天室標題（仍可從 ⋯ 選單手動命名）',
          'success',
          2400
        );
      });
    }

    // 進階推論參數預設檔與滑桿（聊天工具列 + 設定頁雙向即時同步）
    const applySamplingAndSave = (nextTemp, nextTopP, toastLabel = null) => {
      const synced = syncInferenceParamsUI(nextTemp, nextTopP);
      settings.temperature = synced.temperature;
      settings.topP = synced.topP;
      settings.inferencePreset = synced.preset;
      saveSettings(settings);
      if (toastLabel) {
        showToast(toastLabel, 'info', 2000);
      }
    };

    const bindPresetTrigger = (selector) => {
      document.querySelectorAll(selector).forEach((btn) => {
        btn.addEventListener('click', () => {
          const presetKey = btn.dataset.preset;
          const preset = INFERENCE_PRESETS[presetKey];
          if (!preset) return;
          applySamplingAndSave(
            preset.temperature,
            preset.topP,
            `推論參數已切換為「${preset.label}」(T=${preset.temperature.toFixed(2)}, P=${preset.topP.toFixed(2)})`
          );
        });
      });
    };

    bindPresetTrigger('#chatInferencePresets .inference-preset-card');
    bindPresetTrigger('#settingsInferencePresets .settings-preset-chip');

    const chatTempSlider = document.getElementById('chatTempSlider');
    const chatTopPSlider = document.getElementById('chatTopPSlider');
    const settingsTempSlider = document.getElementById('temperature-input');
    const settingsTopPSlider = document.getElementById('top-p-input');

    const bindTempSlider = (slider) => {
      if (!slider) return;
      slider.addEventListener('input', (e) => {
        syncInferenceParamsUI(e.target.value, settings.topP);
      });
      slider.addEventListener('change', (e) => {
        applySamplingAndSave(e.target.value, settings.topP);
      });
    };

    const bindTopPSlider = (slider) => {
      if (!slider) return;
      slider.addEventListener('input', (e) => {
        syncInferenceParamsUI(settings.temperature, e.target.value);
      });
      slider.addEventListener('change', (e) => {
        applySamplingAndSave(settings.temperature, e.target.value);
      });
    };

    bindTempSlider(chatTempSlider);
    bindTempSlider(settingsTempSlider);
    bindTopPSlider(chatTopPSlider);
    bindTopPSlider(settingsTopPSlider);

    document.getElementById('chatInferenceResetBtn')?.addEventListener('click', () => {
      const def = INFERENCE_PRESETS.balanced;
      applySamplingAndSave(def.temperature, def.topP, '已重設為預設參數「平衡日常」');
    });

    // 聊天區推論參數彈出面板開關
    const inferenceParamsBtn = document.getElementById('inferenceParamsBtn');
    const inferenceParamsPopover = document.getElementById('inferenceParamsPopover');
    if (inferenceParamsBtn && inferenceParamsPopover) {
      const closeInferencePopover = () => {
        inferenceParamsPopover.classList.add('hidden');
        inferenceParamsBtn.setAttribute('aria-expanded', 'false');
      };
      FloatingMenuManager.register('inferenceParams', closeInferencePopover);

      inferenceParamsBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const willOpen = inferenceParamsPopover.classList.contains('hidden');
        if (willOpen) {
          FloatingMenuManager.closeAll('inferenceParams');
        }
        inferenceParamsPopover.classList.toggle('hidden', !willOpen);
        inferenceParamsBtn.setAttribute('aria-expanded', String(willOpen));
      });

      inferenceParamsPopover.addEventListener('click', (e) => e.stopPropagation());

      document.addEventListener('click', (e) => {
        if (!inferenceParamsPopover.classList.contains('hidden')) {
          if (!inferenceParamsPopover.contains(e.target) && !inferenceParamsBtn.contains(e.target)) {
            closeInferencePopover();
          }
        }
      });

      document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !inferenceParamsPopover.classList.contains('hidden')) {
          closeInferencePopover();
        }
      });
    }

    const tavilyApiInput = document.getElementById('tavily-api-input');
    if (tavilyApiInput) {
      tavilyApiInput.value = settings.tavilyApiKey;
      tavilyApiInput.addEventListener('blur', (e) => {
        settings.tavilyApiKey = e.target.value.trim();
      });
    }

    const toggleTavilyBtn = document.getElementById('toggle-tavily');
    if (toggleTavilyBtn && tavilyApiInput) {
      toggleTavilyBtn.addEventListener('click', () => {
        const isPassword = tavilyApiInput.type === 'password';
        tavilyApiInput.type = isPassword ? 'text' : 'password';
        toggleTavilyBtn.innerHTML = isPassword
          ? '<i class="fa fa-eye-slash"></i>'
          : '<i class="fa fa-eye"></i>';
      });
    }

    const smartLLMInput = document.getElementById('smart-llm-input');
    if (smartLLMInput) {
      smartLLMInput.value = settings.smartLLM;
      smartLLMInput.addEventListener('blur', (e) => {
        settings.smartLLM = e.target.value.trim();
      });
    }

    const smallLLMInput = document.getElementById('small-llm-input');
    if (smallLLMInput) {
      smallLLMInput.value = settings.smallLLM;
      smallLLMInput.addEventListener('blur', (e) => {
        settings.smallLLM = e.target.value.trim();
      });
    }

    const memoryLLMInput = document.getElementById('memory-llm-input');
    if (memoryLLMInput) {
      memoryLLMInput.value = settings.memoryLLM || DEFAULT_MEMORY_MODEL;
      memoryLLMInput.addEventListener('blur', (e) => {
        settings.memoryLLM = e.target.value.trim() || DEFAULT_MEMORY_MODEL;
      });
    }

    const maxTokensSlider = document.getElementById('max-tokens-input');
    const maxTokensValue = document.getElementById('max-tokens-value');
    if (maxTokensSlider && maxTokensValue) {
      maxTokensSlider.value = settings.maxTokens || DEFAULT_MAX_TOKENS;
      maxTokensValue.textContent = `${maxTokensSlider.value}`;
      maxTokensSlider.addEventListener('input', (e) => {
        maxTokensValue.textContent = `${e.target.value}`;
      });
      maxTokensSlider.addEventListener('change', (e) => {
        settings.maxTokens = parseInt(e.target.value, 10) || DEFAULT_MAX_TOKENS;
      });
    }

    const maxMemorySlider = document.getElementById('max-memory-input');
    const maxMemoryValue = document.getElementById('max-memory-value');
    if (maxMemorySlider && maxMemoryValue) {
      maxMemorySlider.value = settings.maxMemory || DEFAULT_MAX_MEMORY;
      maxMemoryValue.textContent = `${maxMemorySlider.value} 輪`;
      maxMemorySlider.addEventListener('input', (e) => {
        maxMemoryValue.textContent = `${e.target.value} 輪`;
      });
      maxMemorySlider.addEventListener('change', (e) => {
        settings.maxMemory = parseInt(e.target.value, 10) || DEFAULT_MAX_MEMORY;
      });
    }

    const maxFactsSlider = document.getElementById('max-facts-input');
    const maxFactsValue = document.getElementById('max-facts-value');
    if (maxFactsSlider && maxFactsValue) {
      maxFactsSlider.value = settings.maxFactsPerUser || DEFAULT_MAX_FACTS;
      maxFactsValue.textContent = `${maxFactsSlider.value} 條`;
      maxFactsSlider.addEventListener('input', (e) => {
        maxFactsValue.textContent = `${e.target.value} 條`;
      });
      maxFactsSlider.addEventListener('change', (e) => {
        settings.maxFactsPerUser = parseInt(e.target.value, 10) || DEFAULT_MAX_FACTS;
      });
    }

    const saveSettingsBtn = document.getElementById('save-settings-btn');
    if (saveSettingsBtn) {
      saveSettingsBtn.addEventListener('click', async () => {
        if (tavilyApiInput) settings.tavilyApiKey = tavilyApiInput.value.trim();
        if (smartLLMInput) settings.smartLLM = smartLLMInput.value.trim() || DEFAULT_RESEARCH_MODEL;
        if (smallLLMInput) settings.smallLLM = smallLLMInput.value.trim() || DEFAULT_CHAT_MODEL;
        if (memoryLLMInput) settings.memoryLLM = memoryLLMInput.value.trim() || DEFAULT_MEMORY_MODEL;
        if (maxTokensSlider) settings.maxTokens = parseInt(maxTokensSlider.value, 10) || DEFAULT_MAX_TOKENS;
        if (maxMemorySlider) settings.maxMemory = parseInt(maxMemorySlider.value, 10) || DEFAULT_MAX_MEMORY;
        if (maxFactsSlider) settings.maxFactsPerUser = parseInt(maxFactsSlider.value, 10) || DEFAULT_MAX_FACTS;
        if (autoTitleToggle) settings.autoGenerateTitle = Boolean(autoTitleToggle.checked);
        if (settingsTempSlider) settings.temperature = clampSampling(settingsTempSlider.value, 0.0, 1.5, 0.35);
        if (settingsTopPSlider) settings.topP = clampSampling(settingsTopPSlider.value, 0.1, 1.0, 0.85);
        settings.inferencePreset = detectInferencePreset(settings.temperature, settings.topP);

        updateChatModelBadge(settings.smallLLM);
        const ok = await saveSettings(settings);
        showToast(ok ? '設定已儲存' : '儲存失敗，請稍後再試', ok ? 'success' : 'error');
      });
    }

    const testApiBtn = document.getElementById('test-api-btn');
    if (testApiBtn) {
      testApiBtn.addEventListener('click', async () => {
        const apiKey = tavilyApiInput ? tavilyApiInput.value.trim() : settings.tavilyApiKey;
        if (!apiKey) {
          showToast('請先輸入 Tavily API Key', 'warning');
          return;
        }

        testApiBtn.disabled = true;
        testApiBtn.innerHTML = '<i class="fa fa-spinner fa-spin"></i> 驗證中...';

        try {
          const response = await fetch('/api/settings/test-api', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ apiKey })
          });
          const result = await response.json();
          showToast(result.message || (result.success ? 'API Key 驗證成功' : '驗證失敗'), result.success ? 'success' : 'warning');
        } catch (e) {
          showToast(`驗證失敗: ${e.message}`, 'error');
        } finally {
          testApiBtn.disabled = false;
          testApiBtn.innerHTML = '<i class="fa fa-vial"></i> 測試 API';
        }
      });
    }
  }

  function setupQuickModelSwitcher() {
    const selectorBtn = document.getElementById('modelSelectorBtn') || document.querySelector('.chat-model-badge');
    const dropdownMenu = document.getElementById('modelDropdownMenu');
    const optionsList = document.getElementById('modelOptionsList');
    const manageShortcutBtn = document.getElementById('quickManageModelsBtn');

    if (!selectorBtn || !dropdownMenu || selectorBtn.dataset.bound === 'true') return;
    selectorBtn.dataset.bound = 'true';

    const closeModelDropdown = () => {
      dropdownMenu.classList.add('hidden');
      selectorBtn.classList.remove('active');
      window._collapseQuickResidentModels?.();
    };
    FloatingMenuManager.register('modelDropdown', closeModelDropdown);

    async function selectNewModel(newModelName) {
      if (!newModelName) return;
      updateChatModelBadge(newModelName);
      closeModelDropdown();

      const smallInput = document.getElementById('small-llm-input');
      if (smallInput) smallInput.value = newModelName;

      const settings = await loadSettings(false);
      settings.smallLLM = newModelName;
      await saveSettings(settings);

      showToast(`聊天模型已切換為：${newModelName}`, 'success', 2500);
    }

    function renderQuickModelOptions(catalog) {
      if (!optionsList || !catalog || !Array.isArray(catalog.families)) return;

      const nameMap = window._modelDisplayNameMap || {};
      const downloadedModels = [];
      const seen = new Set();
      for (const fam of catalog.families) {
        for (const m of (fam.models || [])) {
          if (m.name) {
            if (m.repo_id) {
              nameMap[m.repo_id] = m.name;
              nameMap[m.repo_id.toLowerCase()] = m.name;
            }
            if (m.resolved_repo_id) {
              nameMap[m.resolved_repo_id] = m.name;
              nameMap[m.resolved_repo_id.toLowerCase()] = m.name;
            }
          }
          if (!m.downloaded) continue;
          if (m.recommended_role === 'embedding') continue;
          if (seen.has(m.repo_id)) continue;
          seen.add(m.repo_id);
          downloadedModels.push(m);
        }
      }
      window._modelDisplayNameMap = nameMap;

      const currentModelFull =
        document.getElementById('current-model-name')?.title ||
        document.getElementById('small-llm-input')?.value?.trim() ||
        '';

      optionsList.innerHTML = '';

      if (downloadedModels.length === 0) {
        const emptyLi = document.createElement('li');
        emptyLi.className = 'model-option-empty';
        emptyLi.innerHTML = `
          <span>本機尚未快取任何對話模型</span>
          <small>點擊右上角「管理」下載模型</small>
        `;
        optionsList.appendChild(emptyLi);
        return;
      }

      downloadedModels.forEach(m => {
        const li = document.createElement('li');
        const isSelected =
          m.repo_id === currentModelFull ||
          m.resolved_repo_id === currentModelFull;
        li.className = 'model-option' + (isSelected ? ' selected' : '');
        li.dataset.model = m.repo_id;

        const pills = (m.badges || [])
          .filter(b => b.variant === 'vision' || b.variant === 'thinking')
          .map(b => `<span class="model-vision-pill ${b.variant === 'thinking' ? 'is-thinking' : ''}">${escapeHtml(b.label)}</span>`)
          .join('');

        const descText = m.description || m.resolved_repo_id || m.repo_id;

        li.innerHTML = `
          <div class="model-option-info">
            <span class="model-option-title">${escapeHtml(m.name)} ${pills}</span>
            <span class="model-option-desc">${escapeHtml(descText)}</span>
          </div>
          <i class="fa-solid fa-check model-check-icon"></i>
        `;

        li.addEventListener('click', (e) => {
          e.stopPropagation();
          selectNewModel(m.repo_id);
        });
        optionsList.appendChild(li);
      });
    }

    async function refreshQuickModelList() {
      try {
        const res = await fetch('/api/models/catalog');
        if (!res.ok) return;
        const data = await res.json();
        renderQuickModelOptions(data);
        window.refreshRuntimeMemory?.();
      } catch (e) {
        console.debug('[QuickModel] 同步本機模型清單失敗，保留現有選項:', e);
      }
    }

    window.refreshQuickModelSwitcher = refreshQuickModelList;

    selectorBtn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const willOpen = dropdownMenu.classList.contains('hidden');
      if (willOpen) {
        FloatingMenuManager.closeAll('modelDropdown');
      }
      dropdownMenu.classList.toggle('hidden', !willOpen);
      selectorBtn.classList.toggle('active', willOpen);
      if (willOpen) {
        refreshQuickModelList();
        window.refreshRuntimeMemory?.();
      }
    });

    manageShortcutBtn?.addEventListener('click', async (e) => {
      e.stopPropagation();
      closeModelDropdown();
      await window.switchMainView?.('settings');
      window.openModelManagerSubpage?.();
    });

    document.addEventListener('click', (e) => {
      if (!e.target.closest('.chat-model-badge-wrapper')) {
        closeModelDropdown();
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !dropdownMenu.classList.contains('hidden')) {
        closeModelDropdown();
      }
    });

    // 保留靜態 HTML 選項在初次載入完成前的可點擊性
    document.querySelectorAll('.model-option').forEach(option => {
      option.addEventListener('click', (e) => {
        e.stopPropagation();
        selectNewModel(option.dataset.model);
      });
    });

    refreshQuickModelList();
  }

  // =================== 次級選單：管理本機模型 ===================
  function initModelManagerSubpage() {
    const mainPanel = document.getElementById('settings-main-panel');
    const modelsPanel = document.getElementById('settings-models-panel');
    const openBtn = document.getElementById('openModelManagerBtn');
    const backBtn = document.getElementById('backFromModelsBtn');
    const refreshBtn = document.getElementById('refreshModelsBtn');
    const titleEl = document.getElementById('modelsSubpageTitle');
    const totalCacheEl = document.getElementById('modelsTotalCacheSize');
    const entryDescEl = document.getElementById('modelManagerEntryDesc');

    const familiesView = document.getElementById('modelFamiliesView');
    const familiesList = document.getElementById('modelFamiliesList');
    const variantsView = document.getElementById('modelVariantsView');
    const familyDetailHeader = document.getElementById('modelFamilyDetailHeader');
    const variantsList = document.getElementById('modelVariantsList');

    const customInput = document.getElementById('customModelRepoInput');
    const customDownloadBtn = document.getElementById('downloadCustomModelBtn');

    if (!mainPanel || !modelsPanel || !openBtn) return;

    let catalogData = { families: [], total_cache_bytes: 0 };
    let currentFamilyId = null;
    const activePollers = new Map(); // repo_id -> true

    const BADGE_ICONS = {
      thinking: 'fa-solid fa-lightbulb',
      vision: 'fa-solid fa-eye',
      recommended: 'fa-solid fa-circle-check',
      best: 'fa-solid fa-crown',
      new: 'fa-solid fa-wand-magic-sparkles',
      fast: 'fa-solid fa-bolt'
    };

    const ROLE_LABELS = {
      chat: '目前聊天',
      research: '目前研究',
      memory: '目前記憶',
      embedding: '向量嵌入'
    };

    function formatBytes(bytes) {
      const b = Number(bytes) || 0;
      if (b <= 0) return '0 B';
      const units = ['B', 'KB', 'MB', 'GB', 'TB'];
      const exp = Math.min(units.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
      const val = b / Math.pow(1024, exp);
      return `${val >= 100 ? val.toFixed(0) : val.toFixed(exp >= 3 ? 2 : 1)} ${units[exp]}`;
    }

    function renderBadgesHtml(badges) {
      if (!Array.isArray(badges) || badges.length === 0) return '';
      return `<div class="model-badges-row">${badges.map(b => {
        const variant = escapeHtml(b.variant || 'fast');
        const icon = BADGE_ICONS[b.variant] || 'fa-solid fa-tag';
        return `<span class="model-pill pill-${variant}"><i class="${icon}"></i> ${escapeHtml(b.label)}</span>`;
      }).join('')}</div>`;
    }

    function openSubpage() {
      currentFamilyId = null;
      mainPanel.classList.add('hidden');
      modelsPanel.classList.remove('hidden');
      showFamiliesLevel();
      fetchCatalog();
      window.refreshRuntimeMemory?.();
    }

    function closeSubpage() {
      currentFamilyId = null;
      modelsPanel.classList.add('hidden');
      mainPanel.classList.remove('hidden');
    }

    function showFamiliesLevel() {
      currentFamilyId = null;
      if (titleEl) titleEl.textContent = '管理模型';
      variantsView?.classList.add('hidden');
      familiesView?.classList.remove('hidden');
      renderFamilies();
    }

    function showFamilyVariants(familyId) {
      const fam = catalogData.families.find(f => f.id === familyId);
      if (!fam) {
        showFamiliesLevel();
        return;
      }
      currentFamilyId = familyId;
      if (titleEl) titleEl.textContent = fam.name;
      familiesView?.classList.add('hidden');
      variantsView?.classList.remove('hidden');
      renderVariants(fam);
    }

    async function fetchCatalog(silent = false) {
      if (!silent && refreshBtn) {
        refreshBtn.classList.add('is-spinning');
      }
      try {
        const res = await fetch('/api/models/catalog');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        catalogData = await res.json();

        if (totalCacheEl) {
          totalCacheEl.textContent = formatBytes(catalogData.total_cache_bytes);
        }
        const totalDownloaded = (catalogData.families || []).reduce(
          (sum, f) => sum + (Number(f.downloaded_count) || 0), 0
        );
        if (entryDescEl) {
          entryDescEl.textContent = totalDownloaded > 0
            ? `本機已快取 ${totalDownloaded} 個模型（共 ${formatBytes(catalogData.total_cache_bytes)}）`
            : '下載新模型、檢視快取空間或刪除不需要的模型';
        }

        // 若有背景進行中的下載任務，自動恢復輪詢
        Object.entries(catalogData.active_downloads || {}).forEach(([repoId, info]) => {
          if (info?.job_id && !activePollers.has(repoId)) {
            pollDownloadJob(info.job_id, repoId);
          }
        });

        if (currentFamilyId) {
          showFamilyVariants(currentFamilyId);
        } else {
          renderFamilies();
        }
        window.refreshQuickModelSwitcher?.();
      } catch (e) {
        console.error('[ModelManager] 載入模型清單失敗:', e);
        if (!silent) showToast('無法取得本機模型清單', 'error');
      } finally {
        refreshBtn?.classList.remove('is-spinning');
      }
    }

    function renderFamilies() {
      if (!familiesList) return;
      familiesList.innerHTML = '';

      (catalogData.families || []).forEach(fam => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'model-family-card';

        const countText = fam.downloaded_count > 0
          ? `${fam.total_models} 個版本 (${fam.downloaded_count} 已下載)`
          : `${fam.total_models} 個版本`;

        const checkHtml = fam.downloaded_count > 0
          ? '<span class="model-downloaded-check" title="已有已下載版本"><i class="fa-solid fa-check"></i></span>'
          : '';

        card.innerHTML = `
          <div class="model-family-main">
            <div class="model-family-top">
              <div class="model-family-title-wrap">
                <i class="${escapeHtml(fam.icon || 'fa-solid fa-cube')} model-family-icon"></i>
                <span class="model-family-name">${escapeHtml(fam.name)}</span>
              </div>
              ${checkHtml}
            </div>
            <p class="model-family-desc">${escapeHtml(fam.description || '')}</p>
            <div class="model-family-count">${escapeHtml(countText)}</div>
            ${renderBadgesHtml(fam.badges)}
          </div>
          <i class="fa-solid fa-chevron-right model-family-chevron"></i>
        `;

        card.addEventListener('click', () => showFamilyVariants(fam.id));
        familiesList.appendChild(card);
      });
    }

    function renderVariants(fam) {
      if (!variantsList) return;
      if (familyDetailHeader) {
        familyDetailHeader.innerHTML = `
          <p class="model-family-desc">${escapeHtml(fam.description || '')}</p>
          ${renderBadgesHtml(fam.badges)}
        `;
      }

      variantsList.innerHTML = '';
      (fam.models || []).forEach(m => {
        const card = document.createElement('div');
        card.className = 'model-variant-card' + (m.downloaded ? ' is-downloaded' : '');
        card.dataset.repoId = m.repo_id;

        const sizeLabel = m.downloaded
          ? `已下載 · ${formatBytes(m.size_bytes)}`
          : (m.est_size ? `預估 ${m.est_size}` : '未下載');

        const roleTagsHtml = (m.in_use_as || []).length > 0
          ? `<div class="model-role-tags">${m.in_use_as.map(r => `<span class="model-role-tag">${escapeHtml(ROLE_LABELS[r] || r)}</span>`).join('')}</div>`
          : '';

        const progressHtml = m.downloading
          ? `<div class="model-download-progress">
               <div class="model-progress-track"><div class="model-progress-fill" style="width:${Number(m.download_progress) || 0}%"></div></div>
               <span class="model-progress-text">下載中 ${Number(m.download_progress) || 0}%...</span>
             </div>`
          : '';

        const isEmbedding = m.recommended_role === 'embedding';
        const isInUse = (m.in_use_as || []).some(r => r === 'chat' || r === 'memory');

        card.innerHTML = `
          <div class="model-variant-header">
            <div>
              <div class="model-variant-name">
                ${escapeHtml(m.name)}
                ${m.downloaded ? '<span class="model-downloaded-check small"><i class="fa-solid fa-check"></i></span>' : ''}
              </div>
              <div class="model-variant-repo">${escapeHtml(m.resolved_repo_id || m.repo_id)}</div>
            </div>
            <span class="model-variant-size">${escapeHtml(sizeLabel)}</span>
          </div>
          ${m.description ? `<p class="model-variant-desc">${escapeHtml(m.description)}</p>` : ''}
          ${renderBadgesHtml(m.badges)}
          ${roleTagsHtml}
          ${progressHtml}
          <div class="model-variant-actions"></div>
        `;

        const actionsEl = card.querySelector('.model-variant-actions');
        if (m.downloading) {
          const busyBtn = document.createElement('button');
          busyBtn.type = 'button';
          busyBtn.className = 'model-act-btn downloading';
          busyBtn.disabled = true;
          busyBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> 背景下載中...';
          actionsEl.appendChild(busyBtn);
        } else if (!m.downloaded) {
          const dlBtn = document.createElement('button');
          dlBtn.type = 'button';
          dlBtn.className = 'model-act-btn primary';
          dlBtn.innerHTML = '<i class="fa-solid fa-download"></i> 下載模型';
          dlBtn.addEventListener('click', () => startDownload(m.repo_id));
          actionsEl.appendChild(dlBtn);
        } else {
          if (!isEmbedding) {
            const useChatBtn = document.createElement('button');
            useChatBtn.type = 'button';
            useChatBtn.className = 'model-act-btn secondary';
            useChatBtn.innerHTML = '<i class="fa-regular fa-comments"></i> 設為聊天';
            useChatBtn.addEventListener('click', () => applyModelAs(m.repo_id, 'chat'));
            actionsEl.appendChild(useChatBtn);

            const useResBtn = document.createElement('button');
            useResBtn.type = 'button';
            useResBtn.className = 'model-act-btn secondary';
            useResBtn.innerHTML = '<i class="fa-solid fa-flask"></i> 設為研究';
            useResBtn.addEventListener('click', () => applyModelAs(m.repo_id, 'research'));
            actionsEl.appendChild(useResBtn);
          }

          const delBtn = document.createElement('button');
          delBtn.type = 'button';
          delBtn.className = 'model-act-btn danger';
          delBtn.innerHTML = '<i class="fa-solid fa-trash"></i> 刪除快取';
          if (isInUse) {
            delBtn.disabled = true;
            delBtn.title = '此模型正載入使用中，請先切換其他模型再刪除';
          } else {
            delBtn.addEventListener('click', () => confirmDeleteModel(m));
          }
          actionsEl.appendChild(delBtn);
        }

        variantsList.appendChild(card);
      });
    }

    async function startDownload(repoId) {
      const cleanId = (repoId || '').trim();
      if (!cleanId) {
        showToast('請輸入 HuggingFace 模型 ID', 'warning');
        return;
      }
      try {
        const res = await fetch('/api/models/download', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_id: cleanId })
        });
        const data = await res.json();
        if (!res.ok || !data.success) {
          showToast(data.error || '無法啟動下載', 'error', 3500);
          return;
        }
        showToast(`開始在背景下載：${data.repo_id}`, 'info', 2600);
        await fetchCatalog(true);
        pollDownloadJob(data.job_id, data.repo_id);
      } catch (e) {
        showToast(`下載啟動失敗: ${e.message}`, 'error');
      }
    }

    async function pollDownloadJob(jobId, repoId) {
      if (activePollers.has(repoId)) return;
      activePollers.set(repoId, true);
      const delay = (ms) => new Promise(r => setTimeout(r, ms));
      try {
        for (let i = 0; i < 1800; i++) {
          await delay(1500);
          const res = await fetch(`/api/models/download/${jobId}`);
          if (!res.ok) break;
          const job = await res.json();

          // 更新頁面上對應卡片的進度條
          const card = variantsList?.querySelector(`.model-variant-card[data-repo-id="${CSS.escape(job.raw_repo_id || repoId)}"]`)
            || variantsList?.querySelector(`.model-variant-card[data-repo-id="${CSS.escape(repoId)}"]`);
          if (card) {
            const fill = card.querySelector('.model-progress-fill');
            const txt = card.querySelector('.model-progress-text');
            if (fill) fill.style.width = `${Number(job.progress) || 0}%`;
            if (txt) txt.textContent = job.message || `下載中 ${Number(job.progress) || 0}%...`;
          }

          if (job.status === 'completed') {
            showToast(`模型下載完成：${repoId} ✨`, 'success', 3200);
            await fetchCatalog(true);
            return;
          }
          if (job.status === 'failed') {
            showToast(job.error || `模型下載失敗：${repoId}`, 'error', 4500);
            await fetchCatalog(true);
            return;
          }
        }
      } catch (e) {
        console.warn('[ModelManager] 輪詢下載進度中斷:', e);
      } finally {
        activePollers.delete(repoId);
      }
    }

    async function confirmDeleteModel(model) {
      const ok = await showCustomConfirm({
        title: '刪除本機模型快取',
        message: `確定要刪除「${model.name}」（${formatBytes(model.size_bytes)}）嗎？\n刪除後將立即釋放硬碟空間，日後若需使用可再次下載。`,
        confirmText: '確定刪除',
        danger: true
      });
      if (!ok) return;

      try {
        const res = await fetch('/api/models/delete', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_id: model.repo_id })
        });
        const data = await res.json();
        if (!res.ok || !data.success) {
          showToast(data.error || '刪除失敗', 'warning', 3500);
          return;
        }
        showToast(`已刪除快取，釋放 ${formatBytes(data.freed_bytes)}`, 'success', 2800);
        await fetchCatalog(true);
      } catch (e) {
        showToast(`刪除失敗: ${e.message}`, 'error');
      }
    }

    async function applyModelAs(repoId, role) {
      try {
        const settings = await loadSettings(false);
        if (role === 'chat') {
          settings.smallLLM = repoId;
          const el = document.getElementById('small-llm-input');
          if (el) el.value = repoId;
          updateChatModelBadge(repoId);
        } else if (role === 'research') {
          settings.smartLLM = repoId;
          const el = document.getElementById('smart-llm-input');
          if (el) el.value = repoId;
        }
        const ok = await saveSettings(settings);
        if (ok) {
          showToast(
            role === 'chat' ? `已套用為聊天模型：${repoId}` : `已套用為研究模型：${repoId}`,
            'success',
            2500
          );
          await fetchCatalog(true);
        }
      } catch (e) {
        showToast(`套用模型失敗: ${e.message}`, 'error');
      }
    }

    openBtn.addEventListener('click', openSubpage);
    backBtn?.addEventListener('click', () => {
      if (currentFamilyId) {
        showFamiliesLevel();
      } else {
        closeSubpage();
      }
    });
    refreshBtn?.addEventListener('click', () => {
      fetchCatalog(false);
      window.refreshRuntimeMemory?.();
    });

    if (customDownloadBtn && customInput) {
      const handleCustomDownload = () => {
        const val = customInput.value.trim();
        if (!val) {
          showToast('請輸入 HuggingFace 模型 ID', 'warning');
          return;
        }
        startDownload(val);
        customInput.value = '';
      };
      customDownloadBtn.addEventListener('click', handleCustomDownload);
      bindEnterWithIME(customInput, handleCustomDownload, false);
    }

    // 每次點擊頂部設定按鈕時，回到設定主頁並背景更新摘要數字
    document.getElementById('settingsBtn')?.addEventListener('click', () => {
      closeSubpage();
      fetchCatalog(true);
    });

    window.openModelManagerSubpage = openSubpage;
    window.refreshModelCatalog = fetchCatalog;
  }

  function setupRuntimeMemoryMonitor() {
    const quickFooter = document.getElementById('quickMemFooter');
    const quickTitle = document.getElementById('quickMemTitle');
    const quickUsed = document.getElementById('quickMemUsed');
    const quickTotal = document.getElementById('quickMemTotal');
    const quickPct = document.getElementById('quickMemPct');
    const quickBarFill = document.getElementById('quickMemBarFill');
    const quickUnloadBtn = document.getElementById('quickUnloadModelsBtn');
    const quickToggleBtn = document.getElementById('quickResidentToggleBtn');
    const quickDot = document.getElementById('quickResidentDot');
    const quickCountText = document.getElementById('quickResidentCountText');
    const quickDrawer = document.getElementById('quickResidentModelsDrawer');
    const quickListEl = document.getElementById('quickResidentModelsList');

    const backendBadge = document.getElementById('runtimeMemBackendBadge');
    const sysTitleEl = document.getElementById('runtimeSysMemTitle');
    const sysLabelEl = document.getElementById('runtimeSysMemLabel');
    const sysPctEl = document.getElementById('runtimeSysMemPct');
    const sysBarFill = document.getElementById('runtimeSysMemBarFill');
    const mlxMetricItem = document.getElementById('runtimeMlxMetricItem');
    const mlxMemVal = document.getElementById('runtimeMlxMemVal');
    const rssVal = document.getElementById('runtimeProcessRssVal');
    const loadedCountVal = document.getElementById('runtimeLoadedCountVal');
    const loadedListEl = document.getElementById('runtimeLoadedModelsList');
    const refreshMemBtn = document.getElementById('refreshRuntimeMemBtn');
    const unloadAllBtn = document.getElementById('unloadAllModelsBtn');

    let isUnloading = false;
    let isQuickModelsExpanded = false;
    let lastResidentCount = 0;

    const setQuickModelsExpanded = (expanded) => {
      isQuickModelsExpanded = Boolean(expanded && lastResidentCount > 0);
      if (quickToggleBtn) {
        quickToggleBtn.setAttribute('aria-expanded', String(isQuickModelsExpanded));
      }
      if (quickDrawer) {
        quickDrawer.classList.toggle('hidden', !isQuickModelsExpanded);
      }
    };

    const formatMemBytes = (bytes) => {
      const n = Number(bytes || 0);
      if (!Number.isFinite(n) || n <= 0) return '0 MB';
      if (n >= 1024 ** 3) return `${(n / (1024 ** 3)).toFixed(2)} GB`;
      if (n >= 1024 ** 2) return `${Math.round(n / (1024 ** 2))} MB`;
      return `${Math.max(1, Math.round(n / 1024))} KB`;
    };

    const shortModelName = (repoId) => {
      const s = String(repoId || '').trim();
      return s.includes('/') ? s.split('/').pop() : s;
    };

    const prettyModelName = (repoId) => {
      const raw = String(repoId || '').trim();
      if (!raw) return 'Unknown Model';
      const catalogMap = window._modelDisplayNameMap;
      if (catalogMap && catalogMap[raw]) return catalogMap[raw];
      const lower = raw.toLowerCase();
      if (catalogMap && catalogMap[lower]) return catalogMap[lower];
      if (lower.includes('bge-small-zh-v1.5')) return 'BGE Small ZH v1.5 (Embedding)';
      return shortModelName(raw);
    };

    const roleShortLabel = (role) => {
      if (role === 'chat') return 'Chat LLM';
      if (role === 'memory') return 'Memory LLM';
      if (role === 'embedder') return 'Embedding';
      return role || 'Model';
    };

    const applyBarLevel = (el, pct) => {
      if (!el) return;
      el.classList.remove('warn', 'danger');
      if (pct >= 88) el.classList.add('danger');
      else if (pct >= 75) el.classList.add('warn');
    };

    function renderStatus(data) {
      if (!data || typeof data !== 'object') return;

      const sys = data.system_memory || {};
      const totalB = Number(sys.total_bytes || 0);
      const usedB = Number(sys.used_bytes || 0);
      const pct = Math.max(0, Math.min(100, Number(sys.percent || 0)));
      const models = Array.isArray(data.models) ? data.models : [];
      const mlx = data.mlx_memory || null;
      const rssB = Number(data.process_rss_bytes || 0);

      const usedStr = totalB > 0 ? `${(usedB / (1024 ** 3)).toFixed(1)}` : '--';
      const totalStr = totalB > 0 ? `${(totalB / (1024 ** 3)).toFixed(1)}` : '--';
      const memTitle = sys.unified ? 'Unified Memory' : '系統記憶體';
      lastResidentCount = models.length;

      // 1. 更新聊天室快速模型下拉選單底部（可折疊駐留模型清單卡片）
      if (quickTitle) quickTitle.textContent = memTitle;
      if (quickUsed) {
        quickUsed.textContent = totalB > 0 ? usedStr : formatMemBytes(rssB);
      }
      if (quickTotal) {
        quickTotal.textContent = totalB > 0 ? `/ ${totalStr} GB` : '常駐';
      }
      if (quickPct) {
        quickPct.textContent = totalB > 0 ? `${Math.round(pct)}%` : '--';
        applyBarLevel(quickPct, pct);
      }
      if (quickBarFill) {
        quickBarFill.style.width = `${pct.toFixed(1)}%`;
        applyBarLevel(quickBarFill, pct);
      }
      if (quickDot) {
        quickDot.classList.toggle('is-empty', models.length === 0);
      }
      if (quickCountText) {
        quickCountText.textContent = models.length > 0
          ? `${models.length} 個模型駐留中`
          : '目前無模型駐留';
      }
      if (quickToggleBtn) {
        quickToggleBtn.disabled = models.length === 0;
        quickToggleBtn.classList.toggle('no-models', models.length === 0);
      }
      if (quickListEl) {
        quickListEl.innerHTML = '';
        models.forEach((m) => {
          const row = document.createElement('div');
          row.className = 'quick-resident-row';
          row.title = `${m.model_id} · ${roleShortLabel(m.role)} (${m.device || 'local'})`;

          const left = document.createElement('div');
          left.className = 'quick-resident-left';
          const icon = document.createElement('i');
          icon.className = m.role === 'embedder' ? 'fa-solid fa-layer-group' : 'fa-solid fa-microchip';
          const nameEl = document.createElement('span');
          nameEl.className = 'quick-resident-name';
          nameEl.textContent = prettyModelName(m.model_id);
          left.append(icon, nameEl);

          const statusEl = document.createElement('span');
          statusEl.className = `quick-resident-status${m.busy ? ' busy' : ''}`;
          statusEl.textContent = m.busy ? '推論中' : '已載入';

          row.append(left, statusEl);
          quickListEl.appendChild(row);
        });
      }
      if (models.length === 0) {
        setQuickModelsExpanded(false);
      }

      // 2. 更新模型管理頁完整記憶體卡片
      if (backendBadge) {
        const b = (data.backend || '').toUpperCase();
        backendBadge.textContent = data.is_apple_silicon
          ? `Apple Silicon · ${b || 'MLX'}`
          : (b || 'Local');
      }
      if (sysTitleEl) sysTitleEl.textContent = memTitle;
      if (sysLabelEl) {
        sysLabelEl.textContent = totalB > 0 ? `${usedStr} / ${totalStr} GB` : '無法偵測';
      }
      if (sysPctEl) {
        sysPctEl.textContent = `${pct.toFixed(1)}%`;
        applyBarLevel(sysPctEl, pct);
      }
      if (sysBarFill) {
        sysBarFill.style.width = `${pct.toFixed(1)}%`;
        applyBarLevel(sysBarFill, pct);
      }

      if (mlxMetricItem && mlxMemVal) {
        if (mlx && typeof mlx.total_bytes === 'number') {
          mlxMetricItem.classList.remove('hidden');
          mlxMemVal.textContent = `${formatMemBytes(mlx.active_bytes)} (+${formatMemBytes(mlx.cache_bytes)} 快取)`;
        } else {
          mlxMemVal.textContent = '非 MLX 模式';
        }
      }
      if (rssVal) rssVal.textContent = formatMemBytes(rssB);
      if (loadedCountVal) loadedCountVal.textContent = `${models.length} 個`;

      if (loadedListEl) {
        loadedListEl.innerHTML = '';
        if (models.length === 0) {
          const empty = document.createElement('div');
          empty.className = 'runtime-loaded-empty';
          empty.textContent = '目前無駐留模型，記憶體已釋放 ✨（下次對話時將自動按需載入）';
          loadedListEl.appendChild(empty);
        } else {
          models.forEach((m) => {
            const row = document.createElement('div');
            row.className = 'runtime-loaded-row';

            const info = document.createElement('div');
            info.className = 'runtime-loaded-info';

            const badge = document.createElement('span');
            badge.className = `runtime-role-badge role-${m.role || 'chat'}`;
            badge.textContent = roleShortLabel(m.role);

            const nameSpan = document.createElement('span');
            nameSpan.className = 'runtime-model-name';
            nameSpan.textContent = prettyModelName(m.model_id);
            nameSpan.title = `${m.model_id} (${m.device || ''})`;

            const stateSpan = document.createElement('span');
            stateSpan.className = `runtime-model-state${m.busy ? ' busy' : ''}`;
            stateSpan.textContent = m.busy ? '推論中' : '待機中';

            info.append(badge, nameSpan, stateSpan);

            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'runtime-unload-one-btn';
            btn.textContent = '卸載';
            btn.disabled = Boolean(m.busy || isUnloading);
            btn.title = m.busy ? '此模型正在推論中，請稍候再卸載' : `卸載 ${prettyModelName(m.model_id)} 以釋放記憶體`;
            btn.addEventListener('click', (e) => {
              e.stopPropagation();
              unloadModels(m.role, btn);
            });

            row.append(info, btn);
            loadedListEl.appendChild(row);
          });
        }
      }
    }

    async function refreshRuntimeMemory(silent = true) {
      if (!silent && refreshMemBtn) {
        refreshMemBtn.querySelector('i')?.classList.add('fa-spin');
      }
      try {
        const res = await fetch('/api/system/memory');
        if (!res.ok) return null;
        const data = await res.json();
        if (data && data.success) {
          renderStatus(data);
        }
        return data;
      } catch (e) {
        console.debug('[RuntimeMem] 讀取記憶體狀態失敗:', e);
        return null;
      } finally {
        if (!silent && refreshMemBtn) {
          refreshMemBtn.querySelector('i')?.classList.remove('fa-spin');
        }
      }
    }

    async function unloadModels(target = 'all', triggerBtn = null) {
      if (isUnloading) return;
      isUnloading = true;
      const origHtml = triggerBtn ? triggerBtn.innerHTML : '';
      if (triggerBtn) {
        triggerBtn.disabled = true;
        triggerBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> 釋放中...';
      }
      if (quickUnloadBtn && quickUnloadBtn !== triggerBtn) quickUnloadBtn.disabled = true;
      if (unloadAllBtn && unloadAllBtn !== triggerBtn) unloadAllBtn.disabled = true;

      try {
        const res = await fetch('/api/system/unload-models', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ target })
        });
        const data = await res.json();
        if (!res.ok || !data.success) {
          throw new Error(data.error || '卸載失敗');
        }

        if (data.status) {
          renderStatus(data.status);
        }

        const unloadedCount = Array.isArray(data.unloaded) ? data.unloaded.length : 0;
        const skippedCount = Array.isArray(data.skipped_busy) ? data.skipped_busy.length : 0;
        const freedBytes = Math.max(Number(data.freed_mlx_bytes || 0), Number(data.freed_rss_bytes || 0));
        const freedText = freedBytes > 5 * 1024 * 1024 ? `（釋放約 ${formatMemBytes(freedBytes)}）` : '';

        if (unloadedCount > 0 && skippedCount === 0) {
          showToast(`🧹 已卸載 ${unloadedCount} 個駐留模型${freedText}`, 'success', 3000);
        } else if (unloadedCount > 0 && skippedCount > 0) {
          showToast(`已卸載 ${unloadedCount} 個閒置模型${freedText}，另有 ${skippedCount} 個正推論中已略過`, 'warning', 3600);
        } else if (skippedCount > 0) {
          showToast('目前模型正在推論中，請等回覆結束後再卸載', 'warning', 3000);
        } else {
          showToast(`目前沒有駐留模型，已清理快取${freedText}`, 'info', 2400);
        }

        window.refreshModelCatalog?.(true);
      } catch (e) {
        showToast(e.message || '釋放記憶體失敗', 'error');
      } finally {
        isUnloading = false;
        if (triggerBtn) {
          triggerBtn.disabled = false;
          triggerBtn.innerHTML = origHtml;
        }
        if (quickUnloadBtn) quickUnloadBtn.disabled = false;
        if (unloadAllBtn) unloadAllBtn.disabled = false;
      }
    }

    quickFooter?.addEventListener('click', (e) => e.stopPropagation());
    quickToggleBtn?.addEventListener('click', (e) => {
      e.stopPropagation();
      if (lastResidentCount === 0) return;
      setQuickModelsExpanded(!isQuickModelsExpanded);
    });
    quickUnloadBtn?.addEventListener('click', (e) => {
      e.stopPropagation();
      unloadModels('all', quickUnloadBtn);
    });
    unloadAllBtn?.addEventListener('click', () => unloadModels('all', unloadAllBtn));
    refreshMemBtn?.addEventListener('click', () => refreshRuntimeMemory(false));

    window.refreshRuntimeMemory = () => refreshRuntimeMemory(true);
    window._collapseQuickResidentModels = () => setQuickModelsExpanded(false);
    refreshRuntimeMemory(true);
  }

  document.addEventListener('DOMContentLoaded', () => {
    initSettingsPage();
    setupQuickModelSwitcher();
    initModelManagerSubpage();
    setupRuntimeMemoryMonitor();
  });

  window.getSettings = loadSettings;
  window.saveAppSettings = saveSettings;
  window.initSettingsPage = initSettingsPage;
})();