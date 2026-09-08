const state = {
  providerDefaults: {},
  thinkingOptions: [],
  replayTimers: [],
  outputPrevCompletedChars: 0,
  outputLastAnimDuration: 0,
  outputGridEnabled: false,
  outputView: "svg",
  outputRenderToken: 0,
  outputAssetRevision: "",
  outputCacheBustCounter: 0,
  outputTextCache: new Map(),
  inputStrokes: [],
  inputCanvasDrawing: false,
  inputCanvasCurrentStroke: [],
  inputCanvasStyle: null,
  inputImageObjectUrl: "",
  sourceInputSource: "image",
  fontRenderToken: 0,
  lastOutputData: null,
  lastOutputCompletedChars: null,
  monitorToken: 0,
  typographyEditRevision: 0,
  liveTypographyTimer: null,
  typographyRefreshRunning: false,
  typographyRefreshQueued: false,
  outputAutoScrollRaf: null,
  outputAutoScrollTarget: null,
  sourcePaperBg: "",
  outputLoadingTimers: [],
  rawSvgEditMode: false,
  rawSvgDraft: "",
  rawSvgSavePending: false,
  generatedHistoryItems: [],
  historySource: "results",
  historyLoading: false,
  historyLoadToken: 0,
  selectedHistoryOutPrefix: "",
  historySampleRestorePending: false,
  historySampleRestoreToken: 0,
};

const OUTPUT_GENERATION_STAGES = [
  "Reasoning and planning target handwriting",
  "Adapting writing style",
  "Generating target handwriting",
];

const els = {
  outputPreview: document.getElementById("outputPreview"),
  generateText: document.getElementById("generateText"),
  styleTextField: document.getElementById("styleTextField"),
  styleText: document.getElementById("styleText"),
  replaySvgButton: document.getElementById("replaySvgButton"),
  linkJson: document.getElementById("linkJson"),
  linkSvg: document.getElementById("linkSvg"),
  linkPng: document.getElementById("linkPng"),
  linkDebug: document.getElementById("linkDebug"),
  linkRawSvg: document.getElementById("linkRawSvg"),
  linkRaw: document.getElementById("linkRaw"),
  rawSvgEditSaveButton: document.getElementById("rawSvgEditSaveButton"),
  providerName: document.getElementById("providerName"),
  providerModel: document.getElementById("providerModel"),
  thinkingEnabled: document.getElementById("thinkingEnabled"),
  sourceInputSourceTabs: document.getElementById("sourceInputSourceTabs"),
  sourceInputSourceImage: document.getElementById("sourceInputSourceImage"),
  sourceInputSourceCanvas: document.getElementById("sourceInputSourceCanvas"),
  sourceInputSourceFont: document.getElementById("sourceInputSourceFont"),
  interactionModeNonConversational: document.getElementById("interactionModeNonConversational"),
  interactionModeConversational: document.getElementById("interactionModeConversational"),
  letterSpacing: document.getElementById("letterSpacing"),
  wordSpacing: document.getElementById("wordSpacing"),
  lineHeight: document.getElementById("lineHeight"),
  skewX: document.getElementById("skewX"),
  diagramMode: document.getElementById("diagramMode"),
  fontSize: document.getElementById("fontSize"),
  generateSpeed: document.getElementById("generateSpeed"),
  textColor: document.getElementById("textColor"),
  strokeColorHex: document.getElementById("strokeColorHex"),
  paperBgColor: document.getElementById("paperBgColor"),
  paperBgHex: document.getElementById("paperBgHex"),
  replaySpeed: document.getElementById("replaySpeed"),
  toggleOutputGridButton: document.getElementById("toggleOutputGridButton"),
  generateStrokeWidth: document.getElementById("generateStrokeWidth"),
  maxStrokesPerChar: document.getElementById("maxStrokesPerChar"),
  maxPointsPerStroke: document.getElementById("maxPointsPerStroke"),
  controlPoints: document.getElementById("controlPoints"),
  contextCols: document.getElementById("contextCols"),
  contextRows: document.getElementById("contextRows"),
  myHandwritingInputCard: document.getElementById("myHandwritingInputCard"),
  inputCanvas: document.getElementById("inputCanvas"),
  undoInputCanvasButton: document.getElementById("undoInputCanvasButton"),
  clearInputCanvasButton: document.getElementById("clearInputCanvasButton"),
  inputCanvasInfo: document.getElementById("inputCanvasInfo"),
  imageHandwritingInputCard: document.getElementById("imageHandwritingInputCard"),
  inputImageFile: document.getElementById("inputImageFile"),
  inputImageInfo: document.getElementById("inputImageInfo"),
  inputImagePreview: document.getElementById("inputImagePreview"),
  fontHandwritingInputCard: document.getElementById("fontHandwritingInputCard"),
  sampleFont: document.getElementById("sampleFont"),
  fontSampleCanvas: document.getElementById("fontSampleCanvas"),
  outputCard: document.getElementById("outputCard"),
  workspace: document.querySelector(".workspace"),
  generatedHistoryList: document.getElementById("generatedHistoryList"),
  historySourceTabs: document.querySelectorAll("[data-history-source]"),
  historySourceScroller: document.getElementById("historySourceTabs"),
  historySourcePrevious: document.getElementById("historySourcePrevious"),
  historySourceNext: document.getElementById("historySourceNext"),
  refreshHistoryButton: document.getElementById("refreshHistoryButton"),
  generateButton: document.getElementById("generateButton"),
};

const DEFAULT_REPLAY_SPEED = 10;
const FONT_SAMPLE_DEFAULT_TEXT = "Einstein";
const HEX_COLOR = /^#[0-9a-fA-F]{6}$/;
const TYPOGRAPHY_FIELDS = [
  ["letterSpacing", "letter_spacing", (value) => Math.max(-2, value)],
  ["wordSpacing", "word_spacing", (value) => Math.max(0, value)],
  ["lineHeight", "line_height", (value) => Math.max(0.1, value)],
  ["skewX", "skew_x", (value) => Math.max(-45, Math.min(45, value))],
  ["fontSize", "font_size", (value) => Math.max(1, value)],
];
const FONT_SAMPLE_FAMILIES = {
  einstein: "HA Einstein",
  gauntly: "HA Gauntly",
  darlington: "HA Darlington",
  halimun: "HA Halimun",
  pecita: "HA Pecita",
  sujie: "HA Sujie",
  hanyi_snow: "HA Hanyi Snow",
};
const HISTORY_SOURCE_LABELS = {
  results: "Generated",
  iam_words: "IAM-WORDS",
  iam_lines: "IAM-LINES",
  chinese: "Chinese",
  math: "Math",
  physics: "Physics",
  chemistry: "Chemistry",
};

const MATH_SCIENCE_RNN_WRITER_COUNT = Math.max(
  1,
  Math.floor(Number(window.MATH_SCIENCE_RNN_WRITER_COUNT || 512)) || 512
);

function _syncColorHexLabel(inputEl, labelEl) {
  if (!inputEl || !labelEl) return;
  labelEl.textContent = `(${inputEl.value})`;
}

function _syncStrokeColorHex() {
  _syncColorHexLabel(els.textColor, els.strokeColorHex);
}

function _syncPaperBgHex() {
  _syncColorHexLabel(els.paperBgColor, els.paperBgHex);
}

function setStatus(text) {
  const message = String(text || "");
  if (els.outputPreview?.classList.contains("loading-preview") && els.outputPreview.dataset.loadingSync !== "0") {
    els.outputPreview.dataset.loadingText = message || "Working...";
  }
}

function clearLoadingStageTimers() {
  state.outputLoadingTimers.forEach((id) => clearTimeout(id));
  state.outputLoadingTimers = [];
}

function setPreviewLoading(containerEl, active, text = "", syncWithStatus = true) {
  if (!containerEl) return;
  const on = !!active;
  containerEl.classList.toggle("loading-preview", on);
  if (on) {
    containerEl.dataset.loadingText = String(text || "Working...");
    containerEl.dataset.loadingSync = syncWithStatus ? "1" : "0";
  } else {
    containerEl.dataset.loadingText = "";
    containerEl.dataset.loadingSync = "";
  }
}

function startStagedPreviewLoading(containerEl, stages, stepMs = 850) {
  const list = Array.isArray(stages) ? stages.map((s) => String(s || "").trim()).filter(Boolean) : [];
  if (!containerEl || !list.length) return;
  clearLoadingStageTimers();
  setPreviewLoading(containerEl, true, list[0], false);
  state.outputLoadingTimers = list.slice(1).map((label, idx) => setTimeout(() => {
    if (!containerEl.classList.contains("loading-preview")) return;
    containerEl.dataset.loadingText = label;
  }, stepMs * (idx + 1)));
}

function outputStageLabelForRun(run) {
  const status = String(run?.status || "").trim().toLowerCase();
  const message = String(run?.message || "").trim().toLowerCase();
  const stage = String(run?.stage || "").trim().toLowerCase();
  const completed = Number(run?.progress?.completed_chars || 0);
  if (status === "queued" || /queued|reason|plan|resolve|instruction/.test(message)) {
    return OUTPUT_GENERATION_STAGES[0];
  }
  if (
    completed > 0
    || /rendered char|generated char|current index|finalizing|rendering|generating handwriting|full svg|stroke-level handwriting data|converted into animated stroke data/.test(message)
  ) {
    return OUTPUT_GENERATION_STAGES[2];
  }
  if (/adapt|style|source style|preset context|saving edits|preparing preset|converting the svg/.test(message)) {
    return OUTPUT_GENERATION_STAGES[1];
  }
  return OUTPUT_GENERATION_STAGES[1];
}

function setGenerationLoading(active, text = "", stages = null) {
  if (!active) {
    clearLoadingStageTimers();
    setPreviewLoading(els.outputPreview, false, "");
    return;
  }
  if (Array.isArray(stages) && stages.length) {
    startStagedPreviewLoading(els.outputPreview, stages);
    return;
  }
  clearLoadingStageTimers();
  setPreviewLoading(els.outputPreview, true, text || "Generating...", false);
}

function clearPreviewLoading() {
  clearLoadingStageTimers();
  setPreviewLoading(els.outputPreview, false, "");
}

function showOutputError(error, title = "Generation stopped") {
  const detail = String(error?.message || error || "Unknown generation error.").trim();
  clearPreviewLoading();
  prepareOutputPreviewDataView();
  if (!els.outputPreview) return;

  const panel = document.createElement("section");
  panel.className = "output-error";
  const heading = document.createElement("strong");
  heading.textContent = title;
  const message = document.createElement("pre");
  message.textContent = detail;
  panel.append(heading, message);
  els.outputPreview.appendChild(panel);
  els.outputPreview.classList.add("output-error-view");
  setStatus(`${title}: ${detail}`, true);
}

function clearResultLinks() {
  if (els.linkJson) els.linkJson.href = "#";
  if (els.linkSvg) els.linkSvg.href = "#";
  if (els.linkPng) els.linkPng.href = "#";
  if (els.linkDebug) {
    els.linkDebug.href = "#";
    els.linkDebug.style.display = "none";
  }
  if (els.linkRawSvg) {
    els.linkRawSvg.href = "#";
    els.linkRawSvg.style.display = "none";
  }
  if (els.linkRaw) {
    els.linkRaw.href = "#";
    els.linkRaw.style.display = "none";
  }
  state.rawSvgEditMode = false;
  state.rawSvgDraft = "";
  state.rawSvgSavePending = false;
  syncRawSvgEditorButton();
  syncOutputTabState();
}

function cleanHistoryPreviewText(value = "") {
  return String(value || "")
    .replace(/\\[A-Za-z]+[*]?(?:\[[^\]]*\])?/g, " ")
    .replace(/[{}$]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function historyExcerptText(value = "", limit = 120) {
  const clean = cleanHistoryPreviewText(value);
  if (!clean) return "";
  if (clean.length <= limit) return clean;
  return `${clean.slice(0, Math.max(0, limit - 1)).trimEnd()}…`;
}

function historyUpdatedLabel(value) {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) return "";
  const date = new Date(num * 1000);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleString([], {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function normalizeHistorySource(value = "") {
  const raw = String(value || "").trim().toLowerCase().replace("-", "_");
  if (raw === "iam_words" || raw === "iamwords" || raw === "words") return "iam_words";
  if (raw === "iam_lines" || raw === "iamlines" || raw === "lines") return "iam_lines";
  if (raw === "chinese" || raw === "hanzi" || raw === "hwdb") return "chinese";
  if (raw === "math" || raw === "mathematics") return "math";
  if (raw === "physics" || raw === "physic") return "physics";
  if (raw === "chemistry" || raw === "chemical") return "chemistry";
  return "results";
}

function historySourceLabel(source = state.historySource) {
  return HISTORY_SOURCE_LABELS[normalizeHistorySource(source)] || HISTORY_SOURCE_LABELS.results;
}

function syncHistorySourceTabs() {
  const activeSource = normalizeHistorySource(state.historySource);
  let activeTab = null;
  els.historySourceTabs?.forEach?.((tab) => {
    const source = normalizeHistorySource(tab.dataset.historySource || "");
    const active = source === activeSource;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
    if (active) activeTab = tab;
  });
  if (activeTab && els.historySourceScroller) {
    const scrollerRect = els.historySourceScroller.getBoundingClientRect();
    const tabRect = activeTab.getBoundingClientRect();
    const left = els.historySourceScroller.scrollLeft + tabRect.left - scrollerRect.left;
    const right = left + tabRect.width;
    const visibleLeft = els.historySourceScroller.scrollLeft;
    const visibleRight = visibleLeft + els.historySourceScroller.clientWidth;
    if (left < visibleLeft || right > visibleRight) {
      els.historySourceScroller.scrollTo({
        left: left < visibleLeft ? left : right - els.historySourceScroller.clientWidth,
        behavior: "smooth",
      });
    }
  }
  requestAnimationFrame(syncHistorySourceNavigation);
}

function syncHistorySourceNavigation() {
  const scroller = els.historySourceScroller;
  if (!scroller) return;
  const maxScroll = Math.max(0, scroller.scrollWidth - scroller.clientWidth);
  if (els.historySourcePrevious) els.historySourcePrevious.disabled = scroller.scrollLeft <= 1;
  if (els.historySourceNext) els.historySourceNext.disabled = scroller.scrollLeft >= maxScroll - 1;
}

function scrollHistorySources(direction) {
  const scroller = els.historySourceScroller;
  if (!scroller) return;
  scroller.scrollBy({
    left: direction * Math.max(120, scroller.clientWidth * 0.8),
    behavior: "smooth",
  });
}

function buildHistoryItemUrls(outPrefix = "") {
  const base = String(outPrefix || "").trim().replace(/\.json$/i, "");
  if (!base) return {};
  if (base.startsWith("experiment:")) return {};
  const root = `/outputs/${base}`;
  return {
    json: `${root}.json`,
    svg: `${root}.svg`,
    png: `${root}.png`,
    rough_svg: `${root}_rough.svg`,
    svg_paper: `${root}_paper.svg`,
    paper_debug: `${root}_paper_debug.svg`,
    paper_grid: `${root}_paper_grid.svg`,
    debug: `${root}_debug.svg`,
    debug_rough: `${root}_debug_rough.svg`,
    raw: `${root}_llm_raw.xml`,
    raw_svg: `${root}_raw_svg.xml`,
  };
}

function normalizeCurrentHistoryItem(item) {
  if (!item || typeof item !== "object") return null;
  const outPrefix = String(item.out_prefix || "").trim()
    || String(item.paths?.json || "").trim().replace(/\.json$/i, "")
    || resultBaseFromResultUrl(String(item.urls?.svg || ""), "svg");
  if (!outPrefix) return null;
  const prompt = String(item.prompt || "").trim();
  const text = String(item.text || "").trim();
  const rawExcerpt = String(item.text_excerpt || "").trim();
  const explicitInteractionMode = normalizedInteractionMode(item.interaction_mode || item.style?.interaction_mode || "");
  const interactionMode = explicitInteractionMode || inferHistoryInteractionMode({ ...item, prompt, text });
  const displayName = String(item.display_name || item.name || "").trim();
  const titleText = prompt || text || displayName || outPrefix.split("/").pop() || "Saved output";
  const createdAt = item.created_at || item.updated_at;
  const createdLabel = String(item.created_label || item.updated_label || "").trim() || historyUpdatedLabel(createdAt);
  return {
    ...item,
    out_prefix: outPrefix,
    name: titleText,
    display_name: titleText,
    folder: String(item.folder || outPrefix.split("/").slice(0, -1).join("/") || "results").trim(),
    prompt,
    text,
    text_excerpt: historyExcerptText(rawExcerpt || text) || rawExcerpt,
    interaction_mode: interactionMode,
    created_at: createdAt,
    created_label: createdLabel,
    updated_label: createdLabel,
    urls: { ...buildHistoryItemUrls(outPrefix), ...(item.urls || {}) },
    paths: { json: `${outPrefix}.json`, ...(item.paths || {}) },
  };
}

function normalizeLegacyResultsItem(item) {
  if (!item || typeof item !== "object") return null;
  const name = String(item.name || "").trim();
  if (!name || !/\.json$/i.test(name)) return null;
  const outPrefix = name.replace(/\.json$/i, "");
  return {
    id: outPrefix,
    out_prefix: outPrefix,
    name: outPrefix,
    display_name: outPrefix === "generated" ? "Current generated output" : outPrefix,
    folder: "results",
    text: "",
    text_excerpt: "",
    style: {},
    updated_at: Number(item.mtime) || 0,
    updated_label: historyUpdatedLabel(item.mtime),
    size: Number(item.size) || 0,
    summary: "",
    paths: { json: name },
    urls: { ...buildHistoryItemUrls(outPrefix), json: String(item.url || "").trim() || `/outputs/${name}` },
  };
}

function normalizeGeneratedHistoryItems(rawItems = []) {
  const items = Array.isArray(rawItems) ? rawItems : [];
  return items
    .map((item) => {
      if (item && typeof item === "object" && (item.urls || item.out_prefix || item.paths)) {
        return normalizeCurrentHistoryItem(item);
      }
      return normalizeLegacyResultsItem(item);
    })
    .filter(Boolean);
}

async function hydrateHistoryItem(item) {
  if (!item || typeof item !== "object") return item;
  if (item.__historyHydrated) return item;
  const jsonUrl = String(item.urls?.json || item.url || "").trim();
  if (!jsonUrl) return { ...item, __historyHydrated: true };
  try {
    const res = await fetch(outputCacheBustUrl(jsonUrl));
    if (!res.ok) throw new Error(`JSON request failed (${res.status})`);
    const data = await res.json();
    const style = normalizeSourceStyle(data?.style);
    const prompt = String(data?.prompt || item.prompt || "").trim();
    const text = String(data?.text || item.text || "").trim();
    const sourceText = String(data?.source_text || item.source_text || "").trim();
    const targetText = String(data?.target_text || item.target_text || "").trim();
    const inputSource = String(data?.input_source || style.input_source || item.input_source || "").trim().toLowerCase();
    const carriedInteractionMode = normalizedInteractionMode(item.interaction_mode || "");
    const hydratedInteractionMode = normalizedInteractionMode(carriedInteractionMode || data?.interaction_mode || style.interaction_mode || "");
    let interactionMode = carriedInteractionMode || inferHistoryInteractionMode({
      ...data,
      style,
      interaction_mode: hydratedInteractionMode,
      prompt,
      text,
      source_text: sourceText,
      target_text: targetText,
      input_source: inputSource,
    });
    if (!hydratedInteractionMode && interactionMode === "non_conversational" && carriedInteractionMode === "conversational") {
      interactionMode = "conversational";
    }
    return {
      ...item,
      prompt,
      text,
      source_text: sourceText,
      target_text: targetText,
      text_excerpt: historyExcerptText(text) || String(item.text_excerpt || "").trim(),
      style,
        interaction_mode: interactionMode,
      summary: String(data?.summary || item.summary || "").trim(),
      __historyHydrated: true,
    };
  } catch (_err) {
    return { ...item, __historyHydrated: true };
  }
}

function outputTabEntries() {
  return [
    ["svg", els.linkSvg],
    ["png", els.linkPng],
    ["json", els.linkJson],
    ["debug", els.linkDebug],
    ["raw_svg", els.linkRawSvg],
    ["raw", els.linkRaw],
  ].filter(([, el]) => !!el);
}

function currentOutputView() {
  return String(state.outputView || "svg");
}

function effectiveOutputGridEnabled() {
  if (!isOutputStrokeMode()) return false;
  const view = currentOutputView();
  if (view === "debug") return true;
  if (view !== "svg") return false;
  return !!state.outputGridEnabled;
}

function plainOutputSvgUrl(urls = {}) {
  return String(urls?.svg || urls?.svg_paper || "").trim();
}

function debugOutputSvgUrl(urls = {}) {
  return String(urls?.debug || urls?.paper_grid || "").trim();
}

function resultBaseFromResultUrl(resultUrl = "", ext = "svg") {
  const raw = String(resultUrl || "").trim();
  if (!raw) return "";
  const match = raw.match(new RegExp(`/(?:outputs|results)/(.+?)\\.${ext}(?:[?#].*)?$`, "i"));
  return match ? String(match[1] || "").trim() : "";
}

function currentOutputResultBase(data = state.lastOutputData) {
  const outPrefix = String(data?.out_prefix || data?.id || "").trim();
  if (outPrefix.startsWith("experiment:")) return outPrefix;
  const jsonName = String(data?.paths?.json || "").trim();
  if (jsonName) return jsonName.replace(/\.json$/i, "");
  const svgUrl = String(data?.urls?.svg || "").trim();
  if (!svgUrl) return "";
  return resultBaseFromResultUrl(svgUrl, "svg");
}

function currentEditableOutputPrefix(data = state.lastOutputData) {
  const current = currentOutputResultBase(data);
  if (!isExperimentHistoryOutput(data)) return current;
  const selected = String(state.selectedHistoryOutPrefix || "").trim();
  if (!selected.startsWith("experiment:")) return current;
  if (!current) return selected;
  return historyKeysMatch(selected, current) ? selected : current;
}

function currentRegenerationPrefix() {
  const selected = String(state.selectedHistoryOutPrefix || "").trim();
  const current = currentOutputResultBase();
  if (!selected) return "";
  return !current || historyKeysMatch(selected, current) ? selected : "";
}

function syncGenerateButtonLabel() {
  if (!els.generateButton) return;
  els.generateButton.textContent = currentRegenerationPrefix()
    ? "Regenerate Handwriting"
    : "Generate Handwriting";
}

function rawSvgViewAvailable(data = state.lastOutputData) {
  return !!String(data?.urls?.raw_svg || "").trim();
}

function isExperimentHistoryOutput(data = state.lastOutputData) {
  const explicitSource = String(data?.history_source || "").trim();
  const outPrefix = String(data?.out_prefix || data?.id || "").trim();
  return normalizeHistorySource(explicitSource) !== "results" || outPrefix.startsWith("experiment:");
}

function restoredHistorySpeed(item, style = {}) {
  const rawSpeed = Number(style?.speed);
  if (isExperimentHistoryOutput(item) && (!Number.isFinite(rawSpeed) || rawSpeed <= 0 || Math.abs(rawSpeed - 1.5) < 1e-9)) {
    return DEFAULT_REPLAY_SPEED;
  }
  return Number.isFinite(rawSpeed) && rawSpeed > 0 ? rawSpeed : DEFAULT_REPLAY_SPEED;
}

function rawSvgViewEditable(data = state.lastOutputData) {
  const rawSvgUrl = String(data?.urls?.raw_svg || "").trim();
  if (!rawSvgViewAvailable(data)) return false;
  if (isExperimentHistoryOutput(data)) {
    return data?.raw_svg_editable !== false && rawSvgUrl.startsWith("/experiment-history/");
  }
  return data?.readonly !== true
    && (rawSvgUrl.startsWith("/outputs/") || rawSvgUrl.startsWith("/results/"));
}

function rawSvgEditorEl() {
  return els.outputPreview?.querySelector?.(".raw-svg-editor") || null;
}

function syncRawSvgEditorButton() {
  const btn = els.rawSvgEditSaveButton;
  if (!btn) return;
  const visible = currentOutputView() === "raw_svg" && rawSvgViewEditable() && !!els.outputPreview;
  btn.classList.toggle("hidden", !visible);
  if (!visible) {
    btn.disabled = false;
    btn.textContent = "Edit";
    btn.classList.remove("is-save-mode");
    return;
  }
  btn.disabled = !!state.rawSvgSavePending;
  btn.textContent = state.rawSvgSavePending ? "Saving..." : (state.rawSvgEditMode ? "Save" : "Edit");
  btn.classList.toggle("is-save-mode", state.rawSvgEditMode && !state.rawSvgSavePending);
}

function setRawSvgEditMode(enabled) {
  state.rawSvgEditMode = !!enabled && rawSvgViewEditable();
  const editor = rawSvgEditorEl();
  if (editor) {
    editor.readOnly = !state.rawSvgEditMode;
    editor.classList.toggle("is-editing", state.rawSvgEditMode);
  }
  syncRawSvgEditorButton();
}

function syncOutputTabState() {
  const active = currentOutputView();
  outputTabEntries().forEach(([view, el]) => {
    const isActive = view === active;
    el.classList.toggle("active", isActive);
    el.setAttribute("aria-current", isActive ? "page" : "false");
  });
}

function updateOutputTabLinks(payload) {
  const urls = payload?.urls || payload || {};
  if (els.linkSvg) els.linkSvg.href = plainOutputSvgUrl(urls) || "#";
  if (els.linkPng) els.linkPng.href = String(urls?.png || "").trim() || "#";
  if (els.linkJson) els.linkJson.href = String(urls?.json || "").trim() || "#";
  if (els.linkDebug) {
    const href = debugOutputSvgUrl(urls);
    els.linkDebug.href = href || "#";
    els.linkDebug.style.display = href ? "inline" : "none";
  }
  if (els.linkRawSvg) {
    const href = String(urls?.raw_svg || "").trim();
    els.linkRawSvg.href = href || "#";
    els.linkRawSvg.style.display = href ? "inline" : "none";
  }
  if (els.linkRaw) {
    const href = String(urls?.raw || "").trim();
    els.linkRaw.href = href || "#";
    els.linkRaw.style.display = href ? "inline" : "none";
  }
  syncRawSvgEditorButton();
  syncOutputTabState();
}

function historyItemKey(item) {
  return String(item?.out_prefix || item?.id || item?.paths?.json || "").trim();
}

function historyKeysMatch(a, b) {
  return String(a || "").trim() === String(b || "").trim();
}

function updateCachedHistoryItem(data) {
  const key = currentOutputResultBase(data);
  if (!key) return;
  const item = state.generatedHistoryItems.find((candidate) => (
    historyKeysMatch(historyItemKey(candidate), key)
  ));
  if (!item) return;
  Object.assign(item, data, {
    style: { ...(item.style || {}), ...(data?.style || {}) },
    urls: { ...(item.urls || {}), ...(data?.urls || {}) },
    paths: { ...(item.paths || {}), ...(data?.paths || {}) },
    __historyHydrated: true,
  });
}

function resetGeneratedOutputView(message = "Ready to generate handwriting...") {
  state.monitorToken += 1;
  state.outputRenderToken += 1;
  state.lastOutputData = null;
  state.lastOutputCompletedChars = null;
  state.selectedHistoryOutPrefix = "";
  state.outputView = "svg";
  state.outputTextCache.clear();
  clearReplayTimerBucket();
  clearPreviewLoading();
  resetOutputPreviewState(true);
  clearResultLinks();
  prepareOutputPreviewDataView();
  syncOutputTabState();
  syncGenerateButtonLabel();
  setStatus(message);
}

function renderGeneratedHistoryList() {
  const listEl = els.generatedHistoryList;
  if (!listEl) return;
  listEl.innerHTML = "";
  listEl.setAttribute("aria-busy", state.historyLoading ? "true" : "false");
  if (state.historyLoading) {
    const loading = document.createElement("div");
    loading.className = "history-loading";
    loading.setAttribute("role", "status");
    loading.innerHTML = `
      <span class="history-loading-spinner" aria-hidden="true"></span>
      <span>Loading ${historySourceLabel()} outputs...</span>`;
    listEl.appendChild(loading);
    return;
  }
  const items = Array.isArray(state.generatedHistoryItems) ? state.generatedHistoryItems : [];
  if (!items.length) {
    const empty = document.createElement("div");
    empty.className = "history-empty";
    empty.textContent = state.historySource === "results"
      ? "No saved generated outputs yet. New runs will appear here."
      : `No ${historySourceLabel()} outputs found in the configured raw folder.`;
    listEl.appendChild(empty);
    return;
  }

  const selectedKey = String(state.selectedHistoryOutPrefix || "").trim();
  items.forEach((item) => {
    const key = historyItemKey(item);
    const row = document.createElement("div");
    row.className = "history-item";
    if (key && key === selectedKey) row.classList.add("active");
    if (item?.deletable === false || item?.readonly === true) row.classList.add("readonly");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item-main";

    const head = document.createElement("div");
    head.className = "history-item-head";

    const title = document.createElement("p");
    title.className = "history-item-title";
    const fullTitle = String(item?.prompt || item?.name || item?.display_name || item?.text || "Saved output").trim() || "Saved output";
    title.textContent = fullTitle;
    title.title = fullTitle;
    head.appendChild(title);
    btn.appendChild(head);

    const meta = document.createElement("div");
    meta.className = "history-item-meta";
    const updated = document.createElement("span");
    updated.textContent = String(item?.created_label || item?.updated_label || "").trim() || "Unknown time";
    meta.appendChild(updated);
    btn.appendChild(meta);

    btn.addEventListener("click", () => {
      void openGeneratedHistoryItem(item);
    });

    const canDelete = item?.deletable !== false && item?.readonly !== true && normalizeHistorySource(item?.history_source || state.historySource) === "results";
    if (canDelete) {
      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "history-delete-button";
      deleteBtn.title = "Delete this generated item";
      deleteBtn.setAttribute("aria-label", `Delete ${fullTitle}`);
      deleteBtn.innerHTML = `
        <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false">
          <path d="M 7 8 L 8 21 L 16 21 L 17 8"/>
          <path d="M 5 8 L 19 8"/>
          <path d="M 9 8 L 10 4 L 14 4 L 15 8"/>
          <path d="M 10 11 L 10.5 18"/>
          <path d="M 14 11 L 13.5 18"/>
        </svg>`;
      deleteBtn.addEventListener("click", (event) => {
        event.preventDefault();
        event.stopPropagation();
        void deleteGeneratedHistoryItem(item, deleteBtn);
      });
      row.append(btn, deleteBtn);
    } else {
      row.appendChild(btn);
    }
    listEl.appendChild(row);
  });
}

async function deleteGeneratedHistoryItem(item, buttonEl = null) {
  const key = historyItemKey(item);
  if (!key) return;
  if (item?.deletable === false || item?.readonly === true || normalizeHistorySource(item?.history_source || state.historySource) !== "results") {
    setStatus("This history source is read-only.", true);
    return;
  }
  const currentKey = String(state.selectedHistoryOutPrefix || "").trim() || currentOutputResultBase();
  const wasSelected = historyKeysMatch(key, currentKey);
  try {
    if (buttonEl) buttonEl.disabled = true;
    setStatus("Deleting generated history item...");
    const res = await fetch("/api/generated/history", {
      method: "DELETE",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ out_prefix: key }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Delete request failed (${res.status})`);
    }
    state.generatedHistoryItems = state.generatedHistoryItems.filter((candidate) => (
      !historyKeysMatch(historyItemKey(candidate), key)
    ));
    if (wasSelected) {
      resetGeneratedOutputView("Deleted selected generated item. Ready to generate handwriting...");
    }
    renderGeneratedHistoryList();
    await loadGeneratedHistory({
      selectOutPrefix: wasSelected ? "" : String(state.selectedHistoryOutPrefix || "").trim(),
      silent: true,
    });
    if (!wasSelected) {
      setStatus("Deleted generated history item.");
    }
  } catch (err) {
    setStatus(`Failed to delete generated history item: ${err.message}`, true);
    renderGeneratedHistoryList();
  } finally {
    if (buttonEl) buttonEl.disabled = false;
  }
}

async function loadGeneratedHistory(options = {}) {
  const source = normalizeHistorySource(options.source || state.historySource);
  const loadToken = ++state.historyLoadToken;
  state.historySource = source;
  state.historyLoading = true;
  syncHistorySourceTabs();
  renderGeneratedHistoryList();
  try {
    let items = null;
    let lastError = null;
    const endpoints = source === "results"
      ? ["/api/generated/history?source=results", "/api/results"]
      : [`/api/generated/history?source=${encodeURIComponent(source)}`];
    for (const endpoint of endpoints) {
      try {
        const res = await fetch(outputCacheBustUrl(endpoint));
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `History request failed (${res.status})`);
        }
        items = normalizeGeneratedHistoryItems(data?.items);
        break;
      } catch (err) {
        lastError = err;
      }
    }
    if (items === null) {
      throw lastError || new Error("History request failed");
    }
    if (loadToken !== state.historyLoadToken) return [];
    state.generatedHistoryItems = items;
    const hasExplicitKey = Object.prototype.hasOwnProperty.call(options || {}, "selectOutPrefix");
    const explicitKey = String(options?.selectOutPrefix || "").trim();
    const currentKey = hasExplicitKey
      ? explicitKey
      : String(state.selectedHistoryOutPrefix || "").trim() || currentOutputResultBase();
    state.selectedHistoryOutPrefix = currentKey;
    syncGenerateButtonLabel();
    return state.generatedHistoryItems;
  } catch (err) {
    if (loadToken !== state.historyLoadToken) return [];
    state.generatedHistoryItems = [];
    if (!options?.silent) {
      setStatus(`Failed to load generated history: ${err.message}`, true);
    }
    return [];
  } finally {
    if (loadToken === state.historyLoadToken) {
      state.historyLoading = false;
      renderGeneratedHistoryList();
    }
  }
}

function setHistorySource(source, options = {}) {
  const nextSource = normalizeHistorySource(source);
  const changed = nextSource !== normalizeHistorySource(state.historySource);
  state.historySource = nextSource;
  if (changed || options.resetSelection !== false) {
    state.selectedHistoryOutPrefix = "";
    syncGenerateButtonLabel();
  }
  if (changed) {
    state.generatedHistoryItems = [];
    state.historySampleRestoreToken += 1;
  }
  syncHistorySourceTabs();
  void loadGeneratedHistory({ source: nextSource, selectOutPrefix: "", silent: false });
}

function normalizedInteractionMode(value = "") {
  const raw = String(value || "").trim().toLowerCase().replace("-", "_");
  if (raw === "conversational") return "conversational";
  return raw === "non_conversational" ? "non_conversational" : "";
}

function normalizedHistoryText(value = "") {
  return String(value || "").trim().replace(/\s+/g, " ").toLowerCase();
}

function inferHistoryInteractionMode(item = {}) {
  const style = (item && typeof item.style === "object" && item.style) ? item.style : {};
  const savedFont = String(style.sample_font || "").trim();
  if (els.sampleFont && FONT_SAMPLE_FAMILIES[savedFont]) {
    els.sampleFont.value = savedFont;
  }
  if (els.styleText && Object.prototype.hasOwnProperty.call(style, "sample_style_text")) {
    els.styleText.value = String(style.sample_style_text || FONT_SAMPLE_DEFAULT_TEXT);
  }
  const explicit = normalizedInteractionMode(item?.interaction_mode || style.interaction_mode || "");
  if (explicit === "conversational") return explicit;
  const prompt = normalizedHistoryText(item?.prompt);
  const text = normalizedHistoryText(item?.text);
  const sourceText = normalizedHistoryText(item?.source_text);
  const targetText = normalizedHistoryText(item?.target_text);
  if (prompt && text && prompt !== text) return "conversational";
  if (sourceText && targetText && sourceText !== targetText) return "conversational";
  if (explicit === "non_conversational") return explicit;
  return "non_conversational";
}

function setInteractionModeFromValue(value = "", options = {}) {
  const mode = normalizedInteractionMode(value) || "non_conversational";
  const conversational = mode === "conversational";
  let changed = false;
  if (els.interactionModeConversational) {
    changed = changed || els.interactionModeConversational.checked !== conversational;
    els.interactionModeConversational.checked = conversational;
  }
  if (els.interactionModeNonConversational) {
    changed = changed || els.interactionModeNonConversational.checked !== !conversational;
    els.interactionModeNonConversational.checked = !conversational;
  }
  if (options.dispatch !== false && changed) {
    const target = conversational ? els.interactionModeConversational : els.interactionModeNonConversational;
    target?.dispatchEvent?.(new Event("change", { bubbles: true }));
  }
}

function applyHistoryItemToUi(item) {
  const style = (item && typeof item.style === "object" && item.style) ? item.style : {};
  const savedFont = String(style.sample_font || "").trim();
  if (els.sampleFont && FONT_SAMPLE_FAMILIES[savedFont]) {
    els.sampleFont.value = savedFont;
  }
  if (els.styleText && Object.prototype.hasOwnProperty.call(style, "sample_style_text")) {
    els.styleText.value = String(style.sample_style_text || FONT_SAMPLE_DEFAULT_TEXT);
  }
  const interactionMode = normalizedInteractionMode(item?.interaction_mode || item?.style?.interaction_mode || "")
    || inferHistoryInteractionMode(item);
  const restoredText = String(item?.prompt || item?.text || "").trim();
  if (els.generateText) {
    els.generateText.value = restoredText;
  }
  setInteractionModeFromValue(interactionMode || "non_conversational");
  syncSourceUi();

  const markRestored = (el) => {
    if (!el) return;
    el.dataset.userSet = "0";
  };
  if (els.thinkingEnabled && Object.prototype.hasOwnProperty.call(style, "thinking_enabled")) {
    const level = style.thinking_enabled === false ? "off" : String(style.thinking_level || "medium").toLowerCase();
    if ([...els.thinkingEnabled.options].some((option) => option.value === level)) {
      els.thinkingEnabled.value = level;
    } else {
      els.thinkingEnabled.dataset.savedValue = level;
    }
  }
  const applyNumber = (el, value, digits = null) => {
    if (!el) return;
    const num = Number(value);
    if (!Number.isFinite(num)) return;
    el.value = digits === null ? String(num) : num.toFixed(digits);
    markRestored(el);
  };
  applyNumber(els.generateStrokeWidth, style.stroke_width, 2);
  applyNumber(els.letterSpacing, style.letter_spacing, 2);
  applyNumber(els.wordSpacing, style.word_spacing, 2);
  applyNumber(els.lineHeight, style.line_height, 2);
  applyNumber(els.skewX, style.skew_x, 2);
  applyNumber(els.fontSize, style.font_size, 0);
  setSpeedControls(restoredHistorySpeed(item, style), { userSet: true });
  const textColor = String(style.text_color || "").trim();
  if (els.textColor && /^#[0-9a-fA-F]{6}$/.test(textColor)) {
    els.textColor.value = textColor;
    markRestored(els.textColor);
  }
  const paperBg = String(style.paper_bg || "").trim();
  if (els.paperBgColor && /^#[0-9a-fA-F]{6}$/.test(paperBg)) {
    els.paperBgColor.value = paperBg;
    markRestored(els.paperBgColor);
    state.sourcePaperBg = paperBg;
  } else {
    if (els.paperBgColor) {
      els.paperBgColor.value = "#ffffff";
      markRestored(els.paperBgColor);
    }
    state.sourcePaperBg = "";
  }
  syncSourceUi();
  _syncStrokeColorHex();
  _syncPaperBgHex();
  refreshAllGridGuideLines(true);
}

function historySampleImageFilename(item, fallback = "sample_image.png") {
  const url = String(item?.urls?.font_source_png || "").trim();
  if (!url) return fallback;
  const withoutQuery = url.replace(/[?#].*$/, "");
  const tail = withoutQuery.split("/").pop() || "";
  return tail || fallback;
}

async function loadInputImageFromUrl(url, filename = "sample_image.png", options = {}) {
  const targetUrl = String(url || "").trim();
  if (!targetUrl || !els.inputImageFile) return false;
  const res = await fetch(outputCacheBustUrl(targetUrl));
  if (!res.ok) {
    throw new Error(`Sample image request failed (${res.status})`);
  }
  const blob = await res.blob();
  if (options.isCurrent && !options.isCurrent()) return false;
  const inferredType = String(blob.type || "").trim() || "image/png";
  const file = new File([blob], filename, { type: inferredType });
  const dt = new DataTransfer();
  dt.items.add(file);
  els.inputImageFile.files = dt.files;
  await syncInputImagePreview({ resetMode: options.resetMode !== false });
  return true;
}

async function loadInputCanvasFromUrl(url, options = {}) {
  const targetUrl = String(url || "").trim();
  if (!targetUrl || !els.inputCanvas) return false;
  const res = await fetch(outputCacheBustUrl(targetUrl));
  if (!res.ok) throw new Error(`Canvas sample request failed (${res.status})`);
  const payload = await res.json();
  if (options.isCurrent && !options.isCurrent()) return false;
  const width = Math.max(2, Math.round(Number(payload?.width || 1200)));
  const height = Math.max(2, Math.round(Number(payload?.height || 320)));
  const strokes = (Array.isArray(payload?.strokes) ? payload.strokes : [])
    .map((stroke) => (Array.isArray(stroke) ? stroke : [])
      .map((point) => ({
        x: Number(point?.x),
        y: Number(point?.y),
        t: Number(point?.t || 0),
        p: Number(point?.p || 1),
      }))
      .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y)))
    .filter((stroke) => stroke.length >= 2);
  els.inputCanvas.width = width;
  els.inputCanvas.height = height;
  state.inputStrokes = strokes;
  state.inputCanvasCurrentStroke = [];
  state.inputCanvasDrawing = false;
  state.inputCanvasStyle = {
    stroke_width: Math.max(0.01, Number(payload?.stroke_width || 3)),
    stroke_color: /^#[0-9a-fA-F]{6}$/.test(String(payload?.stroke_color || ""))
      ? String(payload.stroke_color)
      : "#000000",
  };
  redrawInputCanvas();
  updateInputCanvasInfo();
  return strokes.length > 0;
}

function clearInputImageSelection(message = "No saved sample image for this history item.") {
  if (state.inputImageObjectUrl) {
    URL.revokeObjectURL(state.inputImageObjectUrl);
    state.inputImageObjectUrl = "";
  }
  if (els.inputImageFile) {
    const dt = new DataTransfer();
    els.inputImageFile.files = dt.files;
  }
  if (els.inputImagePreview) {
    els.inputImagePreview.innerHTML = "";
    els.inputImagePreview.classList.add("hidden");
  }
  if (els.inputImageInfo) {
    els.inputImageInfo.textContent = message;
  }
}

async function restoreHistorySample(item, token) {
  const fontSourceUrl = String(item?.urls?.font_source_png || "").trim();
  const canvasUrl = String(item?.urls?.input_canvas_json || "").trim();
  const style = (item && typeof item.style === "object" && item.style) ? item.style : {};
  const savedSource = String(item?.input_source || style.input_source || "").trim().toLowerCase();
  const source = savedSource === "font" || (!savedSource && style.sample_font)
    ? "font"
    : (savedSource === "canvas" || (!savedSource && canvasUrl) ? "canvas" : "image");
  state.historySampleRestorePending = true;
  const isCurrent = () => token === state.historySampleRestoreToken;
  try {
    if (!isCurrent()) return false;
    if (source === "font") {
      clearInputImageSelection("Font sample selected.");
      clearInputCanvas();
      setSourceInputSource("font", { reset: false });
      await redrawFontSample();
      return true;
    }
    if (source === "canvas") {
      clearInputImageSelection("Canvas sample selected.");
      setSourceInputSource("canvas", { reset: false });
      if (!canvasUrl) {
        clearInputCanvas();
        if (els.inputCanvasInfo) {
          els.inputCanvasInfo.textContent = "No saved canvas data is available for this older history item.";
        }
        return false;
      }
      return await loadInputCanvasFromUrl(canvasUrl, { isCurrent });
    }
    clearInputCanvas();
    setSourceInputSource("image", { reset: false });
    if (!fontSourceUrl) {
      clearInputImageSelection();
      return false;
    }
    await loadInputImageFromUrl(fontSourceUrl, historySampleImageFilename(item), { resetMode: false, isCurrent });
    return true;
  } finally {
    if (isCurrent()) state.historySampleRestorePending = false;
  }
}

async function openGeneratedHistoryItem(item) {
  const key = historyItemKey(item);
  if (!key) return;
  state.monitorToken += 1;
  clearPreviewLoading();
  state.selectedHistoryOutPrefix = key;
  const sourceRestoreToken = ++state.historySampleRestoreToken;
  const hydratedItem = await hydrateHistoryItem(item);
  state.generatedHistoryItems = state.generatedHistoryItems.map((candidate) => (
    historyItemKey(candidate) === key ? hydratedItem : candidate
  ));
  renderGeneratedHistoryList();
  applyHistoryItemToUi(hydratedItem);
  if (isExperimentHistoryOutput(hydratedItem)) {
    state.outputView = "svg";
    syncOutputTabState();
    syncRawSvgEditorButton();
  }
  try {
    await restoreHistorySample(hydratedItem, sourceRestoreToken);
  } catch (_err) {
    // Best-effort: history items without a saved sample image should still load normally.
  }
  await setOutput(hydratedItem, {
    replayMode: "all",
    completedChars: null,
    refreshHistory: false,
  });
}

function outputCacheBustUrl(url) {
  const base = String(url || "").trim();
  if (!base) return "";
  const token = `${Date.now()}-${++state.outputCacheBustCounter}`;
  const revision = String(state.outputAssetRevision || "").trim();
  const revisionParam = revision ? `&r=${encodeURIComponent(revision)}` : "";
  return `${base}${base.includes("?") ? "&" : "?"}t=${encodeURIComponent(token)}${revisionParam}`;
}

function outputTextCacheKey(url) {
  const raw = String(url || "").trim();
  if (!raw) return "";
  try {
    const parsed = new URL(raw, window.location.origin);
    parsed.searchParams.delete("t");
    parsed.hash = "";
    return `${parsed.pathname}${parsed.search}`;
  } catch (_err) {
    return raw
      .replace(/([?&])t=\d+\b/g, "$1")
      .replace(/[?&]$/, "")
      .replace(/#.*$/, "");
  }
}

function rememberOutputText(url, text) {
  const key = outputTextCacheKey(url);
  if (!key) return;
  state.outputTextCache.delete(key);
  state.outputTextCache.set(key, String(text || ""));
  while (state.outputTextCache.size > 8) {
    const oldestKey = state.outputTextCache.keys().next().value;
    if (!oldestKey) break;
    state.outputTextCache.delete(oldestKey);
  }
}

function isStaleOutputRender(renderToken) {
  return renderToken !== null && renderToken !== undefined && renderToken !== state.outputRenderToken;
}

function prepareOutputPreviewDataView() {
  clearReplayTimerBucket("output");
  if (!els.outputPreview) return;
  state.rawSvgEditMode = false;
  state.rawSvgSavePending = false;
  clearPreviewInlineStyles(els.outputPreview);
  els.outputPreview.innerHTML = "";
  els.outputPreview.dataset.embeddedGrid = "0";
  els.outputPreview.dataset.debugAsset = "0";
  els.outputPreview.dataset.outputGuideSeedKey = "";
  els.outputPreview.classList.remove(
    "output-text-view",
    "output-grid-bg",
    "raw-svg-view",
    "output-error-view",
  );
  els.outputPreview.style.backgroundColor = "";
  els.outputPreview.style.backgroundImage = "";
  els.outputPreview.style.overflow = "auto";
  els.outputPreview.style.position = "";
  syncRawSvgEditorButton();
}

function primeOutputPreviewForLoading() {
  prepareOutputPreviewDataView();
  state.outputPrevCompletedChars = 0;
  state.lastOutputCompletedChars = 0;
  state.outputLastAnimDuration = 0;
  applyOutputGridState();
}

function renderOutputHtmlContent(node, extraClass = "output-text-view") {
  prepareOutputPreviewDataView();
  if (!els.outputPreview || !node) return;
  els.outputPreview.appendChild(node);
  if (extraClass) els.outputPreview.classList.add(extraClass);
  state.outputLastAnimDuration = 0;
  applyOutputGridState();
}

function renderOutputTextContent(text) {
  const pre = document.createElement("pre");
  pre.className = "output-data-view";
  pre.textContent = String(text || "");
  renderOutputHtmlContent(pre, "output-text-view");
}

function renderOutputJsonSplit(resultText) {
  const wrap = document.createElement("div");
  wrap.className = "output-json-split";

  const pane = document.createElement("section");
  pane.className = "output-json-pane";
  const title = document.createElement("div");
  title.className = "output-json-title";
  title.textContent = "Raw Stroke Sequence Data (Source of Truth)";
  const pre = document.createElement("pre");
  pre.className = "output-data-view";
  pre.textContent = String(resultText || "Generation JSON is not available for this run.");
  pane.append(title, pre);

  wrap.append(pane);
  renderOutputHtmlContent(wrap, "output-text-view");
}

function renderOutputRawSvgContent(rawText) {
  prepareOutputPreviewDataView();
  if (!els.outputPreview) return;
  state.rawSvgDraft = String(rawText || "");
  const editor = document.createElement("textarea");
  editor.className = "raw-svg-editor";
  editor.spellcheck = false;
  editor.autocapitalize = "off";
  editor.autocomplete = "off";
  editor.autocorrect = "off";
  editor.value = state.rawSvgDraft;
  editor.readOnly = true;
  editor.addEventListener("input", () => {
    state.rawSvgDraft = editor.value;
  });
  els.outputPreview.appendChild(editor);
  els.outputPreview.classList.add("output-text-view", "raw-svg-view");
  state.outputLastAnimDuration = 0;
  setRawSvgEditMode(false);
  applyOutputGridState();
}

function seedOutputPaperBg(data) {
  const style = (data && typeof data.style === "object" && data.style) ? data.style : {};
  const paperBg = String(style.paper_bg || "").trim();
  const current = /^#[0-9a-fA-F]{3,8}$/.test(paperBg) ? paperBg : "";
  state.sourcePaperBg = current;
  if (!els.outputPreview) return;
  els.outputPreview.dataset.paperBg = current;
  els.outputPreview.style.backgroundColor = current;
}

async function fetchOutputText(url, options = {}) {
  const key = outputTextCacheKey(url);
  if (!key) return "";
  if (options.useCache !== false && state.outputTextCache.has(key)) {
    return state.outputTextCache.get(key) || "";
  }
  const res = await fetch(outputCacheBustUrl(key));
  if (!res.ok) {
    throw new Error(`Output fetch failed (${res.status})`);
  }
  const text = await res.text();
  if (options.useCache !== false) {
    rememberOutputText(key, text);
  }
  return text;
}

async function syncSourceControlsFromGeneratedOutput(data, force = false) {
  if (!shouldUseSourceOutputRestyle(data)) return;
  const jsonUrl = String(data?.urls?.json || "").trim();
  const rawSvgUrl = String(data?.urls?.raw_svg || "").trim();
  if (!jsonUrl && !rawSvgUrl) return;
  try {
    let style = {};
    if (jsonUrl) {
      const res = await fetch(outputCacheBustUrl(jsonUrl));
      if (res.ok) {
        const payload = await res.json();
        style = normalizeSourceStyle(payload?.style);
      }
    }
    const applyNumber = (el, value, digits = null) => {
      if (!el) return;
      const num = Number(value);
      if (!Number.isFinite(num)) return;
      if (!force && el.dataset.userSet === "1") return;
      el.value = digits === null ? String(num) : num.toFixed(digits);
      el.dataset.userSet = "0";
    };
    applyNumber(els.generateStrokeWidth, style.stroke_width, 2);
    applyNumber(els.letterSpacing, style.letter_spacing, 2);
    applyNumber(els.wordSpacing, style.word_spacing, 2);
    applyNumber(els.lineHeight, style.line_height, 2);
    applyNumber(els.fontSize, style.font_size, 0);
    applyNumber(els.skewX, style.skew_x, 2);
    if (rawSvgUrl && els.skewX && (force || els.skewX.dataset.userSet !== "1")) {
      const rawSvg = await fetchOutputText(rawSvgUrl);
      const match = String(rawSvg || "").match(/skewX\(\s*([-+]?\d*\.?\d+)\s*deg\s*\)/i);
      if (match) {
        const deg = Number(match[1]);
        if (Number.isFinite(deg)) {
          els.skewX.value = deg.toFixed(2);
          els.skewX.dataset.userSet = "0";
        }
      }
    }
    if (els.textColor && (force || els.textColor.dataset.userSet !== "1")) {
      const tc = String(style.text_color || "").trim();
      if (/^#[0-9a-fA-F]{3,8}$/.test(tc)) {
        els.textColor.value = tc.length === 4
          ? `#${tc[1]}${tc[1]}${tc[2]}${tc[2]}${tc[3]}${tc[3]}`
          : tc;
        els.textColor.dataset.userSet = "0";
      }
    }
    _syncStrokeColorHex();
    const paperBg = String(style.paper_bg || "").trim();
    if (/^#[0-9a-fA-F]{3,8}$/.test(paperBg)) {
      state.sourcePaperBg = paperBg;
      if (els.paperBgColor && (force || els.paperBgColor.dataset.userSet !== "1")) {
        els.paperBgColor.value = paperBg.length === 4
          ? `#${paperBg[1]}${paperBg[1]}${paperBg[2]}${paperBg[2]}${paperBg[3]}${paperBg[3]}`
          : paperBg;
        els.paperBgColor.dataset.userSet = "0";
      }
    }
    _syncPaperBgHex();
  } catch (_err) {
    // best-effort only
  }
}

async function renderSelectedOutputView(data, options = {}, renderToken = null) {
  seedOutputPaperBg(data);
  const urls = data?.urls || {};
  const replayMode = (options && options.replayMode) ? options.replayMode : "all";
  const completedChars = (options && options.completedChars !== undefined) ? options.completedChars : null;
  const view = currentOutputView();
  const strokeMode = isOutputStrokeMode();
  const gridEnabled = !!effectiveOutputGridEnabled();

  if (view === "json") {
    const resultUrl = String(urls?.json || "").trim();
    if (!resultUrl) {
      renderOutputTextContent("JSON output is not available for this run.");
      return;
    }
    const resultRaw = await fetchOutputText(resultUrl).catch(() => "");
    if (isStaleOutputRender(renderToken)) return;
    renderOutputJsonSplit(resultRaw);
    return;
  }

  if (view === "raw") {
    const url = String(urls?.raw || "").trim();
    if (!url) {
      renderOutputTextContent("LLM raw output is not available for this run.");
      return;
    }
    const raw = await fetchOutputText(url);
    if (isStaleOutputRender(renderToken)) return;
    renderOutputTextContent(raw);
    return;
  }

  if (view === "raw_svg") {
    const url = String(urls?.raw_svg || "").trim();
    if (!url) {
      renderOutputTextContent("Raw SVG is not available for this run.");
      return;
    }
    const rawSvgText = await fetchOutputText(url);
    if (isStaleOutputRender(renderToken)) return;
    renderOutputRawSvgContent(rawSvgText);
    return;
  }

  if (view === "png") {
    const pngUrl = String(urls?.png || "").trim();
    if (!pngUrl) {
      renderOutputTextContent("PNG output is not available for this run.");
      return;
    }
    await renderPngPreview(pngUrl, urls);
    if (isStaleOutputRender(renderToken)) return;
    applyOutputGridState();
    return;
  }

  if (view === "debug" && isOutputStrokeMode()) {
    const svgUrl = plainOutputSvgUrl(urls);
    if (!svgUrl) {
      renderOutputTextContent("Debug SVG is not available for this run.");
      return;
    }
    await renderSvgPreviewWithMode(svgUrl, replayMode, completedChars);
    if (isStaleOutputRender(renderToken)) return;
    await decorateOutputWithDebugOverlay(urls, replayMode, completedChars);
    if (isStaleOutputRender(renderToken)) return;
    applyOutputGridState();
    return;
  }

  const svgUrl = plainOutputSvgUrl(urls);
  if (!svgUrl) {
    prepareOutputPreviewDataView();
    applyOutputGridState();
    return;
  }
  await renderSvgPreviewWithMode(svgUrl, replayMode, completedChars);
  if (isStaleOutputRender(renderToken)) return;
  applyOutputGridState();
}

async function setOutputView(view, options = {}) {
  const allowed = new Set(["svg", "png", "json", "debug", "raw_svg", "raw"]);
  const renderToken = ++state.outputRenderToken;
  state.outputView = allowed.has(String(view || "")) ? String(view) : "svg";
  syncOutputTabState();
  syncRawSvgEditorButton();
  if (options.render === false) return;
  if (!state.lastOutputData) {
    prepareOutputPreviewDataView();
    applyOutputGridState();
    return;
  }
  await renderSelectedOutputView(state.lastOutputData, {
    replayMode: options.replayMode || "none",
    completedChars: options.completedChars !== undefined ? options.completedChars : state.lastOutputCompletedChars,
  }, renderToken);
}

function resetGenerationState() {
  state.monitorToken += 1;
  state.outputRenderToken += 1;
  state.outputTextCache.clear();
  clearPreviewLoading();
  resetOutputPreviewState(true);
  clearResultLinks();
  setStatus("Ready to generate handwriting...");
}

function showCharToken(ch) {
  if (ch === "\n") return "\\n";
  if (ch === " ") return "space";
  return ch || "";
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed: ${res.status}`);
  return data;
}

function normalizedSpeedValue(value, fallback = DEFAULT_REPLAY_SPEED) {
  const num = Number(value);
  if (!Number.isFinite(num) || num <= 0) return fallback;
  return Math.max(0.01, num);
}

function speedInputText(value) {
  const raw = String(value ?? "").trim();
  if (!raw) return String(DEFAULT_REPLAY_SPEED);
  const num = Number(raw);
  if (!Number.isFinite(num) || num <= 0) return String(DEFAULT_REPLAY_SPEED);
  return raw;
}

function setSpeedControls(value = DEFAULT_REPLAY_SPEED, options = {}) {
  const text = speedInputText(value);
  const source = options?.source || null;
  const hasUserSet = Object.prototype.hasOwnProperty.call(options || {}, "userSet");
  const userSetValue = options?.userSet ? "1" : "0";
  [els.generateSpeed, els.replaySpeed].forEach((el) => {
    if (!el) return;
    if (el !== source || text !== String(value ?? "").trim()) el.value = text;
    if (hasUserSet) el.dataset.userSet = userSetValue;
  });
}

function replaySpeedValue() {
  return normalizedSpeedValue(els.replaySpeed?.value, DEFAULT_REPLAY_SPEED);
}

function restoreOriginalPathStyle(path) {
  const ds = path.dataset || {};
  if (ds.origFill !== undefined) {
    if (String(ds.origFill || "").trim()) path.setAttribute("fill", ds.origFill);
    else path.removeAttribute("fill");
  }
  if (ds.origStroke !== undefined) {
    if (String(ds.origStroke || "").trim()) path.setAttribute("stroke", ds.origStroke);
    else path.removeAttribute("stroke");
  }
  if (ds.origStrokeWidth !== undefined) {
    if (String(ds.origStrokeWidth || "").trim()) path.setAttribute("stroke-width", ds.origStrokeWidth);
    else path.removeAttribute("stroke-width");
  }
  if (ds.origLinecap !== undefined) path.style.strokeLinecap = ds.origLinecap;
  if (ds.origLinejoin !== undefined) path.style.strokeLinejoin = ds.origLinejoin;
}

function effectiveSvgPresentationValue(node, attrName, cssName = attrName) {
  if (!node) return "";
  const direct = String(node.getAttribute?.(attrName) || "").trim();
  if (direct) return direct;
  try {
    const computed = window.getComputedStyle(node);
    const computedValue = String(computed?.getPropertyValue?.(cssName) || "").trim();
    if (computedValue && computedValue !== "initial" && computedValue !== "inherit") return computedValue;
  } catch (_err) {
    // Fall through to inherited SVG presentation attributes.
  }
  let cur = node.parentElement;
  while (cur && String(cur.tagName || "").toLowerCase() !== "svg") {
    const inherited = String(cur.getAttribute?.(attrName) || "").trim();
    if (inherited) return inherited;
    cur = cur.parentElement;
  }
  return "";
}

function prepareReplayPath(path, filledOnly, len) {
  path.style.animation = "none";
  path.style.transition = "none";
  path.style.clipPath = "";
  path.style.webkitClipPath = "";
  if (filledOnly) {
    restoreOriginalPathStyle(path);
    path.style.strokeDasharray = "none";
    path.style.strokeDashoffset = "0";
    path.style.clipPath = "inset(0 100% 0 0)";
    path.style.webkitClipPath = "inset(0 100% 0 0)";
    return;
  }
  path.style.strokeDasharray = `${len} ${len}`;
  path.style.strokeDashoffset = `${len}`;
  path.style.strokeLinecap = "butt";
}

function shouldReplayAsFilledPath(path, fillAttr = "", strokeAttr = "") {
  if (String(path?.getAttribute?.("data-replay-fill-only") || "").trim() === "1") return true;
  const directFill = String(path?.getAttribute?.("fill") || "").trim().toLowerCase();
  const directStroke = String(path?.getAttribute?.("stroke") || "").trim().toLowerCase();
  if (directFill && directFill !== "none" && (!directStroke || directStroke === "none")) return true;
  const directStyle = String(path?.getAttribute?.("style") || "");
  const styleFill = String((directStyle.match(/\bfill\s*:\s*([^;]+)/i) || [])[1] || "").trim().toLowerCase();
  const styleStroke = String((directStyle.match(/\bstroke\s*:\s*([^;]+)/i) || [])[1] || "").trim().toLowerCase();
  if (styleFill && styleFill !== "none" && (!styleStroke || styleStroke === "none") && (!directStroke || directStroke === "none")) return true;
  return (!!fillAttr && fillAttr !== "none") && (!strokeAttr || strokeAttr === "none");
}

function svgStyleDeclValue(styleText = "", prop = "") {
  const match = String(styleText || "").match(new RegExp(`\\b${prop.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\$&")}\\s*:\\s*([^;]+)`, "i"));
  return String(match?.[1] || "").trim();
}

function svgStyleSetDecl(styleText = "", prop = "", value = "") {
  const raw = String(styleText || "");
  const pattern = new RegExp(`(\\b${prop.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\$&")}\\s*:\\s*)[^;]+`, "i");
  if (pattern.test(raw)) {
    return raw.replace(pattern, `$1${value}`);
  }
  const sep = !raw.trim() || raw.trim().endsWith(";") ? "" : "; ";
  return `${raw}${sep}${prop}: ${value}`;
}

function isSvgInkBackgroundNode(node) {
  const cls = String(node?.getAttribute?.("class") || "");
  return /\b(?:paper-fill|guideline|debug|grid|axis|background)\b/i.test(cls);
}

function isSvgFillOnlyInkNode(node) {
  if (!node || String(node.tagName || "").toLowerCase() === "text") return false;
  if (String(node.getAttribute?.("data-replay-fill-only") || "").trim() === "1") return true;
  const fill = String(node.getAttribute?.("fill") || "").trim().toLowerCase();
  const stroke = String(node.getAttribute?.("stroke") || "").trim().toLowerCase();
  const styleText = String(node.getAttribute?.("style") || "");
  const styleFill = svgStyleDeclValue(styleText, "fill").toLowerCase();
  const styleStroke = svgStyleDeclValue(styleText, "stroke").toLowerCase();
  const paintOrder = svgStyleDeclValue(styleText, "paint-order").toLowerCase();
  const visibleFill = (fill && fill !== "none") || (styleFill && styleFill !== "none");
  const visibleStroke = (stroke && stroke !== "none") || (styleStroke && styleStroke !== "none");
  const fillColor = fill && fill !== "none" ? fill : styleFill;
  const strokeColor = stroke && stroke !== "none" ? stroke : styleStroke;
  if (visibleFill && !visibleStroke) return true;
  return !!(visibleFill && visibleStroke && fillColor && strokeColor === fillColor && paintOrder.includes("stroke fill"));
}

function applySvgFillOnlyStrokeWidth(node, widthText) {
  const fillColor = String(effectiveSvgPresentationValue(node, "fill") || node.getAttribute?.("fill") || "#000000").trim();
  const strokeColor = fillColor && fillColor.toLowerCase() !== "none" ? fillColor : "#000000";
  node.setAttribute("data-replay-fill-only", "1");
  node.setAttribute("stroke", strokeColor);
  node.setAttribute("stroke-width", widthText);
  node.setAttribute("stroke-linejoin", "round");
  node.setAttribute("stroke-linecap", "round");
  node.style.setProperty("stroke", strokeColor);
  node.style.setProperty("stroke-width", widthText);
  node.style.setProperty("paint-order", "stroke fill");
  node.style.setProperty("stroke-linejoin", "round");
  node.style.setProperty("stroke-linecap", "round");
}

function applyLiveSvgStrokeWidth(svgEl, value) {
  const width = Number(value);
  if (!svgEl || !Number.isFinite(width) || width <= 0) return;
  const widthText = String(width);
  svgEl.querySelectorAll("style").forEach((styleEl) => {
    styleEl.textContent = String(styleEl.textContent || "").replace(
      /(\.(?:handwriting|heavy|dot)\s*\{)([\s\S]*?)(\})/gi,
      (_match, open, body, close) => `${open}${svgStyleSetDecl(body, "stroke-width", widthText)}${close}`,
    );
  });
  svgEl.querySelectorAll("path,circle,ellipse,line,polyline,polygon").forEach((node) => {
    if (node.closest?.("defs") || isSvgInkBackgroundNode(node)) return;
    if (isSvgFillOnlyInkNode(node)) {
      applySvgFillOnlyStrokeWidth(node, widthText);
      return;
    }
    node.setAttribute("stroke-width", widthText);
    node.style.setProperty("stroke-width", widthText);
  });
}

function svgTransformRemoveFunction(transformText = "", functionName = "") {
  const escaped = String(functionName || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return String(transformText || "")
    .replace(new RegExp(`\\s*${escaped}\\([^)]*\\)\\s*`, "gi"), " ")
    .replace(/\s+/g, " ")
    .trim();
}

function svgTransformSetFunction(transformText = "", functionName = "", functionValue = "") {
  const escaped = String(functionName || "").replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const raw = String(transformText || "").trim();
  const pattern = new RegExp(`${escaped}\\([^)]*\\)`, "i");
  if (pattern.test(raw)) return raw.replace(pattern, functionValue).trim();
  return `${raw} ${functionValue}`.trim();
}

function applyLiveSvgSkew(svgEl, value) {
  const skew = Number(value);
  if (!svgEl || !Number.isFinite(skew)) return;
  const skewText = `skewX(${skew}deg)`;
  let containerCssBlocks = 0;
  svgEl.querySelectorAll("style").forEach((styleEl) => {
    let css = String(styleEl.textContent || "");
    css = css.replace(
      /(\.(?:heavy|thin|dot|word|char)\s*\{)([\s\S]*?)(\})/gi,
      (_match, open, body, close) => {
        const current = svgStyleDeclValue(body, "transform");
        const next = svgTransformRemoveFunction(current, "skewX");
        let updated = String(body || "");
        if (next) updated = svgStyleSetDecl(updated, "transform", next);
        else {
          updated = updated.replace(/\btransform\s*:\s*[^;]+;?/i, "");
          updated = updated.replace(/\btransform-origin\s*:\s*[^;]+;?/i, "");
        }
        return `${open}${updated}${close}`;
      },
    );
    css = css.replace(
      /(\.(?:handwriting|ink)\s*\{)([\s\S]*?)(\})/gi,
      (_match, open, body, close) => {
        containerCssBlocks += 1;
        const current = svgStyleDeclValue(body, "transform");
        let updated = svgStyleSetDecl(body, "transform", svgTransformSetFunction(current, "skewX", skewText));
        updated = svgStyleSetDecl(updated, "transform-origin", "0 0");
        return `${open}${updated}${close}`;
      },
    );
    styleEl.textContent = css;
  });
  if (containerCssBlocks > 0) return;
  const container = svgEl.querySelector("g.handwriting, g.ink");
  if (container) {
    const current = container.style.getPropertyValue("transform") || "";
    container.style.setProperty("transform", svgTransformSetFunction(current, "skewX", skewText));
    container.style.setProperty("transform-origin", "0 0");
    return;
  }
  const current = svgEl.style.getPropertyValue("transform") || "";
  svgEl.style.setProperty("transform", svgTransformSetFunction(current, "skewX", skewText));
  svgEl.style.setProperty("transform-origin", "0 0");
}

function firstFiniteNumber(...values) {
  for (const value of values) {
    const num = Number(value);
    if (Number.isFinite(num)) return num;
  }
  return null;
}

function normalizeSourceStyle(value = {}) {
  const style = (value && typeof value === "object") ? { ...value } : {};
  const suffixes = [
    "generation_attempts", "model_svg_text", "omit_typography_configs",
    "original_font_size", "original_letter_spacing", "original_word_spacing",
    "raw_svg_direct_sync", "raw_svg_edit_mode", "source_svg_text",
    "style_generation_model", "style_generation_provider", "svg_background_elements",
    "svg_char_elements", "svg_defs", "svg_exact_geometry", "svg_extra_elements", "svg_viewbox",
  ];
  Object.entries(style).forEach(([key, item]) => {
    if (key === "source_style" || key.startsWith("source_")) return;
    if (key.endsWith("_source_style")) {
      if (style.source_style === undefined) style.source_style = item;
      return;
    }
    const suffix = suffixes.find((name) => key.endsWith(`_${name}`));
    if (suffix && style[`source_${suffix}`] === undefined) style[`source_${suffix}`] = item;
  });
  if (String(style.synthesis_method || "").endsWith("_style_adaptation_llm")) {
    style.synthesis_method = "source_style_adaptation_llm";
  }
  return style;
}

function svgTransformRemoveSourceSpacing(transformText = "", previousDx = Number.NaN) {
  const dx = Number(previousDx);
  if (!Number.isFinite(dx)) return String(transformText || "").trim();
  return String(transformText || "")
    .replace(/translate\(\s*([^)]+)\)/gi, (match, body) => {
      const nums = String(body || "").match(/[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?/g) || [];
      const tx = Number(nums[0]);
      const ty = nums.length > 1 ? Number(nums[1]) : 0;
      if (Number.isFinite(tx) && Math.abs(tx - dx) <= 0.0001 && Math.abs(ty || 0) <= 0.0001) return " ";
      return match;
    })
    .replace(/\s+/g, " ")
    .trim();
}

function stripLiveSourceSpacingTransform(node) {
  const previousDx = Number(node?.dataset?.sourceSpacingDx);
  if (!node || !Number.isFinite(previousDx)) return;
  const nextTransform = svgTransformRemoveSourceSpacing(node.getAttribute("transform") || "", previousDx);
  if (nextTransform) node.setAttribute("transform", nextTransform);
  else node.removeAttribute("transform");
  delete node.dataset.sourceSpacingDx;
}

function setLiveSourceSpacingTransform(node, dx) {
  if (!node) return;
  const previousDx = Number(node.dataset.sourceSpacingDx);
  let transform = svgTransformRemoveSourceSpacing(node.getAttribute("transform") || "", previousDx);
  const nextDx = Number(dx);
  if (Number.isFinite(nextDx) && Math.abs(nextDx) > 0.000001) {
    transform = `${transform} translate(${Number(nextDx.toFixed(4))} 0)`.trim();
    node.dataset.sourceSpacingDx = String(Number(nextDx.toFixed(4)));
  } else {
    delete node.dataset.sourceSpacingDx;
  }
  if (transform) node.setAttribute("transform", transform);
  else node.removeAttribute("transform");
}

function applyLiveSvgGroupSpacing(svgEl, style = {}) {
  if (!svgEl || (!Object.prototype.hasOwnProperty.call(style || {}, "letter_spacing") && !Object.prototype.hasOwnProperty.call(style || {}, "word_spacing"))) return;
  const words = Array.from(svgEl.querySelectorAll("g.word"));
  const chars = words.length ? [] : Array.from(svgEl.querySelectorAll("g.char"));
  const indexed = (words.length || chars.length) ? [] : Array.from(svgEl.querySelectorAll(
    "path[data-char-index],circle[data-char-index],ellipse[data-char-index],line[data-char-index],polyline[data-char-index],polygon[data-char-index]",
  ));
  const groups = words.length ? words : (chars.length ? chars : indexed);
  if (groups.length < 2) return;

  groups.forEach(stripLiveSourceSpacingTransform);

  const outputStyle = state.lastOutputData?.style || {};
  const sourceStyle = outputStyle.source_style || {};
  const sourceLetter = firstFiniteNumber(sourceStyle.letter_spacing, outputStyle.source_original_letter_spacing, outputStyle.letter_spacing, 1) ?? 1;
  const sourceWord = firstFiniteNumber(sourceStyle.word_spacing, outputStyle.source_original_word_spacing, outputStyle.word_spacing, 0) ?? 0;
  const targetLetter = Object.prototype.hasOwnProperty.call(style || {}, "letter_spacing")
    ? firstFiniteNumber(style.letter_spacing, sourceLetter)
    : (firstFiniteNumber(outputStyle.letter_spacing, sourceLetter) ?? sourceLetter);
  const targetWord = Object.prototype.hasOwnProperty.call(style || {}, "word_spacing")
    ? firstFiniteNumber(style.word_spacing, sourceWord)
    : (firstFiniteNumber(outputStyle.word_spacing, sourceWord) ?? sourceWord);
  const fontSize = firstFiniteNumber(style.font_size, outputStyle.font_size, sourceStyle.font_size, 60) ?? 60;
  const letterDelta = Number(targetLetter) - Number(sourceLetter);
  const wordDelta = Number(targetWord) - Number(sourceWord);
  const entries = [];
  groups.forEach((node, order) => {
    try {
      const box = node.getBBox();
      if (!box || !Number.isFinite(box.x) || !Number.isFinite(box.width) || !Number.isFinite(box.height)) return;
      const rawIndex = words.length ? node.getAttribute("data-word-index") : node.getAttribute("data-char-index");
      const parsedIndex = Number(rawIndex);
      entries.push({
        node,
        order,
        index: Number.isFinite(parsedIndex) ? parsedIndex : order,
        x0: box.x,
        x1: box.x + box.width,
        cy: box.y + (box.height / 2),
        height: Math.max(1, box.height),
      });
    } catch (_err) {
      // Detached or hidden SVG nodes can fail getBBox(); skip them.
    }
  });
  if (entries.length < 2) return;
  const heights = entries.map((entry) => entry.height).sort((a, b) => a - b);
  const medianHeight = heights[Math.floor(heights.length / 2)] || fontSize;
  const threshold = Math.max(10, medianHeight * 0.75);
  const lines = [];
  entries.sort((a, b) => (a.cy - b.cy) || (a.x0 - b.x0)).forEach((entry) => {
    const line = lines[lines.length - 1];
    const avgCy = line ? line.reduce((sum, item) => sum + item.cy, 0) / line.length : Number.NaN;
    if (!line || Math.abs(entry.cy - avgCy) > threshold) lines.push([entry]);
    else line.push(entry);
  });
  const letterUnit = Math.max(2, Number(fontSize) * (words.length ? 0.18 : 0.16));
  const wordUnit = Math.max(letterUnit * 1.8, Number(fontSize) * 0.65);
  const textValue = String(state.lastOutputData?.text || state.lastOutputData?.prompt || "");
  lines.forEach((line) => {
    let cumulativeDx = 0;
    let prev = null;
    line
      .sort((a, b) => (a.index - b.index) || (a.x0 - b.x0))
      .forEach((entry) => {
        if (prev) {
          let hasSpace = !!words.length;
          if (!words.length && textValue && entry.index > prev.index) {
            hasSpace = textValue.slice(prev.index + 1, entry.index).includes(" ");
          }
          cumulativeDx += letterDelta * letterUnit;
          if (hasSpace) cumulativeDx += wordDelta * wordUnit;
        }
        setLiveSourceSpacingTransform(entry.node, cumulativeDx);
        prev = entry;
      });
  });
}

function applyLiveSourceTypographyPreview(style = {}) {
  if (!els.outputPreview || currentOutputView() !== "svg") return;
  const svgEl = els.outputPreview.querySelector("svg");
  if (!svgEl) return;
  if (Object.prototype.hasOwnProperty.call(style || {}, "stroke_width")) {
    applyLiveSvgStrokeWidth(svgEl, style.stroke_width);
  }
  if (Object.prototype.hasOwnProperty.call(style || {}, "skew_x")) {
    applyLiveSvgSkew(svgEl, style.skew_x);
  }
  applyLiveSvgGroupSpacing(svgEl, style);
}

function strokeReplayOverlap() {
  return 1;
}

function replayInheritedAttr(node, names) {
  let cur = node;
  while (cur && String(cur.tagName || "").toLowerCase() !== "svg") {
    for (const name of names) {
      const value = String(cur.getAttribute?.(name) || "").trim();
      if (value) return value;
    }
    cur = cur.parentElement;
  }
  return "";
}

function replayNumericAttr(node, names, fallback = Number.NaN) {
  const raw = replayInheritedAttr(node, names);
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

function replayPathCharIndex(path) {
  const value = replayNumericAttr(path, ["data-char-index", "data-char-order"], -1);
  return Number.isFinite(value) && value >= 0 ? value : -1;
}

function replayPathWordIndex(path) {
  const value = replayNumericAttr(path, ["data-word-index"], -1);
  return Number.isFinite(value) && value >= 0 ? value : -1;
}

function replayPathStrokeIndex(path) {
  return replayNumericAttr(path, ["data-stroke-index", "data-stroke-order"], Number.MAX_SAFE_INTEGER);
}

function replayPathRunIndex(path) {
  return replayNumericAttr(path, ["data-run-index"], Number.MAX_SAFE_INTEGER);
}

function replayPathTimeIndex(path) {
  return replayNumericAttr(
    path,
    ["data-start-time", "data-start", "data-timestamp", "data-time", "data-t", "data-order"],
    Number.MAX_SAFE_INTEGER
  );
}

function replayPathGroupKey(path, fallback = 0) {
  const charIdx = replayPathCharIndex(path);
  if (charIdx >= 0) return `c:${charIdx}`;
  const wordIdx = replayPathWordIndex(path);
  if (wordIdx >= 0) return `w:${wordIdx}`;
  return `p:${fallback}`;
}

function splitSvgPathDataByMove(d) {
  const text = String(d || "").trim();
  if (!text) return [];
  const parts = text.match(/[Mm][^Mm]*/g) || [];
  return parts.map((part) => part.trim()).filter(Boolean);
}

function restoreReplayExpandedPaths(svgEl) {
  if (!svgEl) return;
  svgEl.querySelectorAll('path[data-replay-clone="1"]').forEach((path) => path.remove());
  svgEl.querySelectorAll('path[data-replay-shadow-original="1"]').forEach((path) => {
    path.style.display = path.dataset.replayOriginalDisplay || "";
    delete path.dataset.replayOriginalDisplay;
    path.removeAttribute("data-replay-shadow-original");
  });
  svgEl.querySelectorAll("path[data-replay-source-index]").forEach((path) => {
    path.removeAttribute("data-replay-source-index");
  });
}

function expandReplayCompoundPaths(svgEl) {
  if (!svgEl) return;
  const originals = Array.from(svgEl.querySelectorAll("path"))
    .filter((path) => !path.closest("defs") && path.getAttribute("data-replay-clone") !== "1");
  originals.forEach((path, sourceIndex) => {
    path.setAttribute("data-replay-source-index", String(sourceIndex));
    const d = String(path.getAttribute("d") || "");
    const segments = splitSvgPathDataByMove(d);
    if (segments.length <= 1) return;
    const strokeAttr = String(path.getAttribute("stroke") || "").trim().toLowerCase();
    const fillAttr = String(path.getAttribute("fill") || "").trim().toLowerCase();
    if (shouldReplayAsFilledPath(path, fillAttr, strokeAttr)) return;
    const parent = path.parentNode;
    if (!parent) return;
    segments.forEach((segment, idx) => {
      const clone = path.cloneNode(false);
      clone.setAttribute("d", segment);
      clone.setAttribute("data-replay-clone", "1");
      clone.setAttribute("data-replay-fragment-index", String(idx));
      if (clone.id) clone.id = `${clone.id}__replay_${idx}`;
      parent.insertBefore(clone, path);
    });
    path.dataset.replayOriginalDisplay = path.style.display || "";
    path.setAttribute("data-replay-shadow-original", "1");
    path.style.display = "none";
  });
}

function orderedSvgPaths(svgEl) {
  restoreReplayExpandedPaths(svgEl);
  expandReplayCompoundPaths(svgEl);
  const paths = Array.from(svgEl?.querySelectorAll("path") || [])
    .filter((path) => !path.closest("defs") && path.getAttribute("data-replay-shadow-original") !== "1");
  const idOrder = (path, fallback) => {
    const match = String(path?.id || "").match(/(\d+)/);
    const value = match ? Number(match[1]) : Number.NaN;
    return Number.isFinite(value) ? value : fallback;
  };
  const knownOrder = (value) => (Number.isFinite(value) && value >= 0 ? value : Number.MAX_SAFE_INTEGER);
  return paths.map((path, seq) => ({ path, seq })).sort((a, b) => {
    const ac = knownOrder(replayPathCharIndex(a.path));
    const bc = knownOrder(replayPathCharIndex(b.path));
    const aw = knownOrder(replayPathWordIndex(a.path));
    const bw = knownOrder(replayPathWordIndex(b.path));
    const as = replayPathStrokeIndex(a.path);
    const bs = replayPathStrokeIndex(b.path);
    const ar = replayPathRunIndex(a.path);
    const br = replayPathRunIndex(b.path);
    const at = replayPathTimeIndex(a.path);
    const bt = replayPathTimeIndex(b.path);
    const af = replayNumericAttr(a.path, ["data-replay-fragment-index"], Number.MAX_SAFE_INTEGER);
    const bf = replayNumericAttr(b.path, ["data-replay-fragment-index"], Number.MAX_SAFE_INTEGER);
    const ag = replayNumericAttr(a.path, ["data-replay-source-index"], a.seq);
    const bg = replayNumericAttr(b.path, ["data-replay-source-index"], b.seq);
    const ai = idOrder(a.path, a.seq);
    const bi = idOrder(b.path, b.seq);
    return (
      at - bt
      || aw - bw
      || ac - bc
      || as - bs
      || ar - br
      || ag - bg
      || af - bf
      || ai - bi
      || a.seq - b.seq
    );
  }).map((item) => item.path);
}

function orderedSvgRenderableNodes(svgEl) {
  const nodes = Array.from(
    svgEl?.querySelectorAll?.("use,path,line,polyline,polygon,circle,ellipse,rect,image") || []
  );
  const filtered = nodes.filter((node) => {
    if (!node || node.closest("defs")) return false;
    const tag = String(node.tagName || "").toLowerCase();
    if (tag === "rect") {
      const cls = String(node.getAttribute("class") || "");
      if (/debug-char-slot|debug-slot/i.test(cls)) return false;
      const fill = String(node.getAttribute("fill") || "").trim().toLowerCase();
      const widthAttr = String(node.getAttribute("width") || "").trim();
      const heightAttr = String(node.getAttribute("height") || "").trim();
      if ((widthAttr === "100%" || heightAttr === "100%") && fill && fill !== "none") return false;
      const w = Number(widthAttr || 0);
      const h = Number(heightAttr || 0);
      if (Number.isFinite(w) && Number.isFinite(h) && w > 400 && h > 300 && fill && fill !== "none") return false;
    }
    return true;
  });
  const ord = (value, fallback) => {
    const n = Number(value);
    return Number.isFinite(n) && n >= 0 ? n : fallback;
  };
  return filtered
    .map((node, seq) => ({ node, seq }))
    .sort((a, b) => {
      const an = a.node;
      const bn = b.node;
      const ac = ord(an.getAttribute("data-char-index"), Number.MAX_SAFE_INTEGER);
      const bc = ord(bn.getAttribute("data-char-index"), Number.MAX_SAFE_INTEGER);
      const as = ord(an.getAttribute("data-stroke-index"), Number.MAX_SAFE_INTEGER);
      const bs = ord(bn.getAttribute("data-stroke-index"), Number.MAX_SAFE_INTEGER);
      const ao = ord(an.getAttribute("data-embed-order"), Number.MAX_SAFE_INTEGER);
      const bo = ord(bn.getAttribute("data-embed-order"), Number.MAX_SAFE_INTEGER);
      return ac - bc || as - bs || ao - bo || a.seq - b.seq;
    })
    .map((item) => item.node);
}

function prepareRevealNode(node) {
  if (!node) return;
  node.style.animation = "none";
  node.style.opacity = "0";
  node.style.visibility = "hidden";
}

function restoreRevealNode(node) {
  if (!node) return;
  node.style.animation = "none";
  node.style.opacity = "1";
  node.style.visibility = "visible";
}

function queueRevealNode(node, delay, bucket) {
  bucket.push(setTimeout(() => {
    restoreRevealNode(node);
    scheduleOutputAutoScroll(node);
  }, Math.max(0, delay) * 1000));
}

function scheduleEmbeddedImageReveal(nodes, charStartDelayMap, fallbackDelay, bucket) {
  const images = Array.from(nodes || []).filter((node) => String(node?.tagName || "").toLowerCase() === "image");
  if (!images.length) return;
  const knownChars = Array.from(charStartDelayMap.keys()).filter((value) => Number.isFinite(value)).sort((a, b) => a - b);
  images.forEach((node) => {
    prepareRevealNode(node);
    const rawIdx = Number(node.getAttribute("data-char-index"));
    let revealDelay = Number(fallbackDelay || 0);
    if (Number.isFinite(rawIdx) && rawIdx >= 0) {
      if (charStartDelayMap.has(rawIdx)) {
        revealDelay = Number(charStartDelayMap.get(rawIdx) || 0);
      } else {
        const nextIdx = knownChars.find((value) => value >= rawIdx);
        if (Number.isFinite(nextIdx)) {
          revealDelay = Number(charStartDelayMap.get(nextIdx) || revealDelay);
        }
      }
    }
    if (Number.isFinite(rawIdx) && rawIdx >= 0) {
      revealDelay = Math.max(0, revealDelay - 0.06);
    }
    queueRevealNode(node, revealDelay, bucket);
  });
}

function replayDurationSeconds(entry, speed) {
  const len = Math.max(12, Number(entry?.len || 0) || 120);
  if (isExperimentHistoryOutput()) {
    const path = entry?.path || null;
    const hasStrokeIndex = Number.isFinite(Number(path?.getAttribute?.("data-stroke-index")));
    const hasCharIndex = Number.isFinite(Number(path?.getAttribute?.("data-char-index")));
    const coarsePath = !hasStrokeIndex || !hasCharIndex;
    const divisor = coarsePath ? 190 : 260;
    const maxDuration = coarsePath ? 5.2 : 2.4;
    const speedFactor = coarsePath ? 0.55 : 1.0;
    const baseDuration = Math.max(0.12, Math.min(maxDuration, len / divisor));
    return baseDuration / Math.max(0.01, Number(speed || 1) * speedFactor);
  }
  let baseDuration = Math.max(0.12, Math.min(1.65, len / 180));
  if (entry?.fragment && usesCjkFragmentReplay()) {
    baseDuration = Math.max(0.028, Math.min(0.075, len / 520));
  }
  return baseDuration / Math.max(0.01, Number(speed || 1));
}

function nextReplayDelay(currentDelay, currentDuration, overlap) {
  return currentDelay + (currentDuration * overlap);
}

function queueReplayPath(path, delay, duration, filledOnly, bucket) {
  const startMs = Math.max(0, Math.ceil(delay * 1000));
  const endMs = Math.max(0, Math.ceil((delay + duration) * 1000 + 20));
  path.style.visibility = "hidden";
  path.style.opacity = "0";
  path.style.animation = "none";
  const startId = setTimeout(() => {
    path.style.visibility = "visible";
    path.style.animation = "none";
    void path.getBoundingClientRect();
    path.style.opacity = "1";
    if (filledOnly) {
      path.style.strokeDasharray = "none";
      path.style.strokeDashoffset = "0";
      path.style.transition = "none";
      path.style.clipPath = "inset(0 100% 0 0)";
      path.style.webkitClipPath = "inset(0 100% 0 0)";
      void path.getBoundingClientRect();
      path.style.transition = `clip-path ${duration}s linear, -webkit-clip-path ${duration}s linear`;
      path.style.clipPath = "inset(0 0 0 0)";
      path.style.webkitClipPath = "inset(0 0 0 0)";
      scheduleOutputAutoScroll(path);
      return;
    }
    path.style.animation = `draw-stroke ${duration}s linear 0s forwards`;
    scheduleOutputAutoScroll(path);
  }, startMs);
  const endId = setTimeout(() => {
    path.style.visibility = "visible";
    path.style.opacity = "1";
    path.style.animation = "none";
    path.style.strokeDasharray = "none";
    path.style.strokeDashoffset = "0";
    path.style.transition = "none";
    path.style.clipPath = "";
    path.style.webkitClipPath = "";
    if (filledOnly) {
      restoreOriginalPathStyle(path);
    } else {
      path.style.strokeLinecap = "round";
    }
    scheduleOutputAutoScroll(path);
  }, endMs);
  bucket.push(startId, endId);
}

function queueRevealPath(path, delay, filledOnly, bucket) {
  const atMs = Math.max(0, Math.ceil(delay * 1000));
  path.style.visibility = "hidden";
  path.style.opacity = "0";
  path.style.animation = "none";
  const timerId = setTimeout(() => {
    path.style.visibility = "visible";
    path.style.opacity = "1";
    path.style.animation = "none";
    path.style.strokeDasharray = "none";
    path.style.strokeDashoffset = "0";
    path.style.transition = "none";
    path.style.clipPath = "";
    path.style.webkitClipPath = "";
    if (filledOnly) {
      restoreOriginalPathStyle(path);
    } else {
      path.style.strokeLinecap = "round";
    }
    scheduleOutputAutoScroll(path);
  }, atMs);
  bucket.push(timerId);
}

function scheduleOutputAutoScroll(node) {
  if (!node || !els.outputPreview) return;
  if (currentOutputView() !== "svg") return;
  state.outputAutoScrollTarget = node;
  if (state.outputAutoScrollRaf) return;
  state.outputAutoScrollRaf = window.requestAnimationFrame(() => {
    state.outputAutoScrollRaf = null;
    const target = state.outputAutoScrollTarget;
    state.outputAutoScrollTarget = null;
    if (!target || !els.outputPreview) return;
    try {
      const container = els.outputPreview;
      const cRect = container.getBoundingClientRect();
      const nRect = target.getBoundingClientRect();
      if (!Number.isFinite(cRect.top) || !Number.isFinite(nRect.top)) return;
      const currentTop = Number(container.scrollTop || 0);
      const upperPad = Math.max(24, cRect.height * 0.16);
      const lowerPad = Math.max(32, cRect.height * 0.22);
      const visibleTop = cRect.top + upperPad;
      const visibleBottom = cRect.bottom - lowerPad;
      if (nRect.top < visibleTop) {
        container.scrollTop = Math.max(0, currentTop - (visibleTop - nRect.top));
      } else if (nRect.bottom > visibleBottom) {
        container.scrollTop = currentTop + (nRect.bottom - visibleBottom);
      }
    } catch (_err) {
      // Ignore autoscroll failures.
    }
  });
}

function replayPathLength(path) {
  try {
    return Math.max(0, Number(path?.getTotalLength?.() || 0));
  } catch (_err) {
    return 0;
  }
}

function replayAnimationPlan(paths) {
  return paths.map((path) => ({
    path,
    len: replayPathLength(path),
    animate: true,
    fragment: false,
  }));
}

function setReplayPathStatic(path, visible = true) {
  path.style.animation = "none";
  path.style.strokeDasharray = "none";
  path.style.strokeDashoffset = "0";
  path.style.opacity = visible ? "1" : "0";
  path.style.visibility = visible ? "visible" : "hidden";
  if (visible) path.style.strokeLinecap = "round";
}

function prepareReplayEntry(entry) {
  const path = entry.path;
  restoreOriginalPathStyle(path);
  const fill = effectiveSvgPresentationValue(path, "fill");
  const stroke = effectiveSvgPresentationValue(path, "stroke");
  const filledOnly = shouldReplayAsFilledPath(path, fill.toLowerCase(), stroke.toLowerCase());
  Object.assign(path.dataset, {
    origFill: fill,
    origStroke: stroke,
    origStrokeWidth: (path.getAttribute("stroke-width") || "").trim(),
    origLinecap: path.style.strokeLinecap || "",
    origLinejoin: path.style.strokeLinejoin || "",
  });
  if (!filledOnly && (!stroke || stroke.toLowerCase() === "none")) {
    path.setAttribute("stroke", "black");
    path.setAttribute("stroke-width", effectiveSvgPresentationValue(path, "stroke-width") || "1.8");
    if (!fill || fill.toLowerCase() === "none") path.setAttribute("fill", "none");
  }
  prepareReplayPath(path, filledOnly, Math.max(12, Number(entry.len || 0) || 120));
  return filledOnly;
}

function runStrokeReplay(paths, bucket, charStartDelayMap = null) {
  const plan = replayAnimationPlan(paths);
  const speed = replaySpeedValue();
  const overlap = strokeReplayOverlap();
  let delay = 0;
  let pending = [];
  const flush = () => {
    pending.forEach(({ path, filledOnly }) => queueRevealPath(path, delay, filledOnly, bucket));
    pending = [];
  };
  plan.forEach((entry, index) => {
    const path = entry.path;
    const charIndex = replayPathCharIndex(path);
    if (charStartDelayMap && charIndex >= 0 && !charStartDelayMap.has(charIndex)) {
      charStartDelayMap.set(charIndex, delay);
    }
    const filledOnly = prepareReplayEntry(entry);
    if (!entry.animate) {
      pending.push({ path, filledOnly });
      return;
    }
    const duration = replayDurationSeconds(entry, speed);
    queueReplayPath(path, delay, duration, filledOnly, bucket);
    const next = plan.slice(index + 1).find((item) => item.animate);
    delay = nextReplayDelay(delay, duration, overlap);
    if (!next || replayPathGroupKey(path, -1) !== replayPathGroupKey(next.path, -2)) flush();
  });
  flush();
  return delay;
}

function playStrokeSequence(svgEl) {
  if (!svgEl) return 0;
  clearReplayTimerBucket();
  const paths = orderedSvgPaths(svgEl);
  const images = orderedSvgRenderableNodes(svgEl).filter((node) => String(node?.tagName || "").toLowerCase() === "image");
  const charStartDelayMap = new Map();
  const delay = runStrokeReplay(paths, state.replayTimers, charStartDelayMap);
  scheduleEmbeddedImageReveal(images, charStartDelayMap, delay, state.replayTimers);
  return delay;
}

function playGlyphSequence(svgEl) {
  if (!svgEl) return 0;
  if (state.replayTimers.length) {
    state.replayTimers.forEach((id) => clearTimeout(id));
    state.replayTimers = [];
  }
  const nodes = orderedSvgRenderableNodes(svgEl);
  if (!nodes.length) return 0;
  const speed = replaySpeedValue();
  nodes.forEach((node) => prepareRevealNode(node));
  let delay = 0;
  const step = Math.max(0.02, 0.09 / Math.max(0.01, speed));
  nodes.forEach((node) => {
    queueRevealNode(node, delay, state.replayTimers);
    const tag = String(node.tagName || "").toLowerCase();
    delay += tag === "use" ? step : Math.max(0.008, step * 0.7);
  });
  return delay;
}

function clearReplayTimerBucket() {
  state.replayTimers.forEach((id) => clearTimeout(id));
  state.replayTimers.length = 0;
}
function isBlankSeedSvg(svgEl) {
  if (!svgEl) return true;
  const paths = svgEl.querySelectorAll("path");
  if (paths.length) return false;
  const dims = svgViewportSizeFromText(svgEl.outerHTML || "", null);
  if (dims && Number(dims.width) <= 2 && Number(dims.height) <= 2) return true;
  const rects = Array.from(svgEl.querySelectorAll("rect"));
  if (!rects.length) return true;
  const nonTrivialRect = rects.some((rect) => {
    const cls = String(rect.getAttribute("class") || "");
    if (/debug-char-slot|debug-slot/i.test(cls)) return true;
    const w = Number(rect.getAttribute("width") || 0);
    const h = Number(rect.getAttribute("height") || 0);
    return Number.isFinite(w) && Number.isFinite(h) && (w > 2 || h > 2);
  });
  return !nonTrivialRect;
}

async function renderSvgPreviewWithMode(svgUrl, mode = "all", completedChars = null) {
  const prevSvg = els.outputPreview.querySelector("svg");
  const prevPathCount = prevSvg ? orderedSvgPaths(prevSvg).length : 0;
  const res = await fetch(outputCacheBustUrl(svgUrl));
  if (!res.ok) {
    throw new Error(`Preview fetch failed (${res.status})`);
  }
  const rawSvgText = await res.text();
  const rawPaperBg = paperBgFromSvgMarkup(rawSvgText);
  if (rawPaperBg) {
    els.outputPreview.dataset.paperBg = rawPaperBg;
    state.sourcePaperBg = rawPaperBg;
  }
  const svgText = ensureSvgViewBox(preprocessOutputSvgText(rawSvgText, svgUrl));
  if (!/<svg[\s>]/i.test(svgText)) {
    throw new Error("Preview response is not SVG.");
  }
  const temp = document.createElement("div");
  temp.innerHTML = svgText;
  const svgEl = temp.querySelector("svg");
  if (!svgEl) return;
  if (isBlankSeedSvg(svgEl) && prevSvg) return;
  const embeddedGridAsset = shouldUseEmbeddedDebugOutput(svgUrl) || (effectiveOutputGridEnabled() && isEmbeddedOutputGridAsset(svgUrl));
  const debugAssetShown = shouldUseEmbeddedDebugOutput(svgUrl);
  const useBasedReplay = false;
  if (mode === "all" || mode === "new") {
    orderedSvgPaths(svgEl).forEach((path) => {
      path.style.animation = "none";
      path.style.strokeDasharray = "none";
      path.style.strokeDashoffset = "0";
      path.style.opacity = "0";
      path.style.visibility = "hidden";
    });
    if (!useBasedReplay) {
      orderedSvgRenderableNodes(svgEl).forEach((node) => {
        if (String(node?.tagName || "").toLowerCase() === "image") prepareRevealNode(node);
      });
    }
    if (useBasedReplay) {
      orderedSvgRenderableNodes(svgEl).forEach((node) => {
        prepareRevealNode(node);
      });
    }
  } else if (mode === "none" && useBasedReplay && Number(completedChars || 0) <= 0) {
    orderedSvgRenderableNodes(svgEl).forEach((node) => {
      prepareRevealNode(node);
    });
  }
  els.outputPreview.innerHTML = "";
  els.outputPreview.dataset.embeddedGrid = embeddedGridAsset ? "1" : "0";
  els.outputPreview.dataset.debugAsset = debugAssetShown ? "1" : "0";
  if (isOutputStrokeMode()) {
    svgEl.style.padding = "0";
  }
  els.outputPreview.appendChild(svgEl);
  syncImageOutputCanvasStyle(svgEl);
  if (isOutputStrokeMode() && state.outputGridEnabled && !embeddedGridAsset) {
    if (!updateGridGuideLines(els.outputPreview, true)) {
      await seedOutputGuidesFromDebugAsset(true);
    }
  }
  if (isOutputStrokeMode()) {
    applyOutputGridState();
  }
  if (mode === "all") {
    const animDuration = useBasedReplay ? playGlyphSequence(svgEl) : playStrokeSequence(svgEl);
    state.outputLastAnimDuration = Number(animDuration || 0);
    applyMyOutputSlotVisibility(svgEl, "all", completedChars, animDuration);
    return;
  }
  if (mode === "new") {
    if (useBasedReplay) {
      const animDuration = playGlyphSequence(svgEl);
      applyMyOutputSlotVisibility(svgEl, "all", completedChars, animDuration);
      state.outputLastAnimDuration = Number(animDuration || 0);
      return;
    }
    clearReplayTimerBucket();
    const paths = orderedSvgPaths(svgEl);
    const start = Math.max(0, Math.min(paths.length, prevPathCount));
    paths.slice(0, start).forEach((path) => setReplayPathStatic(path));
    const delay = runStrokeReplay(paths.slice(start), state.replayTimers);
    applyMyOutputSlotVisibility(svgEl, "new", completedChars, delay);
    state.outputLastAnimDuration = Number(delay || 0);
    return;
  }

  clearReplayTimerBucket();
  setSvgStatic(svgEl);
  applyMyOutputSlotVisibility(svgEl, "none", completedChars, 0);
  state.outputLastAnimDuration = 0;
}

function setSvgStatic(svgEl) {
  if (!svgEl) return;
  restoreReplayExpandedPaths(svgEl);
  const paths = Array.from(svgEl.querySelectorAll("path"));
  paths.forEach((path) => {
    restoreOriginalPathStyle(path);
    path.style.animation = "none";
    path.style.strokeDasharray = "none";
    path.style.strokeDashoffset = "0";
    path.style.transition = "none";
    path.style.clipPath = "";
    path.style.webkitClipPath = "";
    path.style.opacity = "1";
    path.style.visibility = "visible";
    path.style.strokeLinecap = "round";
  });
  orderedSvgRenderableNodes(svgEl).forEach((node) => {
    restoreRevealNode(node);
  });
}

function isEmbeddedOutputGridAsset(svgUrl = "") {
  const url = String(svgUrl || "").toLowerCase();
  return /(?:_paper_grid\.svg|_debug\.svg)(?:\?|$)/.test(url);
}

function isDebugOutputSvgAsset(svgUrl = "") {
  return /(?:_debug\.svg)(?:\?|$)/i.test(String(svgUrl || ""));
}

function shouldUseEmbeddedDebugOutput(svgUrl = "") {
  if (!isOutputStrokeMode()) return false;
  if (!isDebugOutputSvgAsset(svgUrl)) return false;
  return currentOutputView() === "debug" || !!state.outputGridEnabled;
}

function clearPreviewInlineStyles(containerEl, svgEl = null) {
  if (containerEl) {
    containerEl.style.aspectRatio = "";
    containerEl.style.height = "";
    containerEl.style.minHeight = "";
    containerEl.style.maxHeight = "";
    containerEl.style.overflow = "";
    containerEl.style.overflowX = "";
    containerEl.style.overflowY = "";
    containerEl.style.scrollBehavior = "";
    containerEl.style.backgroundColor = "";
    containerEl.style.backgroundImage = "";
    containerEl.style.backgroundSize = "";
    containerEl.style.backgroundPosition = "";
    containerEl.style.backgroundRepeat = "";
  }
  if (svgEl) {
    svgEl.style.width = "";
    svgEl.style.maxWidth = "";
    svgEl.style.setProperty("height", "", "important");
    svgEl.style.padding = "";
    svgEl.style.margin = "";
    svgEl.style.display = "";
  }
}

function cssPxValue(value, fallback = 0) {
  const parsed = Number.parseFloat(String(value || "").trim());
  return Number.isFinite(parsed) ? parsed : fallback;
}

function rootCssPxVar(name, fallback = 0) {
  try {
    return cssPxValue(getComputedStyle(document.documentElement).getPropertyValue(name), fallback);
  } catch (_err) {
    return fallback;
  }
}

function previewBoxChromePx(containerEl) {
  try {
    const style = getComputedStyle(containerEl);
    return (
      cssPxValue(style.paddingTop)
      + cssPxValue(style.paddingBottom)
      + cssPxValue(style.borderTopWidth)
      + cssPxValue(style.borderBottomWidth)
    );
  } catch (_err) {
    return 0;
  }
}

function previewContentWidthPx(containerEl) {
  try {
    const style = getComputedStyle(containerEl);
    const horizontalChrome = cssPxValue(style.paddingLeft) + cssPxValue(style.paddingRight);
    return Math.max(1, Number(containerEl.clientWidth || 0) - horizontalChrome);
  } catch (_err) {
    return Math.max(1, Number(containerEl?.clientWidth || 0));
  }
}

function availablePreviewHeightPx(containerEl) {
  const fallback = Math.max(260, rootCssPxVar("--preview-max-height", 260));
  try {
    const rect = containerEl.getBoundingClientRect();
    const viewportH = Number(window.innerHeight || document.documentElement?.clientHeight || 0);
    if (!Number.isFinite(viewportH) || viewportH <= 0) return fallback;
    return Math.max(160, viewportH - Number(rect.top || 0) - 24);
  } catch (_err) {
    return fallback;
  }
}

function svgDisplaySizeFromElement(svgEl, fallback = null) {
  if (!svgEl) return fallback;
  const attrW = _parseSvgLength(svgEl.getAttribute("width"));
  const attrH = _parseSvgLength(svgEl.getAttribute("height"));
  if (attrW !== null && attrH !== null && attrW > 0 && attrH > 0) {
    return { width: attrW, height: attrH };
  }
  const vb = String(svgEl.getAttribute("viewBox") || "").trim();
  if (vb) {
    const parts = vb.split(/[\s,]+/).map((v) => Number(v)).filter((v) => Number.isFinite(v));
    if (parts.length >= 4 && parts[2] > 0 && parts[3] > 0) {
      return { width: Number(parts[2]), height: Number(parts[3]) };
    }
  }
  return fallback;
}

function applyAdaptiveOutputPreviewSize(containerEl, intrinsicSize, options = {}) {
  if (!containerEl || !intrinsicSize) return false;
  const intrinsicW = Number(intrinsicSize.width || 0);
  const intrinsicH = Number(intrinsicSize.height || 0);
  if (!Number.isFinite(intrinsicW) || !Number.isFinite(intrinsicH) || intrinsicW <= 0 || intrinsicH <= 0) {
    return false;
  }
  const contentW = previewContentWidthPx(containerEl);
  const scale = Math.min(1, contentW / Math.max(1, intrinsicW));
  const desiredHeight = Math.ceil((intrinsicH * scale) + previewBoxChromePx(containerEl));
  const availableHeight = availablePreviewHeightPx(containerEl);
  const targetHeight = Math.min(desiredHeight, availableHeight);
  const shouldScroll = desiredHeight > targetHeight + 2;
  containerEl.style.height = `${targetHeight}px`;
  containerEl.style.minHeight = `${targetHeight}px`;
  containerEl.style.maxHeight = `${targetHeight}px`;
  containerEl.style.overflow = shouldScroll ? "auto" : "hidden";
  containerEl.style.overflowX = "hidden";
  containerEl.style.overflowY = shouldScroll ? "auto" : "hidden";
  return true;
}

function applyNaturalOutputPreviewLayout(containerEl, svgEl) {
  if (!containerEl || !svgEl) return;
  containerEl.style.aspectRatio = "";
  const intrinsicSize = svgDisplaySizeFromElement(svgEl, null);
  if (!applyAdaptiveOutputPreviewSize(containerEl, intrinsicSize)) {
    containerEl.style.minHeight = "var(--preview-min-height, 260px)";
    containerEl.style.maxHeight = "var(--preview-max-height, 260px)";
    containerEl.style.overflow = "auto";
    containerEl.style.overflowX = "hidden";
    containerEl.style.overflowY = "auto";
  }
  containerEl.style.scrollBehavior = "";
  containerEl.style.backgroundImage = "";
  svgEl.setAttribute("preserveAspectRatio", svgEl.getAttribute("preserveAspectRatio") || "xMinYMin meet");
  svgEl.style.width = intrinsicSize ? `${intrinsicSize.width}px` : "auto";
  svgEl.style.maxWidth = "100%";
  svgEl.style.setProperty("height", "auto", "important");
  svgEl.style.padding = "0";
  svgEl.style.margin = "0";
  svgEl.style.display = "block";
}

function syncNaturalOutputPreviewLayout() {
  if (!els.outputPreview) return;
  const svg = els.outputPreview.querySelector("svg");
  if (svg) {
    applyNaturalOutputPreviewLayout(els.outputPreview, svg);
    return;
  }
  const image = els.outputPreview.querySelector("img");
  if (image?.naturalWidth && image?.naturalHeight) {
    applyAdaptiveOutputPreviewSize(els.outputPreview, { width: image.naturalWidth, height: image.naturalHeight });
  }
}

function svgDisplaySizeFromText(svgText, fallback = null) {
  const text = String(svgText || "");
  const m = text.match(/<svg\b[^>]*>/i);
  if (!m) return fallback;
  const openTag = String(m[0] || "");
  const wMatch = openTag.match(/\bwidth\s*=\s*["']\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*["']/i);
  const hMatch = openTag.match(/\bheight\s*=\s*["']\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*["']/i);
  if (wMatch && hMatch) {
    const width = Number(wMatch[1]);
    const height = Number(hMatch[1]);
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
      return { width, height };
    }
  }
  const vb = openTag.match(/\bviewBox\s*=\s*["']\s*([0-9.+-]+)[\s,]+([0-9.+-]+)[\s,]+([0-9.+-]+)[\s,]+([0-9.+-]+)\s*["']/i);
  if (vb) {
    const width = Number(vb[3]);
    const height = Number(vb[4]);
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
      return { width, height };
    }
  }
  return fallback;
}

function outputCanvasSize(data = state.lastOutputData) {
  const canvas = data?.canvas || {};
  const width = Number(canvas.width || data?.canvas_width || 0);
  const height = Number(canvas.height || data?.canvas_height || 0);
  return Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0
    ? { width, height }
    : null;
}

async function renderPngPreview(url, urls = {}) {
  if (!els.outputPreview) return;
  const trimmed = String(url || "").trim();
  if (!trimmed) {
    renderOutputTextContent("PNG output is not available for this run.");
    return;
  }
  let svgDisplaySize = outputCanvasSize();
  const svgUrl = plainOutputSvgUrl(urls || state.lastOutputData?.urls || {});
  if (!svgDisplaySize && svgUrl) {
    try {
      const svgText = await fetchOutputText(svgUrl, { useCache: false });
      svgDisplaySize = svgDisplaySizeFromText(svgText, null);
    } catch (_err) {
      svgDisplaySize = null;
    }
  }
  clearPreviewInlineStyles(els.outputPreview);
  els.outputPreview.innerHTML = "";
  els.outputPreview.classList.remove("output-text-view", "raw-svg-view");
  els.outputPreview.dataset.embeddedGrid = "0";
  els.outputPreview.dataset.debugAsset = "0";
  const appliedAdaptiveSize = applyAdaptiveOutputPreviewSize(els.outputPreview, svgDisplaySize);
  if (!appliedAdaptiveSize) {
    els.outputPreview.style.minHeight = "var(--preview-min-height, 260px)";
    els.outputPreview.style.maxHeight = "var(--preview-max-height, 260px)";
    els.outputPreview.style.overflow = "auto";
    els.outputPreview.style.overflowX = "hidden";
    els.outputPreview.style.overflowY = "auto";
  }
  const img = document.createElement("img");
  img.src = outputCacheBustUrl(trimmed);
  img.alt = "Generated PNG preview";
  img.loading = "eager";
  img.decoding = "sync";
  img.style.display = "block";
  img.style.width = svgDisplaySize ? `${svgDisplaySize.width}px` : "auto";
  img.style.maxWidth = "100%";
  img.style.height = "auto";
  img.style.maxHeight = "none";
  img.style.margin = "0";
  img.style.objectFit = "contain";
  if (!appliedAdaptiveSize) {
    img.addEventListener("load", () => {
      applyAdaptiveOutputPreviewSize(els.outputPreview, {
        width: img.naturalWidth,
        height: img.naturalHeight,
      });
    }, { once: true });
  }
  els.outputPreview.appendChild(img);
}

function svgLayerSize(value, viewport) {
  const raw = String(value || "").trim();
  if (raw.endsWith("%")) {
    const percent = Number.parseFloat(raw);
    return Number.isFinite(percent) ? viewport * percent / 100 : null;
  }
  return _parseSvgLength(raw);
}

function svgViewBoxSize(svgEl, fallback = null) {
  const values = String(svgEl?.getAttribute("viewBox") || "")
    .trim()
    .split(/[\s,]+/)
    .map(Number);
  return values.length >= 4 && values[2] > 0 && values[3] > 0
    ? { width: values[2], height: values[3] }
    : fallback;
}

function isGridPaperLayer(node, size) {
  if (!node) return false;
  const attrs = Array.from(node.attributes || []).map((attr) => `${attr.name}=${attr.value}`).join(" ");
  if (/\b(?:paper|background|page-fill|canvas-fill)\b/i.test(attrs)) return true;
  if (!size) return false;
  if (!/^(rect|image)$/i.test(node.tagName || "")) return false;
  const width = svgLayerSize(node.getAttribute("width"), size.width);
  const height = svgLayerSize(node.getAttribute("height"), size.height);
  return Number.isFinite(width) && Number.isFinite(height)
    && width >= size.width * 0.98 && height >= size.height * 0.98;
}

function prepareGridSvgLayers(svgEl) {
  // The preview shell supplies paper and grid, leaving every ink layer above it.
  svgEl.style.setProperty("background", "transparent", "important");
  svgEl.style.setProperty("background-color", "transparent", "important");
  svgEl.style.setProperty("background-image", "none", "important");
  // SVG child geometry uses the viewBox, not the rendered width/height attributes.
  const size = svgViewBoxSize(svgEl, svgDisplaySizeFromElement(svgEl, null));
  Array.from(svgEl.querySelectorAll("*"))
    .filter((node) => !/\bdebug-(?:char-)?slot\b/i.test(String(node.getAttribute("class") || "")))
    .filter((node) => isGridPaperLayer(node, size))
    .forEach((node) => node.style.setProperty("display", "none", "important"));
  const overlay = svgEl.querySelector("g.debug-overlay");
  const ink = svgEl.querySelector("g.handwriting, g.ink");
  if (overlay && ink) svgEl.insertBefore(overlay, ink);
}

function preprocessOutputSvgText(svgText, svgUrl = "") {
  if (!isOutputStrokeMode()) return normalizeSvgMarkupNamespaces(svgText);
  const debugView = currentOutputView() === "debug";
  const shellGrid = debugView || effectiveOutputGridEnabled();
  if (!debugView && (shouldUseEmbeddedDebugOutput(svgUrl)
    || (effectiveOutputGridEnabled() && isEmbeddedOutputGridAsset(svgUrl)))) {
    return normalizeSvgMarkupNamespaces(svgText);
  }
  let out = normalizeSvgMarkupNamespaces(svgText);
  out = out.replace(/<line\b[^>]*\bstroke=(["'])(?:#e9e6dd|#ece9e2)\1[^>]*>\s*/gi, "");
  out = out.replace(/<line\b[^>]*\bclass=(["'])[^"']*debug-guide[^"']*\1[^>]*>\s*/gi, "");
  if (shellGrid) {
    const temp = document.createElement("div");
    temp.innerHTML = ensureSvgViewBox(out);
    const svgEl = temp.querySelector("svg");
    if (svgEl) {
      prepareGridSvgLayers(svgEl);
      out = svgEl.outerHTML;
    }
  } else if (!effectiveOutputGridEnabled()) {
    out = out.replace(/(<rect\b[^>]*\bfill=)(["'])white\2([^>]*>)/i, '$1$2none$2$3');
  }
  return out;
}

function paperBgFromSvgElement(svgEl) {
  if (!svgEl) return "";
  const metadataBg = Array.from(svgEl.attributes || [])
    .find((attr) => /^data-.*-paper-bg$/i.test(String(attr.name || "")))?.value;
  const rootBg = String(metadataBg || svgEl.style?.backgroundColor || "").trim();
  if (rootBg && rootBg !== "transparent") return rootBg;
  const paperRect = Array.from(svgEl?.querySelectorAll?.("rect") || []).find((rect) => {
    const fill = String(rect.getAttribute("fill") || "").trim();
    if (!fill || fill === "none" || /^url\(/i.test(fill)) return false;
    const cls = String(rect.getAttribute("class") || "");
    if (/debug-char-slot|debug-slot/i.test(cls)) return false;
    const w = Number(rect.getAttribute("width") || 0);
    const h = Number(rect.getAttribute("height") || 0);
    return Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0;
  });
  return paperRect ? String(paperRect.getAttribute("fill") || "").trim() : "";
}

function paperBgFromSvgMarkup(svgText) {
  try {
    const temp = document.createElement("div");
    temp.innerHTML = ensureSvgViewBox(svgText);
    return paperBgFromSvgElement(temp.querySelector("svg"));
  } catch (_err) {
    return "";
  }
}

function syncImageOutputCanvasStyle(svgEl) {
  if (!els.outputPreview) return;
  clearPreviewInlineStyles(els.outputPreview, svgEl);
  applyNaturalOutputPreviewLayout(els.outputPreview, svgEl);
  const paperBg = paperBgFromSvgElement(svgEl) || String(els.outputPreview.dataset.paperBg || "").trim() || String(state.sourcePaperBg || "").trim();
  els.outputPreview.dataset.paperBg = paperBg || "";
  els.outputPreview.style.backgroundColor = paperBg || "";
}

async function setOutput(data, options = {}) {
  const replayMode = (options && options.replayMode) ? options.replayMode : "all";
  const completedChars = (options && options.completedChars !== undefined) ? options.completedChars : null;
  const refreshHistory = options?.refreshHistory !== false;
  const renderToken = ++state.outputRenderToken;
  const shouldSyncSourceControls = true;
  updateCachedHistoryItem(data);
  state.lastOutputData = data || null;
  syncGenerateButtonLabel();
  state.lastOutputCompletedChars = completedChars;
  state.outputAssetRevision = String(data?.asset_version || data?.updated_at || Date.now());
  state.outputTextCache.clear();
  updateOutputTabLinks(data);
  await renderSelectedOutputView(data, {
    replayMode: replayMode === "new_then_all" ? "all" : replayMode,
    completedChars,
  }, renderToken);
  if (isStaleOutputRender(renderToken)) return;
  if (shouldSyncSourceControls) {
    void syncSourceControlsFromGeneratedOutput(data, false);
  }
  applyOutputGridState();
  setStatus(data.summary || "Done.");
  if (refreshHistory) {
    const historySource = isExperimentHistoryOutput(data) ? normalizeHistorySource(data?.history_source) : "results";
    await loadGeneratedHistory({ source: historySource, selectOutPrefix: currentOutputResultBase(data), silent: true });
  }
}

function applyLiveLinks(urls) {
  if (!urls) return;
  updateOutputTabLinks(urls);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function normalizeSvgMarkupNamespaces(svgText) {
  let text = String(svgText || "");
  if (!text) return text;
  if (!/[A-Za-z_][\w.-]*:svg\b/i.test(text) && !/[A-Za-z_][\w.-]*:href\s*=/i.test(text)) {
    return text;
  }
  text = text.replace(/(<\/?)([A-Za-z_][\w.-]*:)(?=[A-Za-z_][\w.-]*\b)/g, "$1");
  text = text.replace(/\sxmlns:([A-Za-z_][\w.-]*)=(['"])http:\/\/www\.w3\.org\/2000\/svg\2/gi, "");
  text = text.replace(/\sxmlns:([A-Za-z_][\w.-]*)=(['"])http:\/\/www\.w3\.org\/1999\/xlink\2/gi, ' xmlns:xlink=$2http://www.w3.org/1999/xlink$2');
  text = text.replace(/\s([A-Za-z_][\w.-]*:href)\s*=/gi, " xlink:href=");
  text = text.replace(/<svg\b(?![^>]*\bxmlns=)/i, '<svg xmlns="http://www.w3.org/2000/svg"');
  return text;
}

function ensureSvgViewBox(svgText) {
  const text = normalizeSvgMarkupNamespaces(svgText);
  const m = text.match(/<svg\b[^>]*>/i);
  if (!m) return text;
  const openTag = m[0];
  if (/\bviewBox\s*=/.test(openTag)) return text;
  const wMatch = openTag.match(/\bwidth\s*=\s*["']\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*["']/i);
  const hMatch = openTag.match(/\bheight\s*=\s*["']\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*["']/i);
  if (!wMatch || !hMatch) return text;
  const w = Number(wMatch[1]);
  const h = Number(hMatch[1]);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) return text;
  let patchedTag = openTag.replace(/>$/, ` viewBox="0 0 ${w} ${h}">`);
  if (!/\bpreserveAspectRatio\s*=/.test(patchedTag)) {
    patchedTag = patchedTag.replace(/>$/, ' preserveAspectRatio="xMinYMin meet">');
  }
  return text.replace(openTag, patchedTag);
}

function resetOutputPreviewState(clearContent = true) {
  if (state.outputAutoScrollRaf) {
    cancelAnimationFrame(state.outputAutoScrollRaf);
    state.outputAutoScrollRaf = null;
  }
  state.outputAutoScrollTarget = null;
  clearReplayTimerBucket();
  if (els.outputPreview) els.outputPreview.dataset.gridGuideLocked = "0";
  if (els.outputPreview) els.outputPreview.dataset.outputGuideSeedKey = "";
  if (els.outputPreview) els.outputPreview.dataset.paperBg = "";
  if (els.outputPreview) els.outputPreview.style.backgroundColor = "";
  if (els.outputPreview) els.outputPreview.style.aspectRatio = "";
  if (els.outputPreview) els.outputPreview.style.minHeight = "";
  if (els.outputPreview) els.outputPreview.style.overflow = "";
  if (els.outputPreview) els.outputPreview.classList.remove("output-error-view");
  state.outputPrevCompletedChars = 0;
  state.outputLastAnimDuration = 0;
  state.lastOutputData = null;
  state.lastOutputCompletedChars = null;
  if (!clearContent) return;
  if (els.outputPreview) els.outputPreview.innerHTML = "";
}

function debugSlotGroups(svgEl) {
  if (!svgEl) return [];
  const groups = new Map();
  const rects = Array.from(svgEl.querySelectorAll(".debug-char-slot"));
  const labels = Array.from(svgEl.querySelectorAll(".debug-char-label"));
  rects.forEach((el) => {
    const order = Number(el.getAttribute("data-char-order") || -1);
    if (!Number.isFinite(order) || order < 0) return;
    const g = groups.get(order) || { order, rect: null, label: null };
    g.rect = el;
    groups.set(order, g);
  });
  labels.forEach((el) => {
    const order = Number(el.getAttribute("data-char-order") || -1);
    if (!Number.isFinite(order) || order < 0) return;
    const g = groups.get(order) || { order, rect: null, label: null };
    g.label = el;
    groups.set(order, g);
  });
  return Array.from(groups.values()).sort((a, b) => a.order - b.order);
}

function setDebugSlotsVisible(svgEl, visibleCount) {
  const groups = debugSlotGroups(svgEl);
  const n = Math.max(0, Number(visibleCount || 0));
  groups.forEach((g, idx) => {
    const show = idx < n;
    if (g.rect) g.rect.style.opacity = show ? "1" : "0";
    if (g.label) g.label.style.opacity = show ? "1" : "0";
  });
}

function revealDebugSlot(svgEl, order) {
  const groups = debugSlotGroups(svgEl);
  const ord = Number(order);
  groups.forEach((g) => {
    if (g.order !== ord) return;
    if (g.rect) g.rect.style.opacity = "1";
    if (g.label) g.label.style.opacity = "1";
  });
}


function _parseSvgLength(value) {
  const raw = String(value || "").trim();
  if (!/^[-+]?(?:\d*\.\d+|\d+)(?:px)?$/i.test(raw)) return null;
  const n = Number.parseFloat(raw);
  return Number.isFinite(n) ? n : null;
}

function _svgViewportHeight(svgEl) {
  if (!svgEl) return null;
  const vb = String(svgEl.getAttribute("viewBox") || "").trim();
  if (vb) {
    const parts = vb.split(/[\s,]+/).map((v) => Number(v)).filter((v) => Number.isFinite(v));
    if (parts.length >= 4 && parts[3] > 0) return Number(parts[3]);
  }
  const attrH = _parseSvgLength(svgEl.getAttribute("height"));
  if (attrH !== null && attrH > 0) return attrH;
  try {
    const b = svgEl.getBBox();
    if (Number.isFinite(b.height) && b.height > 0) return Number(b.height);
  } catch (_err) {
    // Ignore SVG bbox failures.
  }
  return null;
}

function _svgViewportMinY(svgEl) {
  const parts = String(svgEl?.getAttribute?.("viewBox") || "")
    .trim()
    .split(/[\s,]+/)
    .map((value) => Number(value));
  return parts.length >= 4 && parts.every((value) => Number.isFinite(value))
    ? Number(parts[1])
    : 0;
}

function _quantileSorted(sortedValues, q) {
  if (!Array.isArray(sortedValues) || !sortedValues.length) return null;
  const qq = Math.max(0, Math.min(1, Number(q)));
  const idx = (sortedValues.length - 1) * qq;
  const lo = Math.floor(idx);
  const hi = Math.min(sortedValues.length - 1, Math.ceil(idx));
  const frac = idx - lo;
  const a = Number(sortedValues[lo]);
  const b = Number(sortedValues[hi]);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return a + ((b - a) * frac);
}

function _pathBoundsInContainerPx(containerEl, svgEl) {
  if (!containerEl || !svgEl) return null;
  const containerRect = containerEl.getBoundingClientRect();
  const yMins = [];
  const yMaxs = [];
  Array.from(svgEl.querySelectorAll("path, circle, ellipse, line, polyline, polygon"))
    .filter((node) => !isSvgInkBackgroundNode(node))
    .forEach((node) => {
      try {
        const rect = node.getBoundingClientRect();
        if (!Number.isFinite(rect.top) || !Number.isFinite(rect.bottom) || rect.bottom <= rect.top) return;
        yMins.push(Number(rect.top) - Number(containerRect.top));
        yMaxs.push(Number(rect.bottom) - Number(containerRect.top));
      } catch (_err) {
        // Ignore invalid geometry.
      }
    });
  if (!yMins.length || !yMaxs.length) return null;
  const yMin = Math.min(...yMins);
  const yMaxRaw = Math.max(...yMaxs);
  if (!Number.isFinite(yMin) || !Number.isFinite(yMaxRaw) || yMaxRaw <= yMin) return null;

  // Ignore descender outliers (e.g., y/j/g tails) so baseline letters touch bottom guide.
  let yMaxCore = yMaxRaw;
  if (yMaxs.length >= 4) {
    const sorted = yMaxs.slice().sort((a, b) => a - b);
    const median = _quantileSorted(sorted, 0.5);
    const absDev = sorted
      .map((v) => Math.abs(Number(v) - Number(median)))
      .filter((v) => Number.isFinite(v))
      .sort((a, b) => a - b);
    const mad = _quantileSorted(absDev, 0.5);
    if (Number.isFinite(median) && Number.isFinite(mad) && mad > 0) {
      const upper = Number(median) + (Number(mad) * 2.5);
      const core = sorted.filter((v) => Number(v) <= upper);
      if (core.length >= 2) {
        yMaxCore = Number(core[core.length - 1]);
      } else {
        yMaxCore = Number(_quantileSorted(sorted, 0.68) ?? yMaxRaw);
      }
    } else {
      yMaxCore = Number(_quantileSorted(sorted, 0.68) ?? yMaxRaw);
    }
  }

  return {
    yMin,
    yMax: yMaxCore,
    yMaxRaw,
  };
}

function _slotBoundsInContainerPx(containerEl, svgEl) {
  if (!containerEl || !svgEl) return null;
  const slots = Array.from(svgEl.querySelectorAll(".debug-char-slot"));
  if (!slots.length) return null;
  const containerRect = containerEl.getBoundingClientRect();
  const tops = [];
  const bottoms = [];
  slots.forEach((slot) => {
    try {
      const rect = slot.getBoundingClientRect();
      if (!Number.isFinite(rect.top) || !Number.isFinite(rect.bottom) || rect.bottom <= rect.top) return;
      tops.push(Number(rect.top) - Number(containerRect.top));
      bottoms.push(Number(rect.bottom) - Number(containerRect.top));
    } catch (_err) {
      // Ignore invalid slot geometry.
    }
  });
  if (!tops.length || !bottoms.length) return null;
  const sortedTops = tops.slice().sort((a, b) => a - b);
  const sortedBottoms = bottoms.slice().sort((a, b) => a - b);
  const yMin = Number(_quantileSorted(sortedTops, 0.08) ?? sortedTops[0]);
  const yMax = Number(_quantileSorted(sortedBottoms, 0.58) ?? _quantileSorted(sortedBottoms, 0.5) ?? sortedBottoms[sortedBottoms.length - 1]);
  const yMaxRaw = Number(_quantileSorted(sortedBottoms, 0.82) ?? sortedBottoms[sortedBottoms.length - 1]);
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax) || yMax <= yMin) return null;
  return { yMin, yMax, yMaxRaw };
}

function _guideRectEntriesInContainerPx(containerEl) {
  if (!containerEl) return [];
  const containerRect = containerEl.getBoundingClientRect();
  const semanticSelector = "g.char, g.word, g[data-char-index], g[data-word-index]";
  const semantic = Array.from(containerEl.querySelectorAll(semanticSelector)).filter((node) => {
    const parentSemantic = node.parentElement?.closest?.(semanticSelector);
    return !parentSemantic || !containerEl.contains(parentSemantic);
  });
  const debugNodes = Array.from(containerEl.querySelectorAll(".debug-char-slot, .edit-box"));
  const inkNodes = Array.from(
    containerEl.querySelectorAll("path, circle, ellipse, line, polyline, polygon"),
  ).filter((node) => !isSvgInkBackgroundNode(node));
  const nodes = semantic.length ? semantic : (inkNodes.length ? inkNodes : debugNodes);
  return nodes.map((node) => {
    try {
      const rect = node.getBoundingClientRect();
      if (!Number.isFinite(rect.top) || !Number.isFinite(rect.bottom) || rect.bottom <= rect.top) return null;
      const top = Number(rect.top) - Number(containerRect.top);
      const bottom = Number(rect.bottom) - Number(containerRect.top);
      const center = (top + bottom) * 0.5;
      const height = Math.max(1, bottom - top);
      const lineOwner = node.closest?.("[data-line]") || node;
      const lineRaw = lineOwner.getAttribute?.("data-line");
      const lineAttr = (lineRaw === null || lineRaw === "") ? Number.NaN : Number(lineRaw);
      return {
        top,
        bottom,
        center,
        height,
        line: Number.isFinite(lineAttr) ? Math.round(lineAttr) : null,
      };
    } catch (_err) {
      return null;
    }
  }).filter(Boolean);
}

function _guideBandsFromRectEntries(rects, containerHeight) {
  if (!Array.isArray(rects) || !rects.length) return [];
  const items = rects
    .map((item) => ({
      top: Number(item.top),
      bottom: Number(item.bottom),
      center: Number(item.center),
      height: Number(item.height),
      line: item.line !== null && item.line !== undefined && item.line !== ""
        && Number.isFinite(Number(item.line))
        ? Number(item.line)
        : null,
      mid: item.mid !== null && item.mid !== undefined && item.mid !== ""
        && Number.isFinite(Number(item.mid))
        ? Number(item.mid)
        : null,
    }))
    .filter((item) => Number.isFinite(item.top) && Number.isFinite(item.bottom) && item.bottom > item.top);
  if (!items.length) return [];

  const heights = items.map((item) => item.height).filter((v) => Number.isFinite(v) && v > 0).sort((a, b) => a - b);
  const medH = Number(_quantileSorted(heights, 0.5) ?? heights[Math.floor(heights.length * 0.5)] ?? 24);
  const clusterThreshold = Math.max(10, Math.min(48, medH * 0.55));
  const buckets = new Map();
  const unlabeled = [];

  items.forEach((item) => {
    if (item.line !== null) {
      const key = `line:${item.line}`;
      const bucket = buckets.get(key) || [];
      bucket.push(item);
      buckets.set(key, bucket);
      return;
    }
    unlabeled.push(item);
  });

  unlabeled.sort((a, b) => a.center - b.center);
  const clusters = [];
  unlabeled.forEach((item) => {
    let target = null;
    for (const cluster of clusters) {
      const overlap = Math.max(0, Math.min(item.bottom, cluster.bottom) - Math.max(item.top, cluster.top));
      const overlapRatio = overlap / Math.max(1, Math.min(item.height, cluster.bottom - cluster.top));
      if (Math.abs(item.center - cluster.center) <= clusterThreshold || overlapRatio >= 0.25) {
        target = cluster;
        break;
      }
    }
    if (!target) {
      target = { center: item.center, top: item.top, bottom: item.bottom, items: [] };
      clusters.push(target);
    }
    target.items.push(item);
    target.center = target.items.reduce((sum, entry) => sum + entry.center, 0) / Math.max(1, target.items.length);
    target.top = Math.min(target.top, item.top);
    target.bottom = Math.max(target.bottom, item.bottom);
  });

  clusters.forEach((cluster, idx) => {
    buckets.set(`cluster:${idx}`, cluster.items);
  });

  const bands = Array.from(buckets.values()).map((group) => {
    const tops = group.map((item) => item.top).sort((a, b) => a - b);
    const bottoms = group.map((item) => item.bottom).sort((a, b) => a - b);
    const groupHeights = group.map((item) => item.height).sort((a, b) => a - b);
    let top = Number(tops[0]);
    let bottom = Number(_quantileSorted(bottoms, bottoms.length >= 4 ? 0.68 : 0.80) ?? bottoms[bottoms.length - 1]);
    if (bottoms.length >= 3) {
      const med = Number(_quantileSorted(groupHeights, 0.5) ?? medH);
      const filteredBottoms = group
        .filter((item) => item.height <= med * 1.35)
        .map((item) => item.bottom)
        .sort((a, b) => a - b);
      if (filteredBottoms.length >= 2) {
        bottom = Number(_quantileSorted(filteredBottoms, filteredBottoms.length >= 4 ? 0.68 : 0.80) ?? filteredBottoms[filteredBottoms.length - 1]);
      }
    }
    const minY = 2;
    const maxY = Math.max(minY + 2, Number(containerHeight || 0) - 2);
    if (bottom > maxY) {
      const overflow = bottom - maxY;
      bottom -= overflow;
      top -= overflow;
    }
    if (top < minY) {
      const under = minY - top;
      top += under;
      bottom += under;
    }
    top = Math.max(minY, Math.min(maxY - 3, top));
    bottom = Math.max(top + 2, Math.min(maxY, bottom));
    const explicitMids = group
      .map((item) => item.mid)
      .filter((value) => Number.isFinite(value))
      .sort((a, b) => a - b);
    const mid = explicitMids.length
      ? Number(_quantileSorted(explicitMids, 0.5))
      : top + ((bottom - top) * 0.5);
    return { top, mid: Math.max(top, Math.min(bottom, mid)), bottom };
  }).sort((a, b) => a.top - b.top);

  const merged = [];
  const tol = Math.max(4, medH * 0.4);
  bands.forEach((band) => {
    if (!merged.length) {
      merged.push(band);
      return;
    }
    const prev = merged[merged.length - 1];
    if (Math.abs(band.top - prev.top) <= tol && Math.abs(band.bottom - prev.bottom) <= tol) {
      prev.top = (prev.top + band.top) * 0.5;
      prev.mid = (prev.mid + band.mid) * 0.5;
      prev.bottom = (prev.bottom + band.bottom) * 0.5;
      return;
    }
    merged.push(band);
  });
  return merged;
}

function _applyGuideBandsBackground(containerEl, bands) {
  if (!containerEl) return;
  const normalized = (Array.isArray(bands) ? bands : [])
    .map((band) => ({
      top: Number(band.top),
      mid: band.mid !== null && band.mid !== undefined && band.mid !== ""
        && Number.isFinite(Number(band.mid))
        ? Number(band.mid)
        : Number(band.top) + ((Number(band.bottom) - Number(band.top)) * 0.5),
      bottom: Number(band.bottom),
    }))
    .filter((band) => Number.isFinite(band.top) && Number.isFinite(band.bottom) && band.bottom > band.top);

  const images = [];
  const sizes = [];
  const positions = [];
  const repeats = [];

  normalized.forEach((band) => {
    const top = Number(band.top.toFixed(2));
    const bottom = Number(band.bottom.toFixed(2));
    const mid = Number(Math.max(top, Math.min(bottom, band.mid)).toFixed(2));
    images.push(
      `linear-gradient(to bottom, transparent calc(${top}px - var(--grid-guide-outer-half)), var(--grid-guide-line) calc(${top}px - var(--grid-guide-outer-half)), var(--grid-guide-line) calc(${top}px + var(--grid-guide-outer-half)), transparent calc(${top}px + var(--grid-guide-outer-half)))`,
      "repeating-linear-gradient(to right, var(--grid-guide-line) 0 var(--grid-guide-dash-on), transparent var(--grid-guide-dash-on) calc(var(--grid-guide-dash-on) + var(--grid-guide-dash-off)))",
      `linear-gradient(to bottom, transparent calc(${bottom}px - var(--grid-guide-outer-half)), var(--grid-guide-line) calc(${bottom}px - var(--grid-guide-outer-half)), var(--grid-guide-line) calc(${bottom}px + var(--grid-guide-outer-half)), transparent calc(${bottom}px + var(--grid-guide-outer-half)))`,
    );
    sizes.push("100% 100%", "100% var(--grid-guide-mid-stroke)", "100% 100%");
    positions.push("0 0", `0 ${mid}px`, "0 0");
    repeats.push("no-repeat", "no-repeat", "no-repeat");
  });

  images.push(
    "linear-gradient(to right, var(--grid-line-x) 1px, transparent 1px)",
    "linear-gradient(to bottom, var(--grid-line-y) 1px, transparent 1px)",
  );
  sizes.push("var(--grid-tile-size) var(--grid-tile-size)", "var(--grid-tile-size) var(--grid-tile-size)");
  positions.push("0 0", "0 0");
  repeats.push("repeat", "repeat");

  const basePaperBg = String(containerEl.dataset.paperBg || "").trim()
    || String(state.sourcePaperBg || "").trim()
    || "#ffffff";
  containerEl.style.backgroundColor = basePaperBg;
  containerEl.style.backgroundImage = images.join(", ");
  containerEl.style.backgroundSize = sizes.join(", ");
  containerEl.style.backgroundPosition = positions.join(", ");
  containerEl.style.backgroundRepeat = repeats.join(", ");
}

function _applyGuideBands(containerEl, bands) {
  if (!containerEl) return false;
  const normalized = (Array.isArray(bands) ? bands : [])
    .map((band) => ({
      top: Number(band.top),
      mid: band.mid !== null && band.mid !== undefined && band.mid !== ""
        && Number.isFinite(Number(band.mid))
        ? Number(band.mid)
        : Number(band.top) + ((Number(band.bottom) - Number(band.top)) * 0.5),
      bottom: Number(band.bottom),
    }))
    .filter((band) => Number.isFinite(band.top) && Number.isFinite(band.bottom) && band.bottom > band.top);
  if (!normalized.length) return false;
  const firstBand = normalized[0];
  const mid = Math.max(firstBand.top, Math.min(firstBand.bottom, firstBand.mid));
  containerEl.style.setProperty("--grid-guide-top-px", `${Number(firstBand.top).toFixed(2)}px`);
  containerEl.style.setProperty("--grid-guide-mid-px", `${Number(mid).toFixed(2)}px`);
  containerEl.style.setProperty("--grid-guide-bottom-px", `${Number(firstBand.bottom).toFixed(2)}px`);
  _applyGuideBandsBackground(containerEl, normalized);
  containerEl.dataset.gridGuideLocked = "1";
  return true;
}

function _guideRectEntriesFromSvgMarkup(containerEl, visibleSvgEl, rawSvgText) {
  if (!containerEl || !visibleSvgEl || !rawSvgText) return [];
  const debugText = ensureSvgViewBox(preprocessPanelSvgText(rawSvgText, "debug"));
  if (!/<svg[\s>]/i.test(debugText)) return [];
  const probe = document.createElement("div");
  probe.innerHTML = debugText;
  const debugSvgEl = probe.querySelector("svg");
  if (!debugSvgEl) return [];
  const debugViewH = _svgViewportHeight(debugSvgEl);
  if (!Number.isFinite(debugViewH) || Number(debugViewH) <= 0) return [];
  const debugMinY = _svgViewportMinY(debugSvgEl);
  const containerRect = containerEl.getBoundingClientRect();
  const svgRect = visibleSvgEl.getBoundingClientRect();
  const css = window.getComputedStyle(visibleSvgEl);
  const padTop = Number.parseFloat(css.paddingTop || "0") || 0;
  const padBottom = Number.parseFloat(css.paddingBottom || "0") || 0;
  const innerHeight = Math.max(1, Number(svgRect.height) - padTop - padBottom);
  const scaleY = innerHeight / Number(debugViewH);
  if (!Number.isFinite(scaleY) || scaleY <= 0) return [];
  const offsetY = (Number(svgRect.top) - Number(containerRect.top)) + padTop;
  return Array.from(debugSvgEl.querySelectorAll(".debug-char-slot")).map((node) => {
    const y = Number(node.getAttribute("y"));
    const height = Number(node.getAttribute("height"));
    if (!Number.isFinite(y) || !Number.isFinite(height) || height <= 0) return null;
    const top = offsetY + ((y - debugMinY) * scaleY);
    const bottom = offsetY + ((y + height - debugMinY) * scaleY);
    const lineRaw = node.getAttribute("data-line");
    const lineAttr = (lineRaw === null || lineRaw === "") ? Number.NaN : Number(lineRaw);
    return {
      top,
      bottom,
      center: (top + bottom) * 0.5,
      height: Math.max(1, bottom - top),
      line: Number.isFinite(lineAttr) ? Math.round(lineAttr) : null,
    };
  }).filter(Boolean);
}

function _guideBandsFromSvgMarkup(containerEl, visibleSvgEl, rawSvgText) {
  if (!containerEl || !visibleSvgEl || !rawSvgText) return [];
  const debugText = ensureSvgViewBox(preprocessPanelSvgText(rawSvgText, "debug"));
  if (!/<svg[\s>]/i.test(debugText)) return [];
  const probe = document.createElement("div");
  probe.innerHTML = debugText;
  const debugSvgEl = probe.querySelector("svg");
  if (!debugSvgEl) return [];
  const debugViewH = _svgViewportHeight(debugSvgEl);
  if (!Number.isFinite(debugViewH) || Number(debugViewH) <= 0) return [];
  const debugMinY = _svgViewportMinY(debugSvgEl);
  const containerRect = containerEl.getBoundingClientRect();
  const svgRect = visibleSvgEl.getBoundingClientRect();
  const css = window.getComputedStyle(visibleSvgEl);
  const padTop = Number.parseFloat(css.paddingTop || "0") || 0;
  const padBottom = Number.parseFloat(css.paddingBottom || "0") || 0;
  const innerHeight = Math.max(1, Number(svgRect.height) - padTop - padBottom);
  const scaleY = innerHeight / Number(debugViewH);
  if (!Number.isFinite(scaleY) || scaleY <= 0) return [];
  const offsetY = (Number(svgRect.top) - Number(containerRect.top)) + padTop;
  const mapY = (value) => offsetY + ((Number(value) - debugMinY) * scaleY);

  const entries = _guideRectEntriesFromSvgMarkup(containerEl, visibleSvgEl, rawSvgText);
  if (entries.length) {
    const rect = containerEl.getBoundingClientRect();
    const entryBands = _guideBandsFromRectEntries(entries, Math.max(1, Number(rect.height || containerEl.clientHeight || 260)));
    if (entryBands.length) return entryBands;
  }

  const tops = Array.from(debugSvgEl.querySelectorAll(".debug-guide-top"))
    .map((node) => Number(node.getAttribute("y1")))
    .filter((value) => Number.isFinite(value))
    .sort((a, b) => a - b);
  const mids = Array.from(debugSvgEl.querySelectorAll(".debug-guide-mid"))
    .map((node) => Number(node.getAttribute("y1")))
    .filter((value) => Number.isFinite(value))
    .sort((a, b) => a - b);
  const bottoms = Array.from(debugSvgEl.querySelectorAll(".debug-guide-bottom"))
    .map((node) => Number(node.getAttribute("y1")))
    .filter((value) => Number.isFinite(value))
    .sort((a, b) => a - b);

  if (tops.length && bottoms.length) {
    const count = Math.max(tops.length, bottoms.length);
    const bands = [];
    for (let i = 0; i < count; i += 1) {
      const topSrc = tops[Math.min(i, tops.length - 1)];
      const bottomSrc = bottoms[Math.min(i, bottoms.length - 1)];
      const midSrc = mids.length ? mids[Math.min(i, mids.length - 1)] : ((topSrc + bottomSrc) * 0.5);
      const top = mapY(topSrc);
      const bottom = mapY(bottomSrc);
      const mid = mapY(midSrc);
      if (!Number.isFinite(top) || !Number.isFinite(bottom) || bottom <= top) continue;
      bands.push({ top, bottom, mid });
    }
    if (bands.length) return bands;
  }

  return [];
}

async function seedOutputGuidesFromDebugAsset(force = false) {
  if (!els.outputPreview || !isOutputStrokeMode()) return false;
  const view = currentOutputView();
  if (view !== "svg" && view !== "debug") return false;
  if (view === "svg" && !state.outputGridEnabled) return false;
  const visibleSvgEl = els.outputPreview.querySelector("svg");
  if (!visibleSvgEl) return false;
  const debugUrl = debugOutputSvgUrl(state.lastOutputData?.urls || {});
  if (!debugUrl) return false;
  const key = `${String(debugUrl)}|${view}|${Number(els.outputPreview.clientWidth || 0)}|${Number(els.outputPreview.clientHeight || 0)}`;
  if (!force && els.outputPreview.dataset.outputGuideSeedKey === key && els.outputPreview.dataset.gridGuideLocked === "1") {
    return true;
  }
  if (updateGridGuideLines(els.outputPreview, true)) {
    els.outputPreview.dataset.outputGuideSeedKey = key;
    return true;
  }
  try {
    const res = await fetch(outputCacheBustUrl(debugUrl));
    if (!res.ok) return false;
    const debugText = await res.text();
    const bands = _guideBandsFromSvgMarkup(els.outputPreview, visibleSvgEl, debugText);
    if (!_applyGuideBands(els.outputPreview, bands)) return false;
    els.outputPreview.dataset.outputGuideSeedKey = key;
    return true;
  } catch (_err) {
    return false;
  }
}

function updateGridGuideLines(containerEl, force = false) {
  if (!containerEl) return false;
  if (!force && containerEl.dataset.gridGuideLocked === "1") return true;
  const rect = containerEl.getBoundingClientRect();
  const h = Math.max(1, Number(rect.height || containerEl.clientHeight || 260));
  const rawFontSize = Number(els.fontSize?.value || 60);
  const fontSize = Number.isFinite(rawFontSize) ? Math.max(12, Math.min(180, rawFontSize)) : 60;
  const svgEl = containerEl.querySelector("svg");
  if (!svgEl) return false;
  let guideBands = _guideBandsFromRectEntries(_guideRectEntriesInContainerPx(containerEl), h);
  if (!guideBands.length) {
    const slotMetrics = _slotBoundsInContainerPx(containerEl, svgEl);
    const inkMetrics = slotMetrics || _pathBoundsInContainerPx(containerEl, svgEl);
    if (!inkMetrics) return false;
    const padTop = slotMetrics
      ? Math.max(4, Math.min(h * 0.06, fontSize * 0.10))
      : Math.max(6, Math.min(h * 0.12, fontSize * 0.18));
    const padBottom = slotMetrics
      ? Math.max(1, Math.min(h * 0.025, fontSize * 0.04))
      : Math.max(2, Math.min(h * 0.04, fontSize * 0.06));
    let top = Number(inkMetrics.yMin) - padTop;
    let bottom = Number(inkMetrics.yMax) + padBottom;
    const minSpan = Math.max(12, fontSize * 0.18);
    if ((bottom - top) < minSpan) {
      const center = (top + bottom) * 0.5;
      top = center - (minSpan * 0.5);
      bottom = center + (minSpan * 0.5);
    }
    if (bottom > (h - 4)) {
      const overflow = bottom - (h - 4);
      bottom -= overflow;
      top -= overflow;
    }
    if (top < 2) {
      const under = 2 - top;
      top += under;
      bottom += under;
    }
    top = Math.max(2, Math.min(h - 3, top));
    bottom = Math.max(top + 2, Math.min(h - 2, bottom));
    guideBands = [{ top, bottom }];
  }

  return _applyGuideBands(containerEl, guideBands);
}

function refreshAllGridGuideLines(force = false) {
  if (!els.outputPreview || !effectiveOutputGridEnabled()) return;
  if (force) els.outputPreview.dataset.gridGuideLocked = "0";
  requestAnimationFrame(() => {
    if (els.outputPreview?.querySelector("svg")) {
      updateGridGuideLines(els.outputPreview, true);
    }
  });
}

function setDebugDecorEnabled(svgEl, enabled) {
  if (!svgEl) return;
  const show = !!enabled;
  const nodes = svgEl.querySelectorAll(".debug-char-slot, .debug-char-label, .debug-guide-top, .debug-guide-mid, .debug-guide-bottom");
  nodes.forEach((el) => {
    el.style.display = show ? "" : "none";
    if (!show) el.style.opacity = "0";
  });
}

function applyMyOutputSlotVisibility(svgEl, mode, completedChars, animDuration = 0) {
  if (!svgEl) return;
  if (completedChars === null || completedChars === undefined) return;

  const completed = Math.max(0, Math.floor(Number(completedChars || 0)));
  const showDebugDecor = currentOutputView() === "debug" || !!effectiveOutputGridEnabled();
  if (!showDebugDecor) {
    setDebugDecorEnabled(svgEl, false);
    state.outputPrevCompletedChars = completed;
    return;
  }

  setDebugDecorEnabled(svgEl, true);
  const prevCompleted = Math.max(0, Math.floor(Number(state.outputPrevCompletedChars || 0)));
  const groups = debugSlotGroups(svgEl);
  if (!groups.length) {
    state.outputPrevCompletedChars = completed;
    return;
  }

  if (mode === "new" && completed > prevCompleted) {
    setDebugSlotsVisible(svgEl, completed - 1);
    const revealOrder = completed - 1;
    const revealMs = Math.max(0, Math.ceil((Number(animDuration || 0) * 1000) + 30));
    const timerId = setTimeout(() => revealDebugSlot(svgEl, revealOrder), revealMs);
    state.replayTimers.push(timerId);
  } else if (mode === "all") {
    setDebugSlotsVisible(svgEl, 0);
    const totalMs = Math.max(260, Math.ceil(Number(animDuration || 0) * 1000));
    const perMs = Math.max(100, Math.ceil(totalMs / Math.max(1, groups.length)));
    groups.forEach((g, idx) => {
      const timerId = setTimeout(() => revealDebugSlot(svgEl, idx), Math.max(0, (idx + 1) * perMs));
      state.replayTimers.push(timerId);
    });
  } else {
    setDebugSlotsVisible(svgEl, completed);
  }
  state.outputPrevCompletedChars = completed;
}

async function monitorRun(statusUrl, initialData = null, monitorToken = 0) {
  let lastRenderedCompleted = -1;
  let lastRenderedUpdateAt = "";
  if (monitorToken !== state.monitorToken) return;
  if (initialData?.urls) applyLiveLinks(initialData.urls);
  if (initialData?.message) setStatus(initialData.message);

  while (true) {
    if (monitorToken !== state.monitorToken) return;
    const res = await fetch(outputCacheBustUrl(statusUrl));
    if (monitorToken !== state.monitorToken) return;
    const run = await res.json();
    if (monitorToken !== state.monitorToken) return;
    if (!res.ok) {
      throw new Error(run.error || `Run status failed: ${res.status}`);
    }

    const progress = run.progress || {};
    const completed = Number(progress.completed_chars || 0);
    const total = Number(progress.total_chars || 0);
    const curIdx = progress.current_char_index;
    const curChar = showCharToken(String(progress.current_char || ""));
    const curStrokeCount = Number(progress.current_stroke_count || 0);

    if (run.urls) applyLiveLinks(run.urls);

    if (run.status === "queued") {
      setStatus(run.message || "Queued...");
      setGenerationLoading(true, outputStageLabelForRun(run));
    } else if (run.status === "running") {
      if (curIdx !== null && curIdx !== undefined && total > 0) {
        const liveStatus = `Generating ${completed}/${total} chars. Current index ${curIdx} '${curChar}' (${curStrokeCount} strokes).`;
        setStatus(liveStatus);
      } else {
        const liveStatus = run.message || `Generating ${completed}/${total} chars...`;
        setStatus(liveStatus);
      }
      setGenerationLoading(true, outputStageLabelForRun(run));
      const runUpdatedAt = String(run.updated_at || "");
      const livePreviewUrl = isReferenceStrokeMode()
        ? String(run.urls?.debug || "").trim()
        : String(run.urls?.svg_rough || run.urls?.svg || "").trim();
      const shouldRenderLive = (
        !!livePreviewUrl
        && (
          completed !== lastRenderedCompleted
          || runUpdatedAt !== lastRenderedUpdateAt
          || !els.outputPreview.querySelector("svg")
        )
      );
      if (shouldRenderLive && completed > 0) {
        lastRenderedCompleted = completed;
        lastRenderedUpdateAt = runUpdatedAt;
        try {
          await renderSvgPreviewWithMode(
            livePreviewUrl,
            "new",
            completed,
          );
        } catch (_err) {
          // SVG may not exist at the very first ticks.
        }
      }
    } else if (run.status === "succeeded") {
      setGenerationLoading(false, "");
      if (run.result) {
        const lastTickUrl = isReferenceStrokeMode()
          ? String(run.urls?.debug || run.result?.urls?.debug || "").trim()
          : String(run.urls?.svg_rough || run.result?.urls?.svg_rough || "").trim();
        const missedLastLiveTick = completed > lastRenderedCompleted && !!lastTickUrl;
        if (missedLastLiveTick) {
          try {
            await renderSvgPreviewWithMode(
              lastTickUrl,
              "new",
              completed,
            );
            await sleep(200);
          } catch (_err) {
            // no-op: proceed with final replay
          }
        }
        const liveAnimMs = Math.max(0, Math.ceil(Number(state.outputLastAnimDuration || 0) * 1000));
        void liveAnimMs;
        const finalReplayMode = "all";
        await setOutput(run.result, { replayMode: finalReplayMode, completedChars: total });
      } else {
        const fallbackUrl = isReferenceStrokeMode()
          ? String(run.urls?.debug || run.urls?.svg || "").trim()
          : String(run.urls?.svg || run.urls?.svg_rough || "").trim();
        if (fallbackUrl) {
          try {
            await renderSvgPreviewWithMode(fallbackUrl, "all", total);
          } catch (_err) {
            // no-op
          }
        }
        setStatus(run.message || "Generation complete.");
      }
      return;
    } else if (run.status === "failed") {
      setGenerationLoading(false, "");
      throw new Error(run.error || run.message || "Generation failed.");
    } else {
      setStatus(run.message || "Working...");
    }
    await sleep(200);
  }
}

function interactionModeValue() {
  if (els.interactionModeConversational?.checked) return "conversational";
  return "non_conversational";
}

function isConversationalMode() {
  return interactionModeValue() === "conversational";
}

function shouldUseSourceOutputRestyle() {
  return true;
}

function sourceInputSourceValue() {
  if (state.sourceInputSource === "font") return "font";
  return state.sourceInputSource === "canvas" ? "canvas" : "image";
}

function isSourceCanvasSource() {
  return sourceInputSourceValue() === "canvas";
}

function isSourceImageSource() {
  return sourceInputSourceValue() === "image";
}

function isSourceFontSource() {
  return sourceInputSourceValue() === "font";
}

function isReferenceStrokeMode() {
  return isSourceCanvasSource();
}

function isOutputStrokeMode() {
  return shouldUseSourceOutputRestyle();
}


function canAutoRefreshSourceOutput() {
  return shouldUseSourceOutputRestyle() && !!state.lastOutputData && !!currentEditableOutputPrefix();
}

async function refreshTypography() {
  if (state.typographyRefreshRunning) {
    state.typographyRefreshQueued = true;
    return;
  }
  if (!canAutoRefreshSourceOutput()) return;
  state.typographyRefreshRunning = true;
  const token = ++state.monitorToken;
  const editRevision = state.typographyEditRevision;
  try {
    setStatus("Updating generated handwriting...");
    const style = buildSourceTypographyRestyleStyle();
    if (!style) return;
    const result = await apiPost("/api/output/restyle", {
      out_prefix: currentEditableOutputPrefix(),
      style,
    });
    if (token !== state.monitorToken || editRevision !== state.typographyEditRevision) return;
    await setOutput(result, {
      replayMode: "none",
      completedChars: state.lastOutputCompletedChars,
      refreshHistory: false,
    });
  } catch (err) {
    if (token !== state.monitorToken) return;
    setStatus(`Auto-update failed: ${err.message}`, true);
  } finally {
    state.typographyRefreshRunning = false;
    if (state.typographyRefreshQueued) {
      state.typographyRefreshQueued = false;
      void refreshTypography();
    }
  }
}

function scheduleTypographyRefreshForCurrentApplication() {
  state.typographyEditRevision += 1;
  applyLiveSourceTypographyPreview(buildSourceTypographyRestyleStyle() || {});
  if (!canAutoRefreshSourceOutput()) return;
  if (state.liveTypographyTimer) clearTimeout(state.liveTypographyTimer);
  state.liveTypographyTimer = setTimeout(() => {
    state.liveTypographyTimer = null;
    void refreshTypography();
  }, 350);
}

function flushTypographyRefreshForCurrentApplication() {
  if (state.liveTypographyTimer) {
    clearTimeout(state.liveTypographyTimer);
    state.liveTypographyTimer = null;
  }
  state.typographyEditRevision += 1;
  applyLiveSourceTypographyPreview(buildSourceTypographyRestyleStyle() || {});
  void refreshTypography();
}

function applySourceDefaults(force = false) {
  [els.generateStrokeWidth, els.letterSpacing, els.wordSpacing, els.lineHeight, els.fontSize].forEach((el) => {
    if (!el || (!force && el.dataset.userSet === "1")) return;
    el.value = "";
    el.dataset.userSet = "0";
  });
  if (force || (els.generateSpeed?.dataset.userSet !== "1" && els.replaySpeed?.dataset.userSet !== "1")) {
    setSpeedControls(DEFAULT_REPLAY_SPEED, { userSet: false });
  }
  if (els.paperBgColor && (force || els.paperBgColor.dataset.userSet !== "1")) {
    els.paperBgColor.value = "#ffffff";
    els.paperBgColor.dataset.userSet = "0";
    state.sourcePaperBg = "";
  }
  _syncStrokeColorHex();
  _syncPaperBgHex();
}

function backendSettings(operation = "generate") {
  void operation;

  const modelValue = els.providerModel.value.trim();
  const provider = els.providerName.value;
  const resolvedModel = modelValue || state.providerDefaults[provider] || null;
  return {
    provider,
    model: resolvedModel,
    use_agent: true,
    planning_mode: "svg_source",
    thinking_enabled: providerThinkingEnabled(),
    thinking_level: providerThinkingLevel(),
  };
}

function providerThinkingEnabled() {
  return providerThinkingLevel() !== "none";
}

function providerThinkingLevel() {
  const value = String(els.thinkingEnabled?.value || "medium").trim().toLowerCase();
  return value === "off" ? "none" : value;
}

function setThinkingOptions(levels) {
  if (!els.thinkingEnabled) return;
  const options = [...new Set(Array.isArray(levels) ? levels.map((level) => String(level).toLowerCase()) : [])];
  const previous = String(els.thinkingEnabled.dataset.savedValue || els.thinkingEnabled.value || "medium").toLowerCase();
  delete els.thinkingEnabled.dataset.savedValue;
  els.thinkingEnabled.replaceChildren(new Option("OFF", "off"));
  options.forEach((level) => els.thinkingEnabled.add(new Option(level.toUpperCase(), level)));
  const fallback = options.includes("medium") ? "medium" : options[0] || "off";
  els.thinkingEnabled.value = options.includes(previous) || previous === "off" ? previous : fallback;
  state.thinkingOptions = options;
}

async function syncThinkingOptions() {
  const provider = els.providerName?.value || "";
  const model = els.providerModel?.value.trim() || state.providerDefaults[provider] || "";
  try {
    const params = new URLSearchParams({ provider, model });
    const res = await fetch(`/api/providers?${params}`);
    if (!res.ok) return;
    const data = await res.json();
    if (provider === els.providerName?.value && model === (els.providerModel?.value.trim() || state.providerDefaults[provider] || "")) {
      setThinkingOptions(data.thinking_options);
    }
  } catch (_) {
    // Retain the current selector values if provider metadata is unavailable.
  }
}

function syncProviderModel(provider) {
  const defaultModel = state.providerDefaults[provider] || "";
  els.providerModel.value = defaultModel;
  void syncThinkingOptions();
}

function applyOutputGridState() {
  const useReferenceMode = isOutputStrokeMode();
  const useDebugView = currentOutputView() === "debug";
  const useDecorPreview = useReferenceMode || useDebugView;
  const useCssOutputGrid = useDecorPreview;
  const enabled = !!effectiveOutputGridEnabled();
  if (els.outputPreview) {
    const useEmbeddedGrid = els.outputPreview.dataset.embeddedGrid === "1";
    const useDebugAsset = els.outputPreview.dataset.debugAsset === "1";
    const showDebugDecor = enabled || (useDebugAsset && !!state.outputGridEnabled);
    const paperBg = String(els.outputPreview.dataset.paperBg || "").trim()
      || String(state.sourcePaperBg || "").trim()
      || "";
    if (paperBg) {
      els.outputPreview.style.backgroundColor = paperBg;
    }
    els.outputPreview.classList.toggle("output-grid-bg", useCssOutputGrid && showDebugDecor && !useEmbeddedGrid);
    const svgEl = els.outputPreview.querySelector("svg");
    if (svgEl && useDecorPreview) {
      if (showDebugDecor) {
        setDebugDecorEnabled(svgEl, true);
        setDebugSlotsVisible(svgEl, Math.max(0, Math.floor(Number(state.outputPrevCompletedChars || 0))));
        if (!useEmbeddedGrid) {
          const aligned = updateGridGuideLines(els.outputPreview, true);
          if (!aligned && ((currentOutputView() === "svg" && useReferenceMode) || currentOutputView() === "debug")) {
            void seedOutputGuidesFromDebugAsset(false);
          }
        }
      } else {
        setDebugDecorEnabled(svgEl, false);
        els.outputPreview.style.backgroundImage = "";
        els.outputPreview.style.backgroundSize = "";
        els.outputPreview.style.backgroundPosition = "";
        els.outputPreview.style.backgroundRepeat = "";
      }
    }
  }
  const btn = els.toggleOutputGridButton;
  if (!btn) return;
  btn.classList.toggle("hidden", !useReferenceMode);
  const isOn = useReferenceMode && enabled;
  btn.classList.toggle("active", isOn);
  btn.setAttribute("aria-pressed", isOn ? "true" : "false");
  btn.title = isOn ? "Turn output grid off" : "Turn output grid on";
}

function syncGenerateTextPlaceholder() {
  if (!els.generateText) return;
  const sampleLabel = isSourceCanvasSource()
    ? "drawn sample"
    : (isSourceFontSource() ? "font sample" : "sampled handwriting");
  els.generateText.placeholder = isConversationalMode()
    ? `Describe what to write in the ${sampleLabel} style. Example: "Write a short note in this handwriting about spring."`
    : `Type a prompt and the agent will answer it in the ${sampleLabel} style.`;
}

function toggleControlVisibility(controlEl, hidden) {
  const label = controlEl?.closest?.("label");
  if (label) label.classList.toggle("hidden", !!hidden);
}


function syncSourceInputSourceTabs() {
  const showTabs = true;
  const activeSource = sourceInputSourceValue();
  if (els.sourceInputSourceTabs) els.sourceInputSourceTabs.classList.toggle("hidden", !showTabs);
  if (els.sourceInputSourceImage) {
    const active = showTabs && activeSource === "image";
    els.sourceInputSourceImage.classList.toggle("active", active);
    els.sourceInputSourceImage.setAttribute("aria-selected", active ? "true" : "false");
  }
  if (els.sourceInputSourceCanvas) {
    const active = showTabs && activeSource === "canvas";
    els.sourceInputSourceCanvas.classList.toggle("active", active);
    els.sourceInputSourceCanvas.setAttribute("aria-selected", active ? "true" : "false");
  }
  if (els.sourceInputSourceFont) {
    const active = showTabs && activeSource === "font";
    els.sourceInputSourceFont.classList.toggle("active", active);
    els.sourceInputSourceFont.setAttribute("aria-selected", active ? "true" : "false");
  }
}

function setSourceInputSource(source, options = {}) {
  const nextSource = source === "font" ? "font" : (source === "canvas" ? "canvas" : "image");
  const shouldReset = options.reset !== false;
  state.sourceInputSource = nextSource;
  if (shouldReset) {
    resetGenerationState();
  }
  syncSourceUi();
  if (nextSource === "image" && els.inputImageFile?.files?.[0]) {
    void syncInputImagePreview();
    return;
  }
  if (nextSource === "canvas") {
    redrawInputCanvas();
    updateInputCanvasInfo();
    return;
  }
  if (nextSource === "font") void redrawFontSample();
}

function syncSourceUi() {
  const source = sourceInputSourceValue();
  toggleControlVisibility(els.diagramMode, false);
  syncSourceInputSourceTabs();
  if (els.myHandwritingInputCard) els.myHandwritingInputCard.classList.toggle("hidden", source !== "canvas");
  if (els.imageHandwritingInputCard) els.imageHandwritingInputCard.classList.toggle("hidden", source !== "image");
  if (els.fontHandwritingInputCard) els.fontHandwritingInputCard.classList.toggle("hidden", source !== "font");
  if (els.styleTextField) els.styleTextField.classList.toggle("hidden", source !== "font");
  applyOutputGridState();
  syncGenerateTextPlaceholder();
}

function parseNumeric(inputEl) {
  if (!inputEl) return null;
  const raw = inputEl.value.trim();
  if (!raw) return null;
  const num = Number(raw);
  return Number.isFinite(num) ? num : null;
}

function addTypographyFields(style, forceUserSet = false) {
  TYPOGRAPHY_FIELDS.forEach(([elementName, key, normalize]) => {
    const input = els[elementName];
    const value = parseNumeric(input);
    if (value === null) return;
    style[key] = normalize(value);
    style[`${key}_user_set`] = forceUserSet || input?.dataset.userSet === "1" ? 1 : 0;
  });
}

function addOutputColors(style, forceUserSet = false, paperRequiresUserSet = false) {
  const textColor = String(els.textColor?.value || "").trim();
  if (HEX_COLOR.test(textColor)) {
    style.text_color = textColor;
    style.text_color_user_set = forceUserSet || els.textColor?.dataset.userSet === "1" ? 1 : 0;
  }
  const paperBg = String(els.paperBgColor?.value || "").trim();
  if (HEX_COLOR.test(paperBg) && (!paperRequiresUserSet || els.paperBgColor?.dataset.userSet === "1")) {
    style.paper_bg = paperBg;
    style.paper_bg_user_set = forceUserSet || els.paperBgColor?.dataset.userSet === "1" ? 1 : 0;
  }
}

function buildGenerateStyle() {
  const style = buildSharedStyle("generate");
  const strokeWidth = parseNumeric(els.generateStrokeWidth);
  const maxStrokesPerChar = parseNumeric(els.maxStrokesPerChar);
  const maxPointsPerStroke = parseNumeric(els.maxPointsPerStroke);
  const controlPoints = parseNumeric(els.controlPoints);
  const contextCols = parseNumeric(els.contextCols);
  const contextRows = parseNumeric(els.contextRows);
  if (strokeWidth !== null) {
    style.stroke_width = strokeWidth;
    style.stroke_width_user_set = els.generateStrokeWidth?.dataset.userSet === "1" ? 1 : 0;
  }
  if (maxStrokesPerChar !== null) {
    style.max_strokes_per_char = Math.max(1, Math.min(512, Math.round(maxStrokesPerChar)));
    style.max_strokes_per_char_user_set = els.maxStrokesPerChar?.dataset.userSet === "1" ? 1 : 0;
  }
  if (maxPointsPerStroke !== null) {
    style.max_points_per_stroke = Math.max(4, Math.min(400, Math.round(maxPointsPerStroke)));
    style.max_points_per_stroke_user_set = els.maxPointsPerStroke?.dataset.userSet === "1" ? 1 : 0;
  }
  if (controlPoints !== null) style.control_points = Math.max(2, Math.min(20, Math.round(controlPoints)));
  if (contextCols !== null) {
    style.context_cols = Math.max(60, Math.min(6000, Math.round(contextCols)));
    style.context_cols_user_set = els.contextCols?.dataset.userSet === "1" ? 1 : 0;
  }
  if (contextRows !== null) {
    style.context_rows = Math.max(60, Math.min(4000, Math.round(contextRows)));
    style.context_rows_user_set = els.contextRows?.dataset.userSet === "1" ? 1 : 0;
  }
  if (isSourceFontSource()) {
    style.sample_reference_text_hint = fontSampleText();
    style.sample_font = String(els.sampleFont?.value || "einstein");
    style.sample_style_text = fontSampleText();
    style.input_source = "font";
  }
  return Object.keys(style).length ? style : null;
}

function buildRawSvgSaveStyle() {
  const style = buildSourceTypographyRestyleStyle() || {};
  const markNumericUserSet = (inputEl, key) => {
    if (parseNumeric(inputEl) !== null && inputEl?.dataset.userSet === "1") style[`${key}_user_set`] = 1;
  };
  markNumericUserSet(els.generateStrokeWidth, "stroke_width");
  markNumericUserSet(els.letterSpacing, "letter_spacing");
  markNumericUserSet(els.wordSpacing, "word_spacing");
  markNumericUserSet(els.lineHeight, "line_height");
  markNumericUserSet(els.skewX, "skew_x");
  markNumericUserSet(els.fontSize, "font_size");
  if (els.textColor?.dataset.userSet === "1" && /^#[0-9a-fA-F]{6}$/.test(String(els.textColor?.value || "").trim())) {
    style.text_color_user_set = 1;
  }
  if (els.paperBgColor?.dataset.userSet === "1" && /^#[0-9a-fA-F]{6}$/.test(String(els.paperBgColor?.value || "").trim())) {
    style.paper_bg_user_set = 1;
  }
  return Object.keys(style).length ? style : null;
}

function buildSourceTypographyRestyleStyle() {
  const style = {};
  const strokeWidth = parseNumeric(els.generateStrokeWidth);
  if (strokeWidth !== null) {
    style.stroke_width = Math.max(0.01, strokeWidth);
    style.stroke_width_user_set = 1;
  }
  addTypographyFields(style, true);
  addOutputColors(style, true);
  return Object.keys(style).length ? style : null;
}

function buildSharedStyle() {
  const style = { thinking_enabled: providerThinkingEnabled(), thinking_level: providerThinkingLevel() };
  addTypographyFields(style);
  style.diagram_mode = String(els.diagramMode?.value || "no").trim().toLowerCase() === "yes" ? "yes" : "no";
  const speed = parseNumeric(els.generateSpeed);
  if (speed !== null) style.speed = normalizedSpeedValue(speed, DEFAULT_REPLAY_SPEED);
  addOutputColors(style, false, true);
  return style;
}

function fontSampleText() {
  return String(els.styleText?.value || "").trim() || FONT_SAMPLE_DEFAULT_TEXT;
}

function fontSampleFamily() {
  const key = String(els.sampleFont?.value || "einstein");
  return FONT_SAMPLE_FAMILIES[key] || FONT_SAMPLE_FAMILIES.einstein;
}

function paintFontSample() {
  const canvas = els.fontSampleCanvas;
  const ctx = canvas?.getContext?.("2d");
  if (!canvas || !ctx) return;
  const text = fontSampleText();
  const family = fontSampleFamily();
  const background = String(els.paperBgColor?.value || "#ffffff");
  const color = String(els.textColor?.value || "#000000");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = /^#[0-9a-fA-F]{6}$/.test(background) ? background : "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const maxWidth = canvas.width - 96;
  let size = 150;
  ctx.font = `${size}px "${family}"`;
  const measured = Math.max(1, ctx.measureText(text).width);
  size = Math.max(30, Math.min(size, Math.floor(size * Math.min(1, maxWidth / measured))));
  ctx.font = `${size}px "${family}"`;
  const metrics = ctx.measureText(text);
  const ascent = Number(metrics.actualBoundingBoxAscent || size * 0.72);
  const descent = Number(metrics.actualBoundingBoxDescent || size * 0.2);
  ctx.fillStyle = /^#[0-9a-fA-F]{6}$/.test(color) ? color : "#000000";
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, canvas.width / 2, (canvas.height + ascent - descent) / 2);
}

async function redrawFontSample() {
  const token = ++state.fontRenderToken;
  const family = fontSampleFamily();
  try {
    await document.fonts?.load?.(`150px "${family}"`, fontSampleText());
  } catch (_err) {
    // The canvas still provides a usable preview if font loading falls back.
  }
  if (token !== state.fontRenderToken) return;
  paintFontSample();
}

async function buildFontImagePayload() {
  const canvas = els.fontSampleCanvas;
  if (!canvas) return null;
  await redrawFontSample();
  return {
    name: `font-${String(els.sampleFont?.value || "einstein")}.png`,
    type: "image/png",
    data_url: canvas.toDataURL("image/png"),
  };
}

function inputCanvasPointFromEvent(event) {
  const canvas = els.inputCanvas;
  if (!canvas) return null;
  const rect = canvas.getBoundingClientRect();
  if (!rect.width || !rect.height) return null;
  const x = ((event.clientX - rect.left) / rect.width) * canvas.width;
  const y = ((event.clientY - rect.top) / rect.height) * canvas.height;
  return {
    x: Math.max(0, Math.min(canvas.width, x)),
    y: Math.max(0, Math.min(canvas.height, y)),
    t: Date.now() / 1000,
    p: 1.0,
  };
}

function inputCanvasStrokeWidth() {
  const saved = Number(state.inputCanvasStyle?.stroke_width);
  if (Number.isFinite(saved) && saved > 0) return saved;
  const raw = Number(els.generateStrokeWidth?.value || 2.0);
  if (!Number.isFinite(raw)) return 2.0;
  return Math.max(0.01, raw);
}

function inputCanvasStrokeColor() {
  const saved = String(state.inputCanvasStyle?.stroke_color || "").trim();
  if (/^#[0-9a-fA-F]{6}$/.test(saved)) return saved;
  const raw = (els.textColor?.value || "").trim();
  return /^#[0-9a-fA-F]{6}$/.test(raw) ? raw : "#000000";
}

function redrawInputCanvas() {
  const canvas = els.inputCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = inputCanvasStrokeColor();
  ctx.lineWidth = inputCanvasStrokeWidth();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const drawStroke = (stroke) => {
    if (!Array.isArray(stroke) || stroke.length < 2) return;
    ctx.beginPath();
    ctx.moveTo(Number(stroke[0].x), Number(stroke[0].y));
    for (let i = 1; i < stroke.length; i += 1) {
      ctx.lineTo(Number(stroke[i].x), Number(stroke[i].y));
    }
    ctx.stroke();
  };
  state.inputStrokes.forEach(drawStroke);
  if (state.inputCanvasCurrentStroke.length >= 2) {
    drawStroke(state.inputCanvasCurrentStroke);
  }
}

function updateInputCanvasInfo() {
  if (!els.inputCanvasInfo) return;
  els.inputCanvasInfo.textContent = `Draw your handwriting. ${state.inputStrokes.length} strokes captured.`;
}

function clearInputCanvas() {
  state.inputStrokes = [];
  state.inputCanvasCurrentStroke = [];
  state.inputCanvasDrawing = false;
  state.inputCanvasStyle = null;
  redrawInputCanvas();
  updateInputCanvasInfo();
}

function undoInputCanvasStroke() {
  if (state.inputCanvasCurrentStroke.length >= 2) {
    state.inputCanvasCurrentStroke = [];
    state.inputCanvasDrawing = false;
  } else if (state.inputStrokes.length > 0) {
    state.inputStrokes.pop();
  }
  redrawInputCanvas();
  updateInputCanvasInfo();
}

function setupInputCanvas() {
  const canvas = els.inputCanvas;
  if (!canvas) return;
  redrawInputCanvas();
  updateInputCanvasInfo();

  const endStroke = () => {
    if (!state.inputCanvasDrawing) return;
    state.inputCanvasDrawing = false;
    if (state.inputCanvasCurrentStroke.length >= 2) {
      state.inputStrokes.push(state.inputCanvasCurrentStroke.slice());
    }
    state.inputCanvasCurrentStroke = [];
    redrawInputCanvas();
    updateInputCanvasInfo();
  };

  canvas.addEventListener("pointerdown", (event) => {
    const pt = inputCanvasPointFromEvent(event);
    if (!pt) return;
    state.inputCanvasDrawing = true;
    state.inputCanvasCurrentStroke = [pt];
    redrawInputCanvas();
    canvas.setPointerCapture(event.pointerId);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!state.inputCanvasDrawing) return;
    const pt = inputCanvasPointFromEvent(event);
    if (!pt) return;
    const last = state.inputCanvasCurrentStroke[state.inputCanvasCurrentStroke.length - 1];
    if (!last) {
      state.inputCanvasCurrentStroke.push(pt);
    } else {
      const dx = Number(pt.x) - Number(last.x);
      const dy = Number(pt.y) - Number(last.y);
      if ((dx * dx) + (dy * dy) >= 1.0) {
        state.inputCanvasCurrentStroke.push(pt);
      }
    }
    redrawInputCanvas();
  });

  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);
  canvas.addEventListener("pointerleave", () => {
    if (state.inputCanvasDrawing) {
      redrawInputCanvas();
    }
  });
  els.undoInputCanvasButton?.addEventListener("click", undoInputCanvasStroke);
  els.clearInputCanvasButton?.addEventListener("click", clearInputCanvas);
}

function buildInputCanvasPayload() {
  const canvas = els.inputCanvas;
  if (!canvas) return null;
  return {
    width: Number(canvas.width),
    height: Number(canvas.height),
    stroke_width: inputCanvasStrokeWidth(),
    stroke_color: inputCanvasStrokeColor(),
    strokes: state.inputStrokes.map((stroke) =>
      stroke.map((pt) => ({
        x: Number(pt.x),
        y: Number(pt.y),
        t: Number(pt.t),
        p: Number(pt.p),
      }))
    ),
  };
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Could not read input image."));
    reader.readAsDataURL(file);
  });
}

async function buildInputImagePayload() {
  const file = els.inputImageFile?.files?.[0];
  if (!file) return null;
  return {
    name: String(file.name || "input.png"),
    type: String(file.type || "image/png"),
    data_url: await fileToDataUrl(file),
  };
}

async function syncInputImagePreview(options = {}) {
  const file = els.inputImageFile?.files?.[0] || null;
  if (options.resetMode !== false) {
    resetGenerationState();
  }
  if (state.inputImageObjectUrl) {
    URL.revokeObjectURL(state.inputImageObjectUrl);
    state.inputImageObjectUrl = "";
  }
  if (els.inputImagePreview) {
    els.inputImagePreview.innerHTML = "";
    els.inputImagePreview.classList.add("hidden");
  }
  if (els.inputImageInfo) {
    els.inputImageInfo.textContent = file ? `${file.name} selected.` : "Select a handwriting image.";
  }
  if (!file || !els.inputImagePreview) return;
  state.inputImageObjectUrl = URL.createObjectURL(file);
  const img = document.createElement("img");
  img.src = state.inputImageObjectUrl;
  img.alt = "Handwriting image preview";
  img.style.maxWidth = "100%";
  img.style.height = "auto";
  img.style.display = "block";
  els.inputImagePreview.appendChild(img);
  els.inputImagePreview.classList.remove("hidden");
}

function svgViewportSizeFromText(svgText, fallback = null) {
  const text = String(svgText || "");
  const m = text.match(/<svg\b[^>]*>/i);
  if (!m) return fallback;
  const openTag = String(m[0] || "");
  const vb = openTag.match(/\bviewBox\s*=\s*["']\s*([0-9.+-]+)[\s,]+([0-9.+-]+)[\s,]+([0-9.+-]+)[\s,]+([0-9.+-]+)\s*["']/i);
  if (vb) {
    const width = Number(vb[3]);
    const height = Number(vb[4]);
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
      return { width, height };
    }
  }
  const wMatch = openTag.match(/\bwidth\s*=\s*["']\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*["']/i);
  const hMatch = openTag.match(/\bheight\s*=\s*["']\s*([0-9]+(?:\.[0-9]+)?)\s*(?:px)?\s*["']/i);
  if (wMatch && hMatch) {
    const width = Number(wMatch[1]);
    const height = Number(hMatch[1]);
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
      return { width, height };
    }
  }
  return fallback;
}

function injectOutputDebugOverlayFromSvgText(targetSvgEl, debugSvgText) {
  if (!targetSvgEl || !debugSvgText) return false;
  const probe = document.createElement("div");
  probe.innerHTML = ensureSvgViewBox(String(debugSvgText || ""));
  const debugSvgEl = probe.querySelector("svg");
  if (!debugSvgEl) return false;
  targetSvgEl.querySelectorAll(".debug-char-slot, .debug-char-label, .debug-guide-top, .debug-guide-mid, .debug-guide-bottom").forEach((node) => node.remove());
  const guideNodes = Array.from(debugSvgEl.querySelectorAll(".debug-guide-top, .debug-guide-mid, .debug-guide-bottom"));
  const overlayNodes = Array.from(debugSvgEl.querySelectorAll(".debug-char-slot, .debug-char-label"));
  if (!overlayNodes.length && !guideNodes.length) return false;
  overlayNodes.forEach((node) => {
    targetSvgEl.appendChild(node.cloneNode(true));
  });
  return true;
}

async function decorateOutputWithDebugOverlay(urls, replayMode = "all", completedChars = null) {
  const svgEl = els.outputPreview?.querySelector?.("svg");
  if (!svgEl) return false;
  const debugUrl = debugOutputSvgUrl(urls || {});
  if (!debugUrl) {
    svgEl.querySelectorAll(".debug-char-slot, .debug-char-label, .debug-guide-top, .debug-guide-mid, .debug-guide-bottom").forEach((node) => node.remove());
    return false;
  }
  try {
    const rawSvgText = await fetchOutputText(debugUrl, { noCache: true });
    if (!rawSvgText) return false;
    const injected = injectOutputDebugOverlayFromSvgText(svgEl, rawSvgText);
    if (!injected) return false;
    els.outputPreview.dataset.embeddedGrid = "0";
    els.outputPreview.dataset.debugAsset = "0";
    if (!updateGridGuideLines(els.outputPreview, true)) {
      _applyGuideBands(els.outputPreview, _guideBandsFromSvgMarkup(els.outputPreview, svgEl, rawSvgText));
    }
    applyMyOutputSlotVisibility(
      svgEl,
      String(replayMode || "none"),
      completedChars,
      Number(state.outputLastAnimDuration || 0),
    );
    return true;
  } catch (_err) {
    return false;
  }
}

function setupOutputTabs() {
  outputTabEntries().forEach(([view, el]) => {
    el.addEventListener("click", (event) => {
      if (event.defaultPrevented) return;
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      const replayMode = (view === "svg" || (view === "debug" && isOutputStrokeMode())) ? "all" : "none";
      void setOutputView(view, { replayMode });
    });
  });
  syncOutputTabState();
}

function setupActions() {
  els.replaySvgButton.addEventListener("click", () => {
    const svgEl = els.outputPreview.querySelector("svg");
    playStrokeSequence(svgEl);
  });
  els.toggleOutputGridButton?.addEventListener("click", () => {
    if (!isOutputStrokeMode()) return;
    state.outputGridEnabled = !state.outputGridEnabled;
    applyOutputGridState();
    if (state.lastOutputData) {
      void setOutput(state.lastOutputData, {
        replayMode: "none",
        completedChars: state.lastOutputCompletedChars,
        refreshHistory: false,
      });
    }
  });
  els.rawSvgEditSaveButton?.addEventListener("click", async () => {
    if (currentOutputView() !== "raw_svg") return;
    if (!rawSvgViewEditable()) return;
    const editor = rawSvgEditorEl();
    if (!editor) return;
    if (!state.rawSvgEditMode) {
      setRawSvgEditMode(true);
      editor.focus();
      editor.setSelectionRange?.(editor.value.length, editor.value.length);
      return;
    }
    const outPrefix = currentEditableOutputPrefix();
    if (!outPrefix) {
      setStatus("Raw SVG save failed: no generated output is loaded.", true);
      return;
    }
    try {
      state.rawSvgSavePending = true;
      syncRawSvgEditorButton();
      editor.readOnly = true;
      setStatus("Saving edited raw SVG...");
      const result = await apiPost("/api/output/raw-svg-save", {
        out_prefix: outPrefix,
        history_source: normalizeHistorySource(state.lastOutputData?.history_source || state.historySource),
        raw_svg: editor.value,
        style: buildRawSvgSaveStyle(),
      });
      state.rawSvgDraft = String(editor.value || "");
      state.rawSvgEditMode = false;
      state.rawSvgSavePending = false;
      await setOutput(result, {
        replayMode: "none",
        completedChars: state.lastOutputCompletedChars,
        refreshHistory: false,
      });
      await syncSourceControlsFromGeneratedOutput(result, true);
      await setOutputView("raw_svg", { replayMode: "none", completedChars: state.lastOutputCompletedChars });
      setStatus(result.summary || "Updated generated assets from edited raw SVG.");
    } catch (err) {
      state.rawSvgSavePending = false;
      editor.readOnly = false;
      setStatus(`Raw SVG save failed: ${err.message}`, true);
      syncRawSvgEditorButton();
    }
  });
  els.inputImageFile?.addEventListener("change", syncInputImagePreview);
  els.generateButton.addEventListener("click", async () => {
    const thisMonitorToken = ++state.monitorToken;
    const regenerationPrefix = currentRegenerationPrefix();
    try {
      setStatus("Queueing generation...");
      clearPreviewLoading();
      resetOutputPreviewState(false);
      // Trim so textarea trailing newline / CRLF does not become an extra blank line in prompts or layout.
      const text = String(els.generateText?.value || "").trim();
      const interactionMode = interactionModeValue();
      const sourceCanvasSource = sourceInputSourceValue() === "canvas";
      const sourceImageSource = sourceInputSourceValue() === "image";
      const sourceFontSource = sourceInputSourceValue() === "font";
      const canvasPayload = sourceCanvasSource ? buildInputCanvasPayload() : null;
      const imagePayload = sourceImageSource
        ? await buildInputImagePayload()
        : (sourceFontSource ? await buildFontImagePayload() : null);
      if (sourceCanvasSource && (!canvasPayload || !Array.isArray(canvasPayload.strokes) || !canvasPayload.strokes.length)) {
        throw new Error("Draw handwriting on the sample canvas first.");
      }
      if (sourceImageSource && !imagePayload) {
        throw new Error("Select a handwriting image first.");
      }
      if (sourceFontSource && !imagePayload) {
        throw new Error("Select a font and enter Style Text first.");
      }
      if (!String(text || "").trim()) {
        throw new Error("Enter the target text first.");
      }
      let generateText = text;
      let generateInteraction = interactionMode;
      primeOutputPreviewForLoading();
      setGenerationLoading(true, "", OUTPUT_GENERATION_STAGES);

      if (interactionMode === "conversational") {
        const resolveBody = {
          text,
          ...backendSettings("generate"),
        };
        if (sourceImageSource || sourceFontSource) {
          resolveBody.input_image = imagePayload;
        }
        if (sourceCanvasSource) {
          resolveBody.input_canvas = canvasPayload;
        }
        const resolveRes = await apiPost("/api/conversational/resolve", resolveBody);
        if (thisMonitorToken !== state.monitorToken) return;
        generateText = String(resolveRes?.resolved_text || text).trim() || text;
        generateInteraction = "non_conversational";
      }

      const style = buildGenerateStyle();
      const start = await apiPost("/api/generate/start", {
        text: generateText,
        prompt: text,
        style,
        interaction_mode: generateInteraction,
        history_interaction_mode: interactionMode,
        input_source: sourceInputSourceValue(),
        input_canvas: sourceCanvasSource ? canvasPayload : null,
        input_image: sourceImageSource || sourceFontSource ? imagePayload : null,
        out_prefix: regenerationPrefix || null,
        ...backendSettings("generate"),
      });
      if (thisMonitorToken !== state.monitorToken) return;
      await monitorRun(start.status_url, start, thisMonitorToken);
    } catch (err) {
      if (thisMonitorToken !== state.monitorToken) return;
      showOutputError(err);
    }
  });
}

async function loadProviderDefaults() {
  try {
    const res = await fetch("/api/providers");
    const data = await res.json();
    const defaults = data.defaults || {};
    state.providerDefaults = defaults;
    if (data.default_provider && els.providerName.querySelector(`option[value="${data.default_provider}"]`)) {
      els.providerName.value = data.default_provider;
    } else if (els.providerName.querySelector('option[value="openai"]')) {
      els.providerName.value = "openai";
    } else if (els.providerName.querySelector('option[value="anthropic"]')) {
      els.providerName.value = "anthropic";
    }
    syncProviderModel(els.providerName.value);
    setThinkingOptions(data.thinking_options);

    const availability = data.availability || {};
    for (const option of els.providerName.options) {
      const p = option.value;
      if (availability[p] === false) {
        option.text = `${option.text.replace(" (no key)", "")} (no key)`;
      } else {
        option.text = option.text.replace(" (no key)", "");
      }
    }
  } catch (err) {
    setStatus(`Failed to load provider defaults: ${err.message}`, true);
  }
}

function unlockOutputGuides() {
  if (els.outputPreview) els.outputPreview.dataset.gridGuideLocked = "0";
  refreshAllGridGuideLines(true);
}

function bindTypographyControl(el, options = {}) {
  if (!el) return;
  const event = options.event || "input";
  const update = (flush = false) => {
    el.dataset.userSet = "1";
    options.before?.();
    (flush ? flushTypographyRefreshForCurrentApplication : scheduleTypographyRefreshForCurrentApplication)();
  };
  el.dataset.userSet = "0";
  el.addEventListener(event, () => update());
  if (options.flushOnChange && event !== "change") {
    el.addEventListener("change", () => update(true));
  }
}

(function init() {
  loadProviderDefaults();
  applySourceDefaults(true);
  syncSourceUi();
  setupOutputTabs();
  void setOutputView("svg", { render: false });
  setupActions();
  setupInputCanvas();
  bindTypographyControl(els.generateStrokeWidth, {
    flushOnChange: true,
    before: () => {
      state.typographyEditRevision += 1;
      redrawInputCanvas();
      applyLiveSourceTypographyPreview({ stroke_width: parseNumeric(els.generateStrokeWidth) });
    },
  });
  [els.letterSpacing, els.wordSpacing, els.skewX].forEach((el) => bindTypographyControl(el));
  bindTypographyControl(els.lineHeight, { before: unlockOutputGuides });
  bindTypographyControl(els.fontSize, {
    flushOnChange: true,
    before: unlockOutputGuides,
  });
  [els.generateSpeed, els.replaySpeed].forEach((el) => {
    if (!el) return;
    el.dataset.userSet = "0";
    el.addEventListener("input", () => {
      setSpeedControls(el.value, { source: el, userSet: true });
    });
  });
  bindTypographyControl(els.textColor, {
    before: () => {
      _syncStrokeColorHex();
      redrawInputCanvas();
      if (isSourceFontSource()) void redrawFontSample();
    },
  });
  bindTypographyControl(els.paperBgColor, {
    flushOnChange: true,
    before: () => {
      state.sourcePaperBg = els.paperBgColor.value;
      _syncPaperBgHex();
      if (isSourceFontSource()) void redrawFontSample();
    },
  });
  [els.maxStrokesPerChar, els.maxPointsPerStroke, els.contextCols, els.contextRows].forEach((el) => {
    bindTypographyControl(el);
  });
  els.providerName.addEventListener("change", () => syncProviderModel(els.providerName.value));
  els.providerModel.addEventListener("change", () => void syncThinkingOptions());
  els.providerModel.addEventListener("input", () => void syncThinkingOptions());
  [els.interactionModeNonConversational, els.interactionModeConversational].forEach((el) => {
    el?.addEventListener("change", () => {
      syncSourceUi();
    });
  });
  els.refreshHistoryButton?.addEventListener("click", () => {
    void loadGeneratedHistory({
      source: state.historySource,
      selectOutPrefix: String(state.selectedHistoryOutPrefix || "").trim() || currentOutputResultBase(),
      silent: false,
    });
  });
  els.historySourceTabs?.forEach?.((tab) => {
    tab.addEventListener("click", () => {
      setHistorySource(tab.dataset.historySource || "results");
    });
  });
  els.historySourcePrevious?.addEventListener("click", () => scrollHistorySources(-1));
  els.historySourceNext?.addEventListener("click", () => scrollHistorySources(1));
  els.historySourceScroller?.addEventListener("scroll", syncHistorySourceNavigation, { passive: true });
  requestAnimationFrame(syncHistorySourceNavigation);
  window.addEventListener("resize", () => {
    syncHistorySourceNavigation();
    syncNaturalOutputPreviewLayout();
    unlockOutputGuides();
  });
  els.sourceInputSourceImage?.addEventListener("click", () => setSourceInputSource("image"));
  els.sourceInputSourceCanvas?.addEventListener("click", () => setSourceInputSource("canvas"));
  els.sourceInputSourceFont?.addEventListener("click", () => setSourceInputSource("font"));
  els.sampleFont?.addEventListener("change", () => {
    void redrawFontSample();
  });
  els.styleText?.addEventListener("input", () => {
    if (isSourceFontSource()) void redrawFontSample();
  });
  refreshAllGridGuideLines(true);
  void redrawFontSample();
  void loadGeneratedHistory({ silent: true });
  if (isSourceImageSource() && els.inputImageFile && !els.inputImageFile.files?.length) {
    void loadDefaultSampleImage();
  }
})();

async function loadDefaultSampleImage() {
  try {
    if (
      !isSourceImageSource()
      || !els.inputImageFile
      || els.inputImageFile.files?.length
      || state.selectedHistoryOutPrefix
      || state.historySampleRestorePending
    ) return;
    const resp = await fetch("/samples/lincoln.png");
    if (!resp.ok) return;
    if (
      !isSourceImageSource()
      || !els.inputImageFile
      || els.inputImageFile.files?.length
      || state.selectedHistoryOutPrefix
      || state.historySampleRestorePending
    ) return;
    const blob = await resp.blob();
    if (
      !isSourceImageSource()
      || !els.inputImageFile
      || els.inputImageFile.files?.length
      || state.selectedHistoryOutPrefix
      || state.historySampleRestorePending
    ) return;
    const file = new File([blob], "lincoln.png", { type: "image/png" });
    const dt = new DataTransfer();
    dt.items.add(file);
    els.inputImageFile.files = dt.files;
    await syncInputImagePreview();
  } catch (_e) {
    // best-effort: sample might not exist
  }
}
