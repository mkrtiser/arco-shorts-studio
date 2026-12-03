const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

let state = null;
let selectedVideos = new Set();
let clipFilter = "pending";
let lastJobSignature = "";
let dismissedJobSignature = "";
let lastResultFingerprint = "";
let lastClipFingerprint = "";
let lastQueueFingerprint = "";
let selectionInitialized = false;
let toastTimer = null;
let connectionErrorShown = false;
let refreshTimer = null;
let scheduledRefreshRunning = false;
let creativeRenderStarting = false;
let automaticStatsSyncStarted = false;
let intonationClipId = "";
let intonationSubmitting = false;
const pendingCreativeRenders = new Set();
const creativeRenderSeen = new Set();
const audioLabels = { original: "Оригинал", enhanced: "Скрипка+", mastered: "Профи", intonation: "Интонация" };

function setConnectionState(connected, error = null) {
  const panel = $("#connectionError");
  panel.classList.toggle("hidden", connected);
  document.body.classList.toggle("server-offline", !connected);
  if (!connected && !connectionErrorShown) {
    connectionErrorShown = true;
    toast(error?.message || "Нет связи с локальным приложением");
  }
  if (connected) connectionErrorShown = false;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
    body: options.body && typeof options.body !== "string" ? JSON.stringify(options.body) : options.body,
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `Ошибка ${response.status}`);
  return payload;
}

function toast(message) {
  const element = $("#toast");
  element.textContent = message;
  element.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove("show"), 3200);
}

function formatDuration(seconds) {
  if (!seconds) return "длина неизвестна";
  const value = Math.round(seconds);
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const rest = value % 60;
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}` : `${minutes}:${String(rest).padStart(2, "0")}`;
}

function escapeHtml(value) {
  const node = document.createElement("div");
  node.textContent = value ?? "";
  return node.innerHTML;
}

function switchView(name) {
  $$(".view").forEach(view => view.classList.toggle("active", view.id === `${name}View`));
  $$(".nav-link").forEach(button => button.classList.toggle("active", button.dataset.view === name));
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (name === "clips") renderClips(true);
  if (name === "queue") renderQueue(true);
}

function fillSettings(settings) {
  if (document.activeElement !== $("#performerName")) $("#performerName").value = settings.performer_name || "";
  if (document.activeElement !== $("#aliases")) $("#aliases").value = (settings.aliases || []).join(", ");
  $("#maxResults").value = settings.max_results || 120;
  $("#videosPerRun").value = settings.videos_per_run || 3;
  $("#clipsPerVideo").value = settings.clips_per_video || 8;
  const minDuration = Math.round(Number(settings.min_clip_length_seconds || 19));
  const maxDuration = Math.round(Number(settings.max_clip_length_seconds || 45));
  $("#durationMode").textContent = settings.adaptive_duration === false
    ? `${Math.round(Number(settings.clip_length_seconds || 27))} сек · вручную`
    : `Авто · ${minDuration}–${maxDuration} сек`;
  $("#autoSearch").checked = settings.auto_search_on_start !== false;
}

function renderStats() {
  const stats = state.library.stats;
  $("#foundCount").textContent = stats.found;
  $("#clipsCount").textContent = stats.clips;
  $("#acceptedCount").textContent = stats.accepted;
  $("#navClipCount").textContent = stats.clips;
  $("#navAcceptedCount").textContent = stats.accepted;
  const profile = state.performer_profile || {};
  const discovery = state.performer_discovery || {};
  $("#performerProfileStatus").textContent = profile.ready
    ? profile.automatic
      ? `Найден автоматически · ${profile.reference_count} ракурсов`
      : `Подтверждение личности · ${profile.reference_count} фото`
    : discovery.status === "running"
      ? "Сравниваю лица в готовых клипах…"
      : "Автоматический эталон пока собирается";
  $("#performerProfileHint").textContent = profile.message || discovery.message || "Кадрирование будет привязано к вашему лицу.";
  $("#performerFacePreview").innerHTML = (profile.references || []).slice(0, 5).map(reference =>
    `<img src="/performer-face/${encodeURIComponent(reference.filename)}" alt="Автоматически найденный ракурс главного исполнителя" title="${escapeHtml(reference.source_title || reference.filename)}">`
  ).join("");
  $("#clearPerformerReference").classList.toggle("hidden", !profile.ready);
  const scoring = state.scoring_profile || {};
  $("#scoringProfile").innerHTML = scoring.active
    ? `<b>Оценка учится на ваших публикациях</b><span>${escapeHtml(scoring.message)}. Новые нарезки получают персональные веса удержания и вовлечения.</span>`
    : `<b>Персональная калибровка</b><span>${escapeHtml(scoring.message || "Добавьте статистику трёх клипов")}, и Arco начнёт учитывать именно вашу аудиторию.</span>`;
}

function renderResults(force = false) {
  const results = state.library.search_results || [];
  const section = $("#resultsSection");
  section.classList.toggle("hidden", !results.length);
  if (!results.length) return;
  const fresh = results.filter(item => !item.processed);
  if (!selectionInitialized) {
    fresh.slice(0, Number($("#videosPerRun").value || 3)).forEach(item => selectedVideos.add(item.video_id));
    selectionInitialized = true;
  }
  const fingerprint = results.map(item => `${item.video_id}:${item.processed}:${item.last_seen}`).join("|") + `#${[...selectedVideos].sort().join(",")}`;
  if (!force && fingerprint === lastResultFingerprint) {
    updateSelectedSummary();
    return;
  }
  lastResultFingerprint = fingerprint;
  $("#searchResults").innerHTML = results.map(item => {
    const selected = selectedVideos.has(item.video_id);
    return `<article class="result-card ${selected ? "selected" : ""}" data-video-id="${escapeHtml(item.video_id)}">
      <div class="result-thumb">
        <img src="${escapeHtml(item.thumbnail)}" alt="" loading="lazy">
        <span class="score-chip">совпадение ${Math.round(item.confidence)}%</span>
        ${item.processed ? '<span class="processed-chip">уже обработано</span>' : ""}
        <button class="result-select" aria-label="${selected ? "Убрать из выбора" : "Выбрать"}">${selected ? "✓" : "+"}</button>
      </div>
      <div class="result-body">
        <h3>${escapeHtml(item.title)}</h3>
        <p>${escapeHtml(item.channel || "YouTube")} · ${formatDuration(item.duration)}</p>
        <div class="reason-list">${(item.reasons || []).map(reason => `<span>${escapeHtml(reason)}</span>`).join("")}</div>
      </div>
    </article>`;
  }).join("");
  $$(".result-card").forEach(card => card.addEventListener("click", event => {
    if (event.target.closest("a")) return;
    const id = card.dataset.videoId;
    selectedVideos.has(id) ? selectedVideos.delete(id) : selectedVideos.add(id);
    renderResults(true);
  }));
  updateSelectedSummary();
}

function updateSelectedSummary() {
  $("#selectedSummary").textContent = `${selectedVideos.size} выбрано`;
  $("#processSelected").disabled = selectedVideos.size === 0 || state.job.status === "running";
}

function socialScorePanel(clip) {
  const social = clip.social || {};
  const platforms = social.platforms || {};
  const factors = social.factors || {};
  const factorImportance = social.factor_importance || {};
  const criticalFactors = new Set(social.critical_factors || []);
  const platformLabels = { youtube: "YouTube", tiktok: "TikTok", instagram: "Instagram", facebook: "Facebook" };
  const factorLabels = {
    first_second: "Первая секунда",
    hook: "Подтверждение на 1–3 сек.", retention: "Удерживающая динамика",
    visual_focus: "Исполнитель, скрипка и обе руки",
    payoff: "Музыкальная кульминация",
    shareability: "Хочется сохранить / отправить",
    audience_fit: "Понятность момента",
    loop: "Плавный повтор",
    // Старые клипы остаются читаемыми после обновления модели.
    duration: "Длительность", framing: "Вертикальный кадр",
    continuity: "Спокойный монтаж", audio: "Музыка",
    technical: "Чёткость", intonation: "Интонация",
  };
  const platformEntries = Object.entries(platformLabels).filter(([key]) => Number.isFinite(Number(platforms[key])));
  if (!platformEntries.length) return "";
  const platformHtml = platformEntries.map(([key, label]) =>
    `<span class="platform-score"><b>${label}</b>${Math.round(Number(platforms[key]))}%</span>`
  ).join("");
  const factorHtml = Object.entries(factorLabels)
    .filter(([key]) => Number.isFinite(Number(factors[key])))
    .map(([key, label]) => {
      const importance = Number.isFinite(Number(factorImportance[key])) ? Math.round(Number(factorImportance[key])) : 0;
      const critical = criticalFactors.has(key) ? '<small>ключевой</small>' : '';
      return `<div class="factor-row ${criticalFactors.has(key) ? "critical" : ""}"><span>${label}${critical}</span><i><em style="width:${Math.round(Number(factors[key]))}%"></em></i><b>${Math.round(Number(factors[key]))}%</b><span class="factor-weight">вес ${importance}%</span></div>`;
    })
    .join("");
  const strengths = (social.strengths || []).map(item => `<span class="signal good">+ ${escapeHtml(item)}</span>`).join("");
  const risks = (social.risks || []).map(item => `<span class="signal risk">− ${escapeHtml(item)}</span>`).join("");
  const loopPlan = social.loop_plan || {};
  const rubatoLabel = loopPlan.natural_ending_fallback ? " · повтор только как бонус" : loopPlan.rubato_fallback ? " · живой темп" : "";
  const pulseDetails = Number(loopPlan.pulse_score) > 0
    ? ` · пульс ${Math.round(Number(loopPlan.pulse_score))}%${Number(loopPlan.tempo_bpm) > 0 ? ` · ≈${Math.round(Number(loopPlan.tempo_bpm))} BPM` : ""}`
    : "";
  const loopPlanHtml = loopPlan.label
    ? `<div class="loop-plan"><span>Музыкальный повтор</span><b>${escapeHtml(loopPlan.label)}${rubatoLabel}${pulseDetails}</b><em>${Math.round(Number(loopPlan.score) || 0)}%</em></div>`
    : "";
  const eligibility = social.eligibility || {};
  const eligibilityChecks = eligibility.checks || {};
  const eligibilityHtml = Object.values(eligibilityChecks).length
    ? `<div class="eligibility ${eligibility.passed ? "passed" : "reserve"}">
        <strong>${eligibility.passed ? "Технический допуск пройден" : "Резерв: есть технические ограничения"}</strong>
        <div>${Object.values(eligibilityChecks).map(check => `<span class="${check.passed ? "ok" : "warn"}">${check.passed ? "✓" : "!"} ${escapeHtml(check.label)}</span>`).join("")}</div>
      </div>`
    : "";
  const confidenceHtml = social.confidence
    ? `<span class="score-confidence">уверенность: ${escapeHtml(social.confidence)}</span>`
    : "";
  const selectionNote = social.selection_note
    ? `<p class="selection-note">${escapeHtml(social.selection_note)}</p>`
    : "";
  return `<section class="social-score-panel">
    <div class="platform-scores">${platformHtml}</div>
    ${confidenceHtml}
    <details>
      <summary>Почему такая оценка</summary>
      <div class="factor-list">${factorHtml}</div>
      ${eligibilityHtml}
      ${loopPlanHtml}
      <div class="social-signals">${strengths}${risks}</div>
      ${selectionNote}
      <p>Техника — отдельный допуск и не поднимает балл скучного момента. Повтор даёт бонус, но не отклоняет сильный клип. Это потенциал до публикации, а не прогноз просмотров.</p>
    </details>
  </section>`;
}

function creativePanel(clip) {
  const creative = clip.creative || {};
  const variants = creative.variants || [];
  const selectedId = creative.selected_id || "none";
  const selected = variants.find(item => item.id === selectedId) || variants[0] || {};
  const language = creative.language || "ru";
  const enabled = Boolean(creative.enabled && creative.text);
  const lift = Number(creative.estimated_hook_lift || selected.estimated_hook_lift || 0);
  const score = Number(selected.text_score || 0);
  const languageLabels = { ru: "RU", en: "EN", it: "IT" };
  const languages = Object.entries(languageLabels).map(([key, label]) =>
    `<button type="button" class="creative-language ${language === key ? "active" : ""}" data-language="${key}">${label}</button>`
  ).join("");
  const options = variants.map(variant =>
    `<button type="button" class="creative-option ${selectedId === variant.id ? "active" : ""}" data-variant-id="${escapeHtml(variant.id)}">
      <span>${escapeHtml(variant.label)}${variant.recommended ? " · совет" : ""}</span>
      ${variant.text_score ? `<b>${Math.round(Number(variant.text_score))}%</b>` : ""}
    </button>`
  ).join("");
  return `<section class="creative-panel" data-selected-id="${escapeHtml(selectedId)}">
    <div class="creative-heading">
      <div><span>Подача</span><strong>Текст на первые секунды</strong></div>
      <div class="creative-languages" role="group" aria-label="Язык текста">${languages}</div>
    </div>
    <div class="creative-options">${options}</div>
    <p class="creative-reason">${escapeHtml(selected.reason || creative.recommendation || "Выберите способ подачи")}${enabled && lift ? ` · ожидаемый плюс к хуку: +${Math.round(lift)}` : ""}</p>
    <textarea class="creative-text" maxlength="96" rows="2" placeholder="Ваш короткий текст для первых секунд">${escapeHtml(creative.text || "")}</textarea>
    <div class="creative-footer">
      <span>${enabled ? `подача ${score || "—"}/100 · появление на 0,15 сек` : "чистая версия без текста"}</span>
      <span>${enabled ? (creative.render_ready ? "текст уже вшит в MP4" : "текст виден сразу · вшиваю автоматически") : ""}</span>
    </div>
  </section>`;
}

function trimPanel(clip) {
  const trim = clip.trim || {};
  const baseDuration = Math.max(0, Number(trim.base_duration || (Number(clip.end) - Number(clip.start)) || 0));
  const start = Math.max(0, Number(trim.start || 0));
  const end = Math.min(baseDuration, Number(trim.end || baseDuration));
  const duration = Math.max(0, end - start);
  return `<section class="trim-panel">
    <div class="tool-heading">
      <div><span>Монтаж</span><strong>Длительность готового клипа</strong></div>
      <b class="trim-duration-label">${duration.toFixed(1)} сек</b>
    </div>
    <div class="trim-fields">
      <label>Начало<input class="trim-start" type="number" min="0" max="${Math.max(0, baseDuration - 19).toFixed(1)}" step="0.1" value="${start.toFixed(1)}"><small>сек от начала</small></label>
      <label>Конец<input class="trim-end" type="number" min="19" max="${baseDuration.toFixed(1)}" step="0.1" value="${end.toFixed(1)}"><small>из ${baseDuration.toFixed(1)} сек</small></label>
      <button type="button" class="apply-trim">${trim.edited ? "Обновить длительность" : "Изменить длительность"}</button>
    </div>
    <p>Можно точно убрать вступление или окончание. Вертикальное кадрирование, качество и 60 FPS сохраняются.</p>
  </section>`;
}

function masteringPanel(clip) {
  const mastering = clip.mastering || {};
  const requested = mastering.requested_profile || "auto";
  const options = [
    ["auto", `Авто · ${mastering.label || "определю состав"}`],
    ["solo", "Соло-скрипка"],
    ["piano", "Скрипка + фортепиано"],
    ["orchestra", "Скрипка + оркестр"],
  ].map(([value, label]) => `<option value="${value}" ${requested === value ? "selected" : ""}>${escapeHtml(label)}</option>`).join("");
  return `<section class="mastering-panel">
    <div class="tool-heading">
      <div><span>Звук</span><strong>Профессиональный мастеринг</strong></div>
      <b>${mastering.ready ? "готов" : "отдельно от Скрипка+"}</b>
    </div>
    <div class="mastering-controls">
      <select class="mastering-profile" aria-label="Состав для профессионального мастеринга">${options}</select>
      <button type="button" class="master-audio">${mastering.ready ? "Пересобрать" : "Создать профи-звук"}</button>
    </div>
    <p>${escapeHtml(mastering.description || "Мягкая обработка без потери естественной динамики классической музыки.")}</p>
  </section>`;
}

function intonationMessage(clip, busy = false) {
  const data = clip.intonation || {};
  if (busy) return "Готовлю B: проверяю ноты, оригинал остаётся без изменений.";
  if (data.ready) return "A — оригинал, B — звук с поправками. Переключение сохраняет текущую секунду.";
  if (!clip.original_media_url) return "B недоступна: не найден исходный файл клипа.";
  if (!data.available) return "B недоступна: эта коррекция работает только со скрипкой без сопровождения.";
  const reasons = {
    no_candidates: "нет коротких нот, которые можно уверенно поправить.",
    quiet: "слишком мало отчётливого звука для проверки.",
    mixed: "не удалось надёжно выделить один тон скрипки.",
    uncertain_tuning: "не найден надёжный ориентир для поправки. Если знаешь строй A4, можешь указать его вручную.",
    failed_quality_check: "поправки не прошли проверку высоты и плавности переходов.",
  };
  if (data.status === "no_edits") {
    if (data.reason === "uncertain_tuning" && data.settings?.mode === "passages") {
      return "B не создана: в быстрых пассажах нет надёжного ориентира. «Создать вариант B» проверит и отдельные короткие ноты.";
    }
    return `B не создана: ${reasons[data.reason] || "безопасных правок не найдено."}`;
  }
  return "Создай B, чтобы сравнить интонацию с оригиналом этого же клипа.";
}

function intonationPanel(clip, expanded, busy) {
  const data = clip.intonation || {};
  const settings = data.settings || {};
  const edits = Array.isArray(data.edits) ? data.edits : [];
  const basis = data.reference_hz ? `A4 ≈ ${Number(data.reference_hz).toFixed(1)} Гц` : "по повторениям нот";
  const status = busy ? "Проверяю…" : data.ready ? `Поправок: ${Number(data.applied_count || 0)} · ${basis}`
    : data.status === "no_edits" ? "B не создана" : data.available ? "Только соло" : "B недоступна";
  const reference = Number(settings.reference_hz);
  const confirmed = data.status === "ready" || data.status === "no_edits";
  const fields = data.available ? `<div class="intonation-fields">
    <label>Что править<select class="intonation-mode">
      <option value="passages"${settings.mode !== "short_notes" ? " selected" : ""}>Только быстрые пассажи</option>
      <option value="short_notes"${settings.mode === "short_notes" ? " selected" : ""}>Короткие устойчивые ноты</option>
    </select></label>
    <label>Сила<select class="intonation-strength">
      <option value="gentle"${settings.strength !== "moderate" ? " selected" : ""}>Деликатно · до 10 центов</option>
      <option value="moderate"${settings.strength === "moderate" ? " selected" : ""}>Умеренно · до 16 центов</option>
    </select></label>
    <label>Строй A4, Гц<input type="number" class="intonation-reference" min="415" max="466" step="0.1" inputmode="decimal" placeholder="Авто" value="${reference >= 415 && reference <= 466 ? reference : ""}"></label>
    <label class="intonation-confirm"><input type="checkbox" class="intonation-solo"${confirmed ? " checked" : ""}> Скрипка соло, без сопровождения</label>
    <button type="button" class="correct-intonation"${busy ? " disabled" : ""}>Проверить с этими настройками</button>
  </div>` : "";
  const notes = data.ready && edits.length ? `<ul class="intonation-edits" aria-label="Проверенные изменения">${edits.map(edit => {
    const shift = Number(edit.shift_cents);
    const t = Number(edit.start);
    const format = value => Number(value).toLocaleString("ru-RU", { maximumFractionDigits: 1, signDisplay: "exceptZero" });
    return `<li><button type="button" class="intonation-seek" data-time="${t}">${t.toLocaleString("ru-RU", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} с</button><span>${format(shift)} центов${edit.reference === "context" ? " · по повтору ноты" : ""}</span></li>`;
  }).join("")}</ul>` : "";
  return `<details class="intonation-panel"${expanded ? " open" : ""}>
    <summary><span>Аккуратная интонация</span><b>${escapeHtml(status)}</b></summary>
    <p>${escapeHtml(data.ready ? "Таймкоды ниже ведут к исправленным нотам. В экспорт попадёт выбранная версия." : intonationMessage(clip, busy))}</p>
    ${fields}
    ${notes}
  </details>`;
}

function directorReviewPanel(clip) {
  const review = clip.director_review || {};
  const warnings = review.warnings || [];
  return `<section class="director-review ${review.ready ? "ready" : "attention"}">
    <div class="tool-heading"><div><span>Режиссёрская проверка</span><strong>${escapeHtml(review.summary || "Проверяю")}</strong></div><b>${review.ready ? "готово" : `${warnings.length} замеч.`}</b></div>
    ${warnings.length ? `<div class="director-warnings">${warnings.map(item => `<span><b>${escapeHtml(item.at)}</b>${escapeHtml(item.message)}</span>`).join("")}</div>` : "<p>Лицо, игровая зона, открытие, удержание и финал прошли проверку.</p>"}
  </section>`;
}

function analyticsPanel(clip) {
  const analytics = clip.analytics || {};
  const field = (name, label, value, step = "1") => `<label><span>${label}</span><input class="analytics-${name}" type="number" min="0" step="${step}" value="${Number(value || 0)}"></label>`;
  return `<details class="analytics-panel">
    <summary><span>Ручной ввод статистики</span><b>${Number(analytics.views || 0) > 0 ? `${Number(analytics.views).toLocaleString("ru-RU")} просмотров` : "если API недоступен"}</b></summary>
    <div class="analytics-grid">
      <label><span>Платформа</span><select class="analytics-platform">${["youtube", "instagram", "tiktok", "facebook"].map(item => `<option value="${item}" ${analytics.platform === item ? "selected" : ""}>${item[0].toUpperCase() + item.slice(1)}</option>`).join("")}</select></label>
      ${field("views", "Просмотры", analytics.views)}
      ${field("likes", "Лайки", analytics.likes)}
      ${field("comments", "Комментарии", analytics.comments)}
      ${field("shares", "Отправки", analytics.shares)}
      ${field("saves", "Сохранения", analytics.saves)}
      ${field("follows", "Подписки", analytics.follows)}
      ${field("watch", "Средний просмотр, сек", analytics.average_watch_seconds, "0.1")}
      ${field("completion", "Досмотр, %", analytics.completion_rate, "0.1")}
    </div>
    <button type="button" class="save-analytics">Сохранить и обучить оценку</button>
    <p>После статистики минимум трёх клипов веса меняются осторожно, без переобучения на случайный вирусный ролик.</p>
  </details>`;
}

function platformStatisticsPanel(clip) {
  const publications = clip.publications || {};
  const labels = { youtube: "YouTube", instagram: "Instagram", tiktok: "TikTok", facebook: "Facebook" };
  const cards = Object.entries(labels).map(([platform, label]) => {
    const publication = publications[platform];
    if (!publication) return "";
    const stats = publication.stats || {};
    const number = value => Number(value || 0).toLocaleString("ru-RU");
    const statusLabels = {
      published: "опубликован", processing: "обрабатывается", scheduled: "запланирован",
      uploaded_private: "загружен приватно", failed: "ошибка",
    };
    const metrics = [
      ["Просмотры", stats.views], ["Охват", stats.reach], ["Лайки", stats.likes],
      ["Комментарии", stats.comments], ["Отправки", stats.shares], ["Сохранения", stats.saves],
    ].filter(([, value]) => Number(value || 0) > 0);
    if (Number(stats.average_watch_seconds || 0) > 0) {
      metrics.push(["Средний просмотр", `${Number(stats.average_watch_seconds).toFixed(1)} сек`]);
    }
    if (Number(stats.completion_rate || 0) > 0) {
      metrics.push(["Полный досмотр", `${Number(stats.completion_rate).toFixed(1)}%`]);
    }
    if (Number(stats.drop_off_seconds || 0) > 0) {
      metrics.push(["Массовый уход", `${Number(stats.drop_off_seconds).toFixed(0)} сек`]);
    }
    if (Number(stats.for_you_percent || 0) > 0) {
      metrics.push(["Лента «Для вас»", `${Number(stats.for_you_percent).toFixed(1)}%`]);
    }
    const remote = publication.remote_url
      ? `<a href="${escapeHtml(publication.remote_url)}" target="_blank" rel="noopener">Открыть ↗</a>` : "";
    return `<article class="platform-stat-card platform-${platform}">
      <header><strong>${label}</strong><span>${escapeHtml(statusLabels[publication.status] || publication.status || "связан")}</span>${remote}</header>
      ${metrics.length ? `<div>${metrics.map(([name, value]) => `<span><small>${name}</small><b>${typeof value === "string" ? escapeHtml(value) : number(value)}</b></span>`).join("")}</div>` : '<p>Статистика появится после публикации и первой синхронизации.</p>'}
      ${stats.synced_at ? `<footer>Обновлено ${new Date(stats.synced_at).toLocaleString("ru-RU")}${stats.source === "tiktok_studio" ? " · глубокая статистика TikTok Studio" : ""}</footer>` : ""}
    </article>`;
  }).filter(Boolean);
  if (!cards.length) return "";
  return `<section class="platform-statistics"><div class="tool-heading"><div><span>Статистика из соцсетей</span><strong>Результат именно этого ролика</strong></div></div>${cards.join("")}</section>`;
}

function experimentPanel(clip) {
  const experiment = clip.experiment || {};
  if (!experiment.can_create_b) {
    return `<div class="experiment-badge">Текст · вариант ${escapeHtml(experiment.label || "B")} · сравните текст с чистой версией</div>`;
  }
  return `<button type="button" class="create-experiment">Создать отдельную копию для сравнения текста</button>`;
}

function audioChoice(key, selected, label = audioLabels[key]) {
  return `<button type="button" class="audio-choice ${selected === key ? "active" : ""}" data-audio-version="${key}" aria-pressed="${selected === key}">${label}</button>`;
}

function clipCard(clip, intonationExpanded = false) {
  const reasons = (clip.reasons || []).join(" · ");
  const creative = clip.creative || {};
  const audioUrls = { original: clip.original_media_url, enhanced: clip.enhanced_media_url,
    mastered: clip.mastered_media_url, intonation: clip.intonation_media_url };
  const audioVersion = audioUrls[clip.audio_version] ? clip.audio_version : "original";
  const audioMediaUrl = audioUrls[audioVersion];
  const selectedMediaUrl = creative.render_ready && creative.render_media_url
    ? creative.render_media_url
    : audioMediaUrl;
  const hasSocialScore = Number.isFinite(Number((clip.social || {}).overall));
  const scoreLabel = hasSocialScore
    ? `потенциал ${Math.round(Number(clip.social.overall))}/100`
    : `оценка момента ${Math.round(Number(clip.score))}/100`;
  const busy = intonationClipId === clip.clip_id;
  const intonation = clip.intonation || {};
  const variantB = audioUrls.intonation ? audioChoice("intonation", audioVersion, "B · Интонация")
    : intonation.available
      ? `<button type="button" class="create-intonation-variant"${busy ? " disabled" : ""}>${busy ? "Готовлю B…" : "Создать вариант B · Интонация"}</button>`
      : "";
  const audioControls = `<div class="audio-compare" role="group" aria-label="A/B · сравнение звука">
    ${audioChoice("original", audioVersion, "A · Оригинал")}
    ${variantB}
    ${audioUrls.enhanced ? audioChoice("enhanced", audioVersion) : ""}
    ${audioUrls.mastered ? audioChoice("mastered", audioVersion) : ""}
    <p class="intonation-inline-status" role="status">${escapeHtml(intonationMessage(clip, busy))}</p>
  </div>`;
  const hookText = creative.enabled && !creative.render_ready ? String(creative.text || "") : "";
  return `<article class="clip-card" data-clip-id="${clip.clip_id}" data-decision="${clip.decision}" data-audio-version="${audioVersion}">
    <div class="video-wrap">
      <video controls playsinline preload="metadata" src="${escapeHtml(selectedMediaUrl || clip.media_url)}"></video>
      <span class="clip-rank">${scoreLabel}</span>
      <div class="video-hook-overlay position-${creative.position === "bottom" ? "bottom" : "top"} ${hookText ? "enabled" : ""}" data-start="${Number(creative.start_seconds || 0.15)}" data-duration="${Number(creative.duration_seconds || 2.35)}"><span>${escapeHtml(hookText)}</span></div>
    </div>
    <div class="clip-body">
      <div class="source-line">${escapeHtml(clip.source_title)} · ${Number(clip.start).toFixed(1)}–${Number(clip.end).toFixed(1)} сек</div>
      ${trimPanel(clip)}
      ${audioControls}
      ${intonationPanel(clip, intonationExpanded, busy)}
      ${masteringPanel(clip)}
      ${socialScorePanel(clip)}
      ${directorReviewPanel(clip)}
      ${creativePanel(clip)}
      ${platformStatisticsPanel(clip)}
      ${analyticsPanel(clip)}
      ${experimentPanel(clip)}
      <input class="clip-title" maxlength="100" value="${escapeHtml(clip.title)}" aria-label="Заголовок клипа">
      <textarea class="clip-description" rows="3" aria-label="Описание клипа">${escapeHtml(clip.description)}</textarea>
      <p class="fine-print">${escapeHtml(reasons)}</p>
      <div class="clip-actions">
        <button class="accept">Принять</button>
        <button class="reject">Отклонить</button>
        <button class="reset" aria-label="Вернуть в ожидающие">↺</button>
        <button class="delete" aria-label="Удалить клип навсегда">Удалить</button>
      </div>
    </div>
  </article>`;
}

async function drainCreativeRenders() {
  if (!state || creativeRenderStarting || state.job.status === "running") return;
  const clipId = pendingCreativeRenders.values().next().value;
  if (!clipId) return;
  const clip = (state.library.clips || []).find(item => item.clip_id === clipId);
  if (!clip?.creative?.enabled || !String(clip.creative.text || "").trim()) {
    pendingCreativeRenders.delete(clipId);
    return;
  }
  creativeRenderStarting = true;
  try {
    await api("/api/render-creative", { method: "POST", body: { clip_id: clipId }});
    pendingCreativeRenders.delete(clipId);
    await refresh(false);
    toast("Текст сразу показан в ролике и автоматически вшивается в MP4");
  } catch (error) {
    // Keep the request queued when another long operation is still finishing.
    if (!String(error.message || "").includes("другая задача")) {
      pendingCreativeRenders.delete(clipId);
      toast(error.message);
    }
  } finally {
    creativeRenderStarting = false;
  }
}

async function startCardIntonation(card, quick) {
  const clipId = card.dataset.clipId;
  const clip = state.library.clips.find(item => item.clip_id === clipId);
  if (!clip?.intonation?.available || intonationClipId || state.job.status === "running") {
    toast("Сейчас уже идёт обработка или коррекция недоступна для этого клипа");
    return;
  }
  const panel = $(".intonation-panel", card);
  const wasOpen = panel.open;
  panel.open = true;
  const confirmation = $(".intonation-solo", card);
  const tuning = $(".intonation-reference", card);
  const mode = $(".intonation-mode", card);
  if (!confirmation.checked) {
    if (!quick || !window.confirm("В этом клипе скрипка играет соло, без сопровождения?")) {
      confirmation.focus();
      return;
    }
    confirmation.checked = true;
  }
  if (!tuning.reportValidity()) return;
  const retryShortNotes = clip.intonation.status === "no_edits" && clip.intonation.reason === "uncertain_tuning"
    && clip.intonation.settings?.mode === "passages" && tuning.value === "";
  if (quick && (retryShortNotes || (!wasOpen && !clip.intonation.settings?.mode))) mode.value = "short_notes";

  const controls = $$(".create-intonation-variant, .correct-intonation", card);
  const status = $(".intonation-inline-status", card);
  const previousLabel = status.textContent;
  intonationClipId = clipId;
  intonationSubmitting = true;
  controls.forEach(control => { control.disabled = true; });
  status.textContent = intonationMessage(clip, true);
  lastClipFingerprint = "";
  try {
    await api("/api/intonation", { method: "POST", body: {
      clip_id: clipId, solo_confirmed: true,
      mode: mode.value,
      strength: $(".intonation-strength", card).value,
      reference_hz: tuning.value === "" ? null : tuning.valueAsNumber,
    }});
  } catch (error) {
    intonationClipId = "";
    controls.forEach(control => { control.disabled = false; });
    status.textContent = error.message || previousLabel;
    toast(error.message);
    return;
  } finally {
    intonationSubmitting = false;
  }
  await refresh(false).catch(() => {});
  scheduleRefresh(350);
}

function renderClips(force = false) {
  if (!state) return;
  const clips = (state.library.clips || []).filter(clip => clipFilter === "all" || clip.decision === clipFilter);
  const fingerprint = `${clipFilter}|${intonationClipId}|` + clips.map(clip => `${clip.clip_id}:${clip.decision}:${clip.audio_version}:${clip.media_url}:${clip.original_media_url}:${clip.enhanced_media_url}:${clip.mastered_media_url}:${clip.intonation_media_url}:${clip.title}:${clip.description}:${JSON.stringify(clip.trim || {})}:${JSON.stringify(clip.mastering || {})}:${JSON.stringify(clip.intonation || {})}:${JSON.stringify(clip.social || {})}:${JSON.stringify(clip.creative || {})}:${JSON.stringify(clip.analytics || {})}:${JSON.stringify(clip.publications || {})}:${JSON.stringify(clip.director_review || {})}:${JSON.stringify(clip.experiment || {})}`).join("|");
  if (!force && fingerprint === lastClipFingerprint) return;
  lastClipFingerprint = fingerprint;
  const openIntonation = new Set($$(".intonation-panel[open]", $("#clipFeed")).map(el => el.closest(".clip-card").dataset.clipId));
  $("#clipFeed").innerHTML = clips.map(clip => clipCard(clip, openIntonation.has(clip.clip_id))).join("");
  $("#emptyClips").classList.toggle("hidden", clips.length > 0 || state.library.clips.length > 0);
  if (!clips.length && state.library.clips.length) {
    $("#clipFeed").innerHTML = '<div class="queue-empty">В этом фильтре пока нет клипов.</div>';
  }
  $$(".clip-card").forEach(card => {
    const video = $("video", card);
    const hookOverlay = $(".video-hook-overlay", card);
    const syncHookOverlay = () => {
      if (!hookOverlay || !hookOverlay.classList.contains("enabled")) return;
      const start = Number(hookOverlay.dataset.start || 0.15);
      const end = start + Number(hookOverlay.dataset.duration || 2.35);
      const time = Number(video.currentTime || 0);
      const showAtOpeningPause = video.paused && time < start;
      hookOverlay.classList.toggle("visible", showAtOpeningPause || (time >= start && time <= end));
    };
    video.addEventListener("timeupdate", syncHookOverlay);
    video.addEventListener("seeked", syncHookOverlay);
    video.addEventListener("pause", syncHookOverlay);
    video.addEventListener("play", syncHookOverlay);
    syncHookOverlay();

    const trimStart = $(".trim-start", card);
    const trimEnd = $(".trim-end", card);
    const trimDurationLabel = $(".trim-duration-label", card);
    const syncTrimDuration = () => {
      const duration = Number(trimEnd.value) - Number(trimStart.value);
      trimDurationLabel.textContent = `${Math.max(0, duration).toFixed(1)} сек`;
      trimDurationLabel.classList.toggle("invalid", duration < 19);
    };
    trimStart.addEventListener("input", syncTrimDuration);
    trimEnd.addEventListener("input", syncTrimDuration);
    $(".apply-trim", card).addEventListener("click", async event => {
      const button = event.currentTarget;
      const start = Number(trimStart.value);
      const end = Number(trimEnd.value);
      if (!Number.isFinite(start) || !Number.isFinite(end) || end - start < 19) {
        toast("Оставьте в клипе хотя бы 19 секунд");
        return;
      }
      button.disabled = true;
      button.textContent = "Перерендериваю…";
      try {
        const currentClip = state.library.clips.find(item => item.clip_id === card.dataset.clipId);
        if (currentClip?.creative?.enabled && String(currentClip.creative.text || "").trim()) {
          creativeRenderSeen.add(card.dataset.clipId);
          pendingCreativeRenders.add(card.dataset.clipId);
        }
        await api("/api/trim-clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          trim_start: start,
          trim_end: end,
        }});
        await refresh(false);
        renderClips(true);
        toast(`Создаю версию длительностью ${(end - start).toFixed(1)} сек`);
      } catch (error) {
        button.disabled = false;
        button.textContent = "Изменить длительность";
        toast(error.message);
      }
    });

    $(".master-audio", card).addEventListener("click", async event => {
      const button = event.currentTarget;
      button.disabled = true;
      button.textContent = "Обрабатываю…";
      try {
        const currentClip = state.library.clips.find(item => item.clip_id === card.dataset.clipId);
        if (currentClip?.creative?.enabled && String(currentClip.creative.text || "").trim()) {
          creativeRenderSeen.add(card.dataset.clipId);
          pendingCreativeRenders.add(card.dataset.clipId);
        }
        await api("/api/master-audio", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          profile: $(".mastering-profile", card).value,
        }});
        await refresh(false);
        renderClips(true);
        toast("Создаю отдельную профессиональную версию звука");
      } catch (error) {
        button.disabled = false;
        button.textContent = "Создать профи-звук";
        toast(error.message);
      }
    });

    $(".create-intonation-variant", card)?.addEventListener("click", () => startCardIntonation(card, true));
    $(".correct-intonation", card)?.addEventListener("click", () => startCardIntonation(card, false));
    $$(".intonation-seek", card).forEach(button => button.addEventListener("click", () => {
      video.currentTime = Math.max(0, Number(button.dataset.time) - 0.20);
      video.play().catch(() => {});
    }));

    const saveAnalytics = $(".save-analytics", card);
    saveAnalytics.addEventListener("click", async () => {
      saveAnalytics.disabled = true;
      saveAnalytics.textContent = "Сохраняю…";
      const number = name => Number($( `.analytics-${name}`, card).value || 0);
      try {
        await api("/api/clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          analytics: {
            platform: $(".analytics-platform", card).value,
            views: number("views"), likes: number("likes"), comments: number("comments"),
            shares: number("shares"), saves: number("saves"), follows: number("follows"),
            average_watch_seconds: number("watch"), completion_rate: number("completion"),
          },
        }});
        await refresh(false);
        renderClips(true);
        toast("Статистика сохранена и учтена в персональной оценке");
      } catch (error) {
        saveAnalytics.disabled = false;
        saveAnalytics.textContent = "Сохранить и обучить оценку";
        toast(error.message);
      }
    });

    const experimentButton = $(".create-experiment", card);
    if (experimentButton) experimentButton.addEventListener("click", async () => {
      experimentButton.disabled = true;
      experimentButton.textContent = "Готовлю копию с другим текстом…";
      try {
        await api("/api/create-experiment", { method: "POST", body: { clip_id: card.dataset.clipId }});
        await refresh(false);
        renderClips(true);
        toast("Вариант B создан: текст и чистую версию можно публиковать как A/B-тест");
      } catch (error) {
        experimentButton.disabled = false;
        experimentButton.textContent = "Создать отдельную копию для сравнения текста";
        toast(error.message);
      }
    });

    $$(".creative-language", card).forEach(button => button.addEventListener("click", async () => {
      if (button.classList.contains("active")) return;
      button.disabled = true;
      try {
        await api("/api/clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          creative_language: button.dataset.language,
        }});
        creativeRenderSeen.add(card.dataset.clipId);
        pendingCreativeRenders.add(card.dataset.clipId);
        await refresh(false);
        renderClips(true);
        toast(`Язык подачи: ${button.textContent}`);
      } catch (error) { toast(error.message); }
    }));

    $$(".creative-option", card).forEach(button => button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        await api("/api/clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          creative_variant_id: button.dataset.variantId,
        }});
        creativeRenderSeen.add(card.dataset.clipId);
        pendingCreativeRenders.add(card.dataset.clipId);
        await refresh(false);
        renderClips(true);
      } catch (error) { toast(error.message); }
    }));

    const creativeText = $(".creative-text", card);
    creativeText.addEventListener("change", async () => {
      try {
        await api("/api/clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          creative_text: creativeText.value,
        }});
        creativeRenderSeen.add(card.dataset.clipId);
        pendingCreativeRenders.add(card.dataset.clipId);
        await refresh(false);
        renderClips(true);
      } catch (error) { toast(error.message); }
    });

    const save = async decision => {
      try {
        await api("/api/clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          decision,
          title: $(".clip-title", card).value,
          description: $(".clip-description", card).value,
          audio_version: card.dataset.audioVersion,
        }});
        await refresh(false);
        renderClips(true);
        toast(decision === "accepted" ? "Клип добавлен в очередь" : decision === "rejected" ? "Клип отклонён" : "Решение сброшено");
      } catch (error) { toast(error.message); }
    };
    $(".accept", card).addEventListener("click", () => save("accepted"));
    $(".reject", card).addEventListener("click", () => save("rejected"));
    $(".reset", card).addEventListener("click", () => save("pending"));
    $(".delete", card).addEventListener("click", async () => {
      if (!window.confirm("Удалить этот клип и его версии звука с компьютера? Это действие нельзя отменить.")) return;
      try {
        await api("/api/delete-clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
        }});
        await refresh(false);
        renderClips(true);
        renderQueue(true);
        toast("Клип удалён с компьютера");
      } catch (error) { toast(error.message); }
    });
    $$(".audio-choice", card).forEach(button => button.addEventListener("click", async () => {
      const audioVersion = button.dataset.audioVersion;
      if (audioVersion === card.dataset.audioVersion) return;
      const currentTime = video.currentTime || 0;
      const wasPlaying = !video.paused;
      button.disabled = true;
      try {
        await api("/api/clip", { method: "POST", body: {
          clip_id: card.dataset.clipId,
          audio_version: audioVersion,
        }});
        const oldClip = state.library.clips.find(item => item.clip_id === card.dataset.clipId);
        if (oldClip?.creative?.enabled && String(oldClip.creative.text || "").trim()) {
          creativeRenderSeen.add(card.dataset.clipId);
          pendingCreativeRenders.add(card.dataset.clipId);
        }
        await refresh(false);
        renderClips(true);
        const nextCard = $(`.clip-card[data-clip-id="${CSS.escape(card.dataset.clipId)}"]`);
        const nextVideo = nextCard ? $("video", nextCard) : null;
        if (nextVideo) {
          const restorePosition = () => {
            if (Number.isFinite(nextVideo.duration)) nextVideo.currentTime = Math.min(currentTime, Math.max(0, nextVideo.duration - 0.05));
            if (wasPlaying) nextVideo.play().catch(() => {});
          };
          if (nextVideo.readyState >= 1) restorePosition();
          else nextVideo.addEventListener("loadedmetadata", restorePosition, { once: true });
        }
        lastQueueFingerprint = "";
        toast(`Звук: ${audioLabels[audioVersion] || audioLabels.original}`);
      } catch (error) {
        toast(error.message);
      } finally {
        button.disabled = false;
      }
    }));
  });
}

function renderIntegrations() {
  const integrations = state.integrations || {};
  const labels = { youtube: "YouTube", instagram: "Instagram", tiktok: "TikTok" };
  $("#integrationPanel").innerHTML = Object.entries(labels).map(([platform, label]) => {
    const item = integrations[platform] || {};
    const stateLabel = item.connected ? "Подключён" : item.configured ? "Нужна проверка" : "Не подключён";
    const account = item.account_name || item.account_id || "";
    const capabilities = (item.capabilities || []).map(value => `<span>${escapeHtml(value)}</span>`).join("");
    let controls = "";
    if (platform === "youtube") {
      controls = item.connected
        ? `<button type="button" class="disconnect-integration" data-platform="youtube">Отключить</button>`
        : item.configured
          ? `<button type="button" class="connect-youtube" ${state.job?.status === "running" ? "disabled" : ""}>Войти в YouTube</button>`
          : '<p>Сначала нужен файл <code>client_secrets.json</code>.</p>';
    } else if (platform === "instagram") {
      controls = `${item.connected ? `<button type="button" class="disconnect-integration" data-platform="instagram">Отключить</button>` : ""}
        <div class="manual-instagram"><strong>Обычный аккаунт</strong><p>Можно без API: Arco загрузит выбранный Reel и подпись в отдельный Edge, а финальную публикацию подтвердите вы.</p></div>
        <details class="integration-config" ${item.connected ? "" : "open"}>
          <summary>${item.connected ? "Заменить подключение" : "Подключить API"}</summary>
          <label><span>ID Professional-аккаунта</span><input class="integration-user-id" autocomplete="off" placeholder="1784…"></label>
          <label><span>Тип Meta API</span><select class="integration-origin"><option value="https://graph.instagram.com">Instagram Login</option><option value="https://graph.facebook.com">Facebook Login</option></select></label>
          <label><span>Access token</span><input class="integration-token" type="password" autocomplete="off" placeholder="Токен не показывается после сохранения"></label>
          <button type="button" class="save-integration" data-platform="instagram">Сохранить и проверить</button>
        </details>`;
    } else {
      controls = `${item.connected ? `<button type="button" class="disconnect-integration" data-platform="tiktok">Отключить</button>` : ""}
        <div class="manual-instagram"><strong>Глубокая статистика без API</strong><p>Arco откроет отдельный Edge и прочитает удержание, полный досмотр и источники трафика из вашего TikTok Studio. Войти нужно один раз.</p><button type="button" class="sync-tiktok-studio">Синхронизировать TikTok Studio</button></div>
        <details class="integration-config" ${item.connected ? "" : "open"}>
          <summary>${item.connected ? "Переподключить TikTok" : "Подключить официальный API"}</summary>
          <p>В TikTok Developer Portal добавьте Desktop Redirect URI:<br><code>http://127.0.0.1:8765/oauth/tiktok/callback</code></p>
          <label><span>Client key</span><input class="tiktok-client-key" autocomplete="off" placeholder="Из раздела Credentials"></label>
          <label><span>Client secret</span><input class="tiktok-client-secret" type="password" autocomplete="off" placeholder="Хранится только на этом компьютере"></label>
          <label><span>Видимость публикации</span><select class="integration-privacy"><option value="PUBLIC_TO_EVERYONE">Публично</option><option value="MUTUAL_FOLLOW_FRIENDS">Друзья</option><option value="SELF_ONLY">Только я</option></select></label>
          <button type="button" class="connect-tiktok">Войти в TikTok</button>
        </details>`;
    }
    return `<article class="integration-card ${item.connected ? "connected" : ""}" data-integration="${platform}">
      <header><strong>${label}</strong><span><i></i>${stateLabel}</span></header>
      ${account ? `<b class="integration-account">${escapeHtml(account)}</b>` : `<p>${escapeHtml(item.setup_hint || "")}</p>`}
      ${item.last_error ? `<p class="integration-error">${escapeHtml(item.last_error)}</p>` : ""}
      <div class="integration-capabilities">${capabilities}</div>
      <div class="integration-controls">${controls}</div>
    </article>`;
  }).join("");

  $(".connect-youtube")?.addEventListener("click", async event => {
    event.currentTarget.disabled = true;
    try {
      await api("/api/integrations/connect-youtube", { method: "POST", body: {} });
      await refresh(false);
      toast("Ссылка Google появится в панели задачи — откройте её один раз");
    } catch (error) { toast(error.message); event.currentTarget.disabled = false; }
  });
  $(".connect-tiktok")?.addEventListener("click", async event => {
    const card = event.currentTarget.closest(".integration-card");
    event.currentTarget.disabled = true;
    try {
      const result = await api("/api/integrations/connect-tiktok", {
        method: "POST",
        body: {
          client_key: $(".tiktok-client-key", card).value.trim(),
          client_secret: $(".tiktok-client-secret", card).value.trim(),
          privacy_level: $(".integration-privacy", card).value,
        },
      });
      window.open(result.authorization_url, "_blank", "noopener");
      await refresh(false);
      toast("Подтвердите доступ в TikTok; после возврата Arco подключится автоматически");
    } catch (error) { toast(error.message); event.currentTarget.disabled = false; }
  });
  $(".sync-tiktok-studio")?.addEventListener("click", async event => {
    event.currentTarget.disabled = true;
    try {
      await api("/api/tiktok-studio-sync", { method: "POST", body: {} });
      await refresh(false);
      toast("TikTok Studio открыт: если Edge попросит вход, войдите один раз");
    } catch (error) { toast(error.message); event.currentTarget.disabled = false; }
  });
  $$(".save-integration").forEach(button => button.addEventListener("click", async () => {
    const card = button.closest(".integration-card");
    const platform = button.dataset.platform;
    const token = $(".integration-token", card)?.value.trim() || "";
    button.disabled = true;
    try {
      const body = { platform, access_token: token };
      if (platform === "instagram") {
        body.user_id = $(".integration-user-id", card).value.trim();
        body.graph_origin = $(".integration-origin", card).value;
      } else {
        body.privacy_level = $(".integration-privacy", card).value;
      }
      await api("/api/integrations/configure", { method: "POST", body });
      await refresh(false);
      toast(`${labels[platform]}: проверяю официальный API…`);
    } catch (error) { toast(error.message); button.disabled = false; }
  }));
  $$(".disconnect-integration").forEach(button => button.addEventListener("click", async () => {
    if (!confirm(`Отключить ${labels[button.dataset.platform]} от Arco на этом компьютере?`)) return;
    try {
      await api("/api/integrations/disconnect", { method: "POST", body: { platform: button.dataset.platform } });
      await refresh(false); renderQueue(true);
    } catch (error) { toast(error.message); }
  }));
}

function renderQueue(force = false) {
  if (!state) return;
  const accepted = (state.library.clips || []).filter(clip => clip.decision === "accepted");
  const fingerprint = accepted.map(clip => `${clip.clip_id}:${clip.title}:${clip.decision}:${clip.audio_version}:${clip.media_url}:${JSON.stringify(clip.publications || {})}`).join("|") + `#${state.job.status}:${JSON.stringify(state.integrations || {})}:${state.last_stats_sync || ""}`;
  if (!force && fingerprint === lastQueueFingerprint) return;
  lastQueueFingerprint = fingerprint;
  renderIntegrations();
  $("#queueList").innerHTML = accepted.length ? accepted.map(clip => `<article class="queue-item">
    <video muted preload="metadata" src="${clip.media_url}"></video>
    <div><h3>${escapeHtml(clip.title)}</h3><p>${escapeHtml(clip.source_title)} · потенциал ${Math.round(Number((clip.social || {}).overall ?? clip.score))}/100 · звук: ${audioLabels[clip.audio_version] || audioLabels.original}</p></div>
    <div class="queue-actions"><button class="instagram-assistant" data-instagram-assistant="${clip.clip_id}" ${state.job.status === "running" ? "disabled" : ""}>Подготовить в Instagram</button><button data-remove="${clip.clip_id}">Убрать</button></div>
  </article>`).join("") : '<div class="queue-empty">Примите понравившиеся клипы — они появятся здесь.</div>';
  $$('[data-instagram-assistant]').forEach(button => button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await api("/api/instagram-assistant", { method: "POST", body: { clip_id: button.dataset.instagramAssistant } });
      await refresh(false); renderQueue(true);
      toast("Открываю отдельный Edge и готовлю Reel без API…");
    } catch (error) { toast(error.message); button.disabled = false; }
  }));
  $$('[data-remove]').forEach(button => button.addEventListener("click", async () => {
    await api("/api/clip", { method: "POST", body: { clip_id: button.dataset.remove, decision: "pending" }});
    await refresh(false); renderQueue(true); toast("Клип возвращён в ленту");
  }));
  $("#exportQueue").disabled = accepted.length === 0 || state.job.status === "running";
  ["youtube", "instagram", "tiktok"].forEach(platform => {
    const button = $(`#upload${platform[0].toUpperCase() + platform.slice(1)}`);
    if (button) button.disabled = accepted.length === 0 || state.job.status === "running" || !state.integrations?.[platform]?.connected;
  });
  const hasPublications = (state.library.clips || []).some(clip => Object.keys(clip.publications || {}).length);
  $("#syncStatistics").disabled = state.job.status === "running" || !hasPublications;
  const connected = Object.entries(state.integrations || {})
    .filter(([, value]) => value.connected)
    .map(([key]) => ({ youtube: "YouTube", instagram: "Instagram", tiktok: "TikTok" }[key] || key));
  $("#youtubeHint").textContent = connected.length
    ? `Подключено: ${connected.join(", ")}. Instagram и TikTok публикуются сразу; YouTube использует даты календаря.`
    : "Подключите платформы выше. Access token хранится только локально и не возвращается в браузер.";
}

function renderJob() {
  const job = state.job;
  const panel = $("#jobPanel");
  if (job.status === "idle") return;
  const currentSignature = `${job.kind}:${job.status}:${job.finished_at}`;
  if (dismissedJobSignature === currentSignature) return;
  panel.classList.add("visible");
  panel.classList.toggle("done", job.status === "completed");
  panel.classList.toggle("error", job.status === "error");
  const labels = {
    search: "Поиск записей",
    process: "Монтаж нарезок",
    trim: "Новая длительность клипа",
    mastering: "Профессиональный мастеринг",
    intonation: "Аккуратная интонация",
    export: "Календарь публикаций",
    creative: "Текст в видео",
    youtube: "Загрузка YouTube",
    instagram: "Публикация Instagram",
    instagram_assistant: "Instagram без API",
    tiktok: "Публикация TikTok",
    tiktok_studio: "Глубокая статистика TikTok",
    connect: "Подключение API",
    stats: "Статистика соцсетей",
  };
  $("#jobKind").textContent = labels[job.kind] || "Задача";
  $("#jobMessage").textContent = job.message || "Работаю…";
  $("#jobLogs").textContent = (job.logs || []).join("\n");
  const oauthLine = [...(job.logs || [])].reverse().find(line => String(line).startsWith("GOOGLE_OAUTH_URL "));
  const actionLink = $("#jobActionLink");
  if (oauthLine && job.status === "running") {
    actionLink.href = oauthLine.slice("GOOGLE_OAUTH_URL ".length).trim();
    actionLink.classList.add("visible");
  } else {
    actionLink.removeAttribute("href");
    actionLink.classList.remove("visible");
  }
  $("#closeJob").style.display = job.status === "running" ? "none" : "block";
  const signature = `${job.status}:${job.finished_at}`;
  if (lastJobSignature && signature !== lastJobSignature && ["completed", "error"].includes(job.status)) {
    toast(job.status === "completed" ? "Задача завершена" : job.message);
    if (job.status === "completed" && job.kind === "process") {
      selectedVideos.clear();
      selectionInitialized = false;
    }
  }
  lastJobSignature = signature;
}

async function refresh(render = true) {
  try {
    state = await api("/api/state");
    setConnectionState(true);
  } catch (error) {
    setConnectionState(false, error);
    throw error;
  }
  if (render) fillSettings(state.settings);
  if (intonationClipId && !intonationSubmitting && (
    state.job.kind !== "intonation" || state.job.status !== "running"
  )) intonationClipId = "";
  renderStats();
  renderResults(false);
  renderJob();
  if ($("#clipsView").classList.contains("active")) renderClips(false);
  if ($("#queueView").classList.contains("active")) renderQueue(false);
  updateSelectedSummary();
  (state.library.clips || []).forEach(clip => {
    if (
      clip.creative?.enabled
      && String(clip.creative.text || "").trim()
      && !clip.creative.render_ready
      && !creativeRenderSeen.has(clip.clip_id)
    ) {
      creativeRenderSeen.add(clip.clip_id);
      pendingCreativeRenders.add(clip.clip_id);
    }
  });
  queueMicrotask(() => drainCreativeRenders());
}

$("#searchForm").addEventListener("submit", async event => {
  event.preventDefault();
  try {
    selectedVideos.clear();
    selectionInitialized = false;
    await api("/api/search", { method: "POST", body: {
      performer_name: $("#performerName").value,
      aliases: $("#aliases").value,
      auto_search_on_start: $("#autoSearch").checked,
      max_results: Number($("#maxResults").value || 120),
    }});
    await refresh(false);
  } catch (error) { toast(error.message); }
});

$("#processSelected").addEventListener("click", async () => {
  if (!selectedVideos.size) return;
  try {
    await api("/api/process", { method: "POST", body: {
      video_ids: [...selectedVideos],
      videos_per_run: Number($("#videosPerRun").value),
      clips_per_video: Number($("#clipsPerVideo").value),
      adaptive_duration: true,
      min_clip_length_seconds: 19,
      max_clip_length_seconds: 45,
    }});
    await refresh(false);
  } catch (error) { toast(error.message); }
});

async function addYoutubeUrl() {
  const input = $("#youtubeUrl");
  const button = $("#addYoutubeUrl");
  const url = input.value.trim();
  if (!url) {
    toast("Вставьте ссылку на отдельное видео YouTube");
    input.focus();
    return;
  }
  button.disabled = true;
  button.textContent = "Проверяю…";
  try {
    const result = await api("/api/add-youtube-url", {
      method: "POST",
      body: { url },
    });
    selectedVideos.add(result.video_id);
    selectionInitialized = true;
    input.value = "";
    await refresh(false);
    renderResults(true);
    $("#resultsSection").scrollIntoView({ behavior: "smooth" });
    toast("Запись добавлена и выбрана для нарезки");
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Добавить";
  }
}

$("#addYoutubeUrl").addEventListener("click", addYoutubeUrl);
$("#youtubeUrl").addEventListener("keydown", event => {
  if (event.key !== "Enter") return;
  event.preventDefault();
  addYoutubeUrl();
});

$("#videoUpload").addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  try {
    toast("Добавляю видео в библиотеку…");
    const response = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Не удалось добавить видео");
    selectedVideos.add(result.video_id);
    selectionInitialized = true;
    await refresh(false);
    renderResults(true);
    $("#resultsSection").scrollIntoView({ behavior: "smooth" });
    toast("Видео добавлено и выбрано для нарезки");
  } catch (error) { toast(error.message); }
  event.target.value = "";
});

$("#performerReference").addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  try {
    toast("Проверяю лицо и создаю локальный эталон…");
    const response = await fetch("/api/performer-reference", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Не удалось добавить фотографию");
    await refresh(false);
    renderStats();
    toast(`Эталон обновлён: ${result.reference_count} фото`);
  } catch (error) { toast(error.message); }
  event.target.value = "";
});

$("#clearPerformerReference").addEventListener("click", async () => {
  if (!window.confirm("Удалить локальные эталонные фотографии? Уже созданные клипы не изменятся.")) return;
  try {
    await api("/api/clear-performer-reference", { method: "POST", body: {} });
    await refresh(false);
    renderStats();
    toast("Эталон лица удалён");
  } catch (error) { toast(error.message); }
});

$("#autoPerformerReference").addEventListener("click", async event => {
  event.currentTarget.disabled = true;
  try {
    await api("/api/auto-performer-reference", { method: "POST", body: {} });
    await refresh(false);
    toast("Arco сравнивает лица в уже готовых клипах");
  } catch (error) { toast(error.message); }
  finally { event.currentTarget.disabled = false; }
});

$("#exportQueue").addEventListener("click", async () => {
  try {
    await api("/api/export", { method: "POST", body: {} });
    await refresh(false);
    renderQueue(true);
    toast("Создаю календарь и итоговые MP4…");
  } catch (error) { toast(error.message); }
});

async function publishPlatform(platform, label, question) {
  if (!confirm(question)) return;
  try {
    await api("/api/publish-platform", { method: "POST", body: { platform } });
    await refresh(false);
    toast(`${label}: публикация началась`);
  } catch (error) { toast(error.message); }
}

$("#uploadYoutube").addEventListener("click", () => publishPlatform(
  "youtube", "YouTube", "Загрузить принятые клипы в YouTube как приватные и назначить даты публикации?"
));
$("#uploadInstagram").addEventListener("click", () => publishPlatform(
  "instagram", "Instagram", "Опубликовать все ещё не отправленные принятые клипы в Instagram Reels прямо сейчас?"
));
$("#uploadTiktok").addEventListener("click", () => publishPlatform(
  "tiktok", "TikTok", "Отправить все ещё не опубликованные принятые клипы в TikTok сейчас с выбранной видимостью?"
));

$("#syncStatistics").addEventListener("click", async () => {
  try {
    await api("/api/sync-statistics", { method: "POST", body: {} });
    await refresh(false);
    toast("Получаю свежую статистику официальных API…");
  } catch (error) { toast(error.message); }
});

$$('.nav-link').forEach(button => button.addEventListener("click", () => switchView(button.dataset.view)));
$$('[data-go]').forEach(button => button.addEventListener("click", () => switchView(button.dataset.go)));
$$('.filter').forEach(button => button.addEventListener("click", () => {
  clipFilter = button.dataset.filter;
  $$('.filter').forEach(item => item.classList.toggle("active", item === button));
  renderClips(true);
}));
$("#toggleLogs").addEventListener("click", () => $("#jobPanel").classList.toggle("logs-open"));
$("#closeJob").addEventListener("click", () => {
  const job = state.job;
  dismissedJobSignature = `${job.kind}:${job.status}:${job.finished_at}`;
  $("#jobPanel").classList.remove("visible");
});

async function boot() {
  try {
    await refresh(true);
    const hasLinkedPosts = (state.library.clips || []).some(clip => Object.keys(clip.publications || {}).length);
    const hasConnectedApi = Object.values(state.integrations || {}).some(item => item.connected);
    if (hasLinkedPosts && hasConnectedApi && !automaticStatsSyncStarted && state.job.status !== "running") {
      automaticStatsSyncStarted = true;
      await api("/api/sync-statistics", { method: "POST", body: {} });
      await refresh(false);
    }
    const results = state.library.search_results || [];
    const dates = results.map(item => Date.parse(item.last_seen || 0)).filter(Boolean);
    const stale = !dates.length || Date.now() - Math.max(...dates) > 24 * 60 * 60 * 1000;
    if (state.settings.auto_search_on_start && state.settings.performer_name && stale && state.job.status !== "running") {
      await api("/api/search", { method: "POST", body: {
        performer_name: state.settings.performer_name,
        aliases: state.settings.aliases,
        auto_search_on_start: true,
      }});
    }
  } catch (error) { toast(error.message); }
  scheduleRefresh();
}

function scheduleRefresh(delay = null) {
  clearTimeout(refreshTimer);
  const busy = state?.job?.status === "running";
  const nextDelay = delay ?? (document.hidden ? 30000 : busy ? 1500 : 8000);
  refreshTimer = setTimeout(async () => {
    if (scheduledRefreshRunning) {
      scheduleRefresh(1000);
      return;
    }
    scheduledRefreshRunning = true;
    try {
      await refresh(false);
    } catch (_) {
      // The visible connection panel explains the failure and the next
      // scheduled attempt reconnects automatically.
    } finally {
      scheduledRefreshRunning = false;
      scheduleRefresh();
    }
  }, nextDelay);
}

document.addEventListener("visibilitychange", () => scheduleRefresh(document.hidden ? 30000 : 100));

boot();
