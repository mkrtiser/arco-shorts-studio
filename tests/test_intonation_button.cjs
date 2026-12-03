const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const vm = require("node:vm");

const script = readFileSync(join(__dirname, "..", "web", "app.js"), "utf8");
// Load real card rendering and event logic without starting the page's poller.
const declarations = script.slice(0, script.indexOf('\n$("#searchForm").addEventListener'));
const fixture = {
  clip_id: "clip-1", title: "Solo", description: "", source_title: "Solo",
  start: 10, end: 32, audio_version: "original", decision: "pending",
  original_media_url: "/media/clip-1?audio=original",
  intonation: { available: true, ready: false },
  experiment: { can_create_b: true },
};

function page(clip = fixture) {
  const context = vm.createContext({ clip, requests: [], acceptSolo: true, prompts: 0, notices: [] });
  vm.runInContext(declarations, context);
  vm.runInContext(`
    state = { library: { clips: [clip] }, job: { status: "idle" } };
    escapeHtml = value => String(value ?? "");
    window = { confirm: () => { prompts += 1; return acceptSolo; } };
    api = async (url, options) => { requests.push({ url, body: options.body }); };
    refresh = async () => {};
    scheduleRefresh = () => {};
    toast = msg => notices.push(msg);
    trimPanel = masteringPanel = socialScorePanel = directorReviewPanel =
      creativePanel = platformStatisticsPanel = analyticsPanel = () => "";
    const fields = {
      ".intonation-panel": { open: false },
      ".intonation-solo": { checked: false, focus() {} },
      ".intonation-mode": { value: "passages" },
      ".intonation-reference": { value: "", reportValidity: () => true },
      ".intonation-strength": { value: "gentle" },
      ".intonation-inline-status": { textContent: "" },
    };
    const controls = [{ disabled: false }, { disabled: false }];
    const card = {
      dataset: { clipId: clip.clip_id },
      querySelector: selector => fields[selector],
      querySelectorAll: () => controls,
    };
  `, context);
  return { context, run: code => vm.runInContext(code, context) };
}

test("the create-B action sits beside A and launches only the current clip's intonation", async () => {
  const { context, run } = page();
  const markup = run("clipCard(clip)");
  assert.match(markup, /A · Оригинал[\s\S]*class="create-intonation-variant"[^>]*>Создать вариант B · Интонация/);
  assert.match(markup, /class="create-experiment"[^>]*>Создать отдельную копию для сравнения текста/);
  await run("startCardIntonation(card, true)");
  assert.equal(context.prompts, 1);
  assert.equal(context.requests.length, 1);
  assert.deepEqual(JSON.parse(JSON.stringify(context.requests[0])), {
    url: "/api/intonation",
    body: { clip_id: "clip-1", solo_confirmed: true, mode: "short_notes", strength: "gentle", reference_hz: null },
  });
  assert.equal(run('fields[".intonation-panel"].open'), true);
  assert.match(run("clipCard(clip)"), /Готовлю B…/);
});

test("B plays from the same card after a result, while A remains selected", () => {
  const { run } = page({
    ...fixture,
    intonation_media_url: "/media/clip-1?audio=intonation",
    intonation: { available: true, ready: true, applied_count: 2, reference_hz: 442 },
  });
  const markup = run("clipCard(clip)");
  assert.match(markup, /data-audio-version="original" aria-pressed="true">A · Оригинал/);
  assert.match(markup, /data-audio-version="intonation" aria-pressed="false">B · Интонация/);
  assert.doesNotMatch(markup, /class="create-intonation-variant"/);
});

test("without safe corrections there is a visible reason and no fake B track", () => {
  const { run } = page({
    ...fixture, intonation: { available: true, status: "no_edits", reason: "uncertain_tuning" },
  });
  const markup = run("clipCard(clip)");
  assert.match(markup, /intonation-inline-status[^>]*>B не создана: не найден надёжный ориентир/);
  assert.doesNotMatch(markup, /data-audio-version="intonation"/);
});

test("the B retry checks short notes when the automatic fast passage check lacked a reference", async () => {
  const { context, run } = page({
    ...fixture, intonation: { available: true, status: "no_edits", reason: "uncertain_tuning", settings: { mode: "passages" } },
  });
  assert.match(run("clipCard(clip)"), /«Создать вариант B» проверит и отдельные короткие ноты/);
  await run("startCardIntonation(card, true)");
  assert.equal(context.requests[0].body.mode, "short_notes");
  assert.equal(context.requests[0].body.reference_hz, null);
});

test("the manual settings check leaves the selected mode intact", async () => {
  const { context, run } = page({
    ...fixture, intonation: { available: true, status: "no_edits", reason: "uncertain_tuning", settings: { mode: "passages" } },
  });
  await run('fields[".intonation-solo"].checked = true; startCardIntonation(card, false)');
  assert.equal(context.requests[0].body.mode, "passages");
});

test("a repeat-based result doesn't show a fabricated A4 frequency", () => {
  const { run } = page({
    ...fixture, intonation_media_url: "/media/clip-1?audio=intonation",
    intonation: { available: true, ready: true, applied_count: 1, reference_hz: null },
  });
  const markup = run("clipCard(clip)");
  assert.match(markup, /Поправок: 1 · по повторениям нот/);
  assert.doesNotMatch(markup, /A4 ≈/);
});

test("declining solo confirmation sends no request", async () => {
  const { context, run } = page();
  context.acceptSolo = false;
  await run("startCardIntonation(card, true)");
  assert.equal(context.requests.length, 0);
  assert.equal(run('fields[".intonation-panel"].open'), true);
});
