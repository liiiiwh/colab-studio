import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const INDEX_PATH = path.join(ROOT, "web", "index.html");
const PANEL_JS_PATH = path.join(ROOT, "web", "panel.js");
const STYLE_CSS_PATH = path.join(ROOT, "web", "style.css");

function loadPanelModule() {
  globalThis.__PANEL_DISABLE_AUTOBOOT__ = true;
  const loaded = require(PANEL_JS_PATH);
  return loaded && loaded.createPanelApp ? loaded : globalThis.__COLAB_PANEL__;
}

// --- Lightweight real-HTML DOM harness (boundary-only test fixture) ---

const VOID_TAGS = new Set(["meta", "link", "input", "img", "br", "hr"]);

class FakeOption {
  constructor(text = "", value = text) {
    this.tagName = "OPTION";
    this.textContent = String(text);
    this.value = String(value);
    this.attributes = new Map([["value", this.value]]);
    this.children = [];
    this.selected = false;
  }
  getAttribute(name) {
    return this.attributes.get(name.toLowerCase()) ?? null;
  }
  setAttribute(name, val) {
    const k = name.toLowerCase();
    this.attributes.set(k, String(val ?? ""));
    if (k === "value") this.value = String(val ?? "");
    if (k === "selected") this.selected = true;
  }
}

class FakeClassList {
  constructor(el) {
    this._el = el;
  }
  _set() {
    return new Set(
      (this._el.className || "")
        .split(/\s+/)
        .map((s) => s.trim())
        .filter(Boolean)
    );
  }
  _save(set) {
    this._el.className = [...set].join(" ");
  }
  add(...names) {
    const set = this._set();
    for (const n of names) if (n) set.add(n);
    this._save(set);
  }
  remove(...names) {
    const set = this._set();
    for (const n of names) set.delete(n);
    this._save(set);
  }
  toggle(name, force) {
    const set = this._set();
    const shouldAdd = force === undefined ? !set.has(name) : Boolean(force);
    if (shouldAdd) set.add(name);
    else set.delete(name);
    this._save(set);
    return shouldAdd;
  }
  contains(name) {
    return this._set().has(name);
  }
}

class FakeElement {
  constructor(tagName, attrs = {}) {
    this.tagName = tagName.toUpperCase();
    this.attributes = new Map();
    this.children = [];
    this.parentNode = null;
    this._text = "";
    this._listeners = new Map();
    this.hidden = false;
    this.disabled = false;
    this.required = false;
    this.checked = false;
    this.open = false;
    this.multiple = false;
    this._value = "";
    this.files = [];
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.clientHeight = 0;
    this.classList = new FakeClassList(this);
    this.dataset = new Proxy(
      {},
      {
        get: (_t, prop) => {
          const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
          return this.attributes.get(attr);
        },
        set: (_t, prop, val) => {
          const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
          this.attributes.set(attr, String(val));
          return true;
        },
      }
    );

    for (const [k, v] of Object.entries(attrs)) {
      this.setAttribute(k, v);
    }
  }

  get id() {
    return this.attributes.get("id") || "";
  }
  set id(v) {
    this.setAttribute("id", v);
  }

  get className() {
    return this.attributes.get("class") || "";
  }
  set className(v) {
    this.setAttribute("class", v);
  }

  get href() {
    return this.attributes.get("href") || "";
  }
  set href(v) {
    this.setAttribute("href", v);
  }

  get src() {
    return this.attributes.get("src") || "";
  }
  set src(v) {
    this.setAttribute("src", v);
  }

  get target() {
    return this.attributes.get("target") || "";
  }
  set target(v) {
    this.setAttribute("target", v);
  }

  get rel() {
    return this.attributes.get("rel") || "";
  }
  set rel(v) {
    this.setAttribute("rel", v);
  }

  get alt() {
    return this.attributes.get("alt") || "";
  }
  set alt(v) {
    this.setAttribute("alt", v);
  }

  get download() {
    return this.attributes.get("download") || "";
  }
  set download(v) {
    this.setAttribute("download", v);
  }

  get title() {
    return this.attributes.get("title") || "";
  }
  set title(v) {
    this.setAttribute("title", v);
  }

  get placeholder() {
    return this.attributes.get("placeholder") || "";
  }
  set placeholder(v) {
    this.setAttribute("placeholder", v);
  }

  get accept() {
    return this.attributes.get("accept") || "";
  }
  set accept(v) {
    this.setAttribute("accept", v);
  }

  get min() {
    return this.attributes.get("min") || "";
  }
  set min(v) {
    this.setAttribute("min", v);
  }

  get max() {
    return this.attributes.get("max") || "";
  }
  set max(v) {
    this.setAttribute("max", v);
  }

  get step() {
    return this.attributes.get("step") || "";
  }
  set step(v) {
    this.setAttribute("step", v);
  }

  get rows() {
    return Number(this.attributes.get("rows") || 0);
  }
  set rows(v) {
    this.setAttribute("rows", v);
  }

  get htmlFor() {
    return this.attributes.get("for") || "";
  }
  set htmlFor(v) {
    this.setAttribute("for", v);
  }

  get controls() {
    return this.attributes.has("controls");
  }
  set controls(v) {
    if (v) this.setAttribute("controls", "");
    else this.removeAttribute("controls");
  }

  get playsInline() {
    return this.attributes.has("playsinline");
  }
  set playsInline(v) {
    if (v) this.setAttribute("playsinline", "");
    else this.removeAttribute("playsinline");
  }

  get type() {
    return this.attributes.get("type") || "";
  }
  set type(v) {
    this.setAttribute("type", v);
  }

  get options() {
    if (this.tagName !== "SELECT") return [];
    const out = [];
    for (const c of this.children) {
      if (c.tagName === "OPTION") {
        out.push(c);
      } else if (c.tagName === "OPTGROUP" && Array.isArray(c.children)) {
        for (const sub of c.children) {
          if (sub.tagName === "OPTION") out.push(sub);
        }
      }
    }
    return out;
  }

  get length() {
    return this.tagName === "SELECT" ? this.options.length : 0;
  }

  get value() {
    if (this.tagName === "SELECT") {
      if (this._value !== "" && this.options.some((o) => o.value === this._value)) {
        return this._value;
      }
      const selected = this.options.find((o) => o.selected);
      if (selected) return selected.value;
      return this.options[0]?.value ?? this._value;
    }
    return this._value;
  }
  set value(v) {
    this._value = String(v ?? "");
  }

  add(opt) {
    this.append(opt);
    if (this.tagName === "SELECT" && this.options.length === 1 && !this._value) {
      this._value = opt.value;
    }
  }

  get textContent() {
    if (this.children.length === 0) return this._text;
    return this._text + this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.children = [];
    this._text = String(v ?? "");
  }

  setAttribute(name, value) {
    const key = name.toLowerCase();
    const str = String(value ?? "");
    this.attributes.set(key, str);
    if (key === "hidden") this.hidden = true;
    else if (key === "disabled") this.disabled = true;
    else if (key === "required") this.required = true;
    else if (key === "checked") this.checked = true;
    else if (key === "open") this.open = true;
    else if (key === "multiple") this.multiple = true;
    else if (key === "value") this._value = str;
  }

  getAttribute(name) {
    return this.attributes.get(name.toLowerCase()) ?? null;
  }

  hasAttribute(name) {
    return this.attributes.has(name.toLowerCase());
  }

  removeAttribute(name) {
    const key = name.toLowerCase();
    this.attributes.delete(key);
    if (key === "hidden") this.hidden = false;
    else if (key === "disabled") this.disabled = false;
    else if (key === "required") this.required = false;
    else if (key === "checked") this.checked = false;
    else if (key === "open") this.open = false;
    else if (key === "multiple") this.multiple = false;
  }

  append(...nodes) {
    for (const node of nodes) {
      if (typeof node === "string") {
        const span = new FakeElement("SPAN");
        span._text = node;
        span.parentNode = this;
        this.children.push(span);
      } else if (node) {
        node.parentNode = this;
        this.children.push(node);
      }
    }
  }

  replaceChildren(...nodes) {
    this.children = [];
    this._text = "";
    this.append(...nodes);
    if (this.tagName === "SELECT" && this.options.length === 0) {
      this._value = "";
    }
  }

  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }

  async dispatchEvent(event) {
    const ev = typeof event === "string" ? { type: event } : event;
    ev.target = ev.target || this;
    ev.currentTarget = this;
    ev.defaultPrevented = false;
    ev.preventDefault = () => {
      ev.defaultPrevented = true;
    };
    const propHandler = this["on" + ev.type];
    if (typeof propHandler === "function") {
      await propHandler.call(this, ev);
    }
    for (const fn of this._listeners.get(ev.type) || []) {
      await fn.call(this, ev);
    }
    return !ev.defaultPrevented;
  }

  click() {
    return this.dispatchEvent({ type: "click" });
  }

  focus() {}

  querySelectorAll(selector) {
    const results = [];
    const matchOne = (el, sel) => {
      if (sel.startsWith("#")) return el.id === sel.slice(1);
      if (sel.startsWith(".")) return Boolean(el.classList && el.classList.contains(sel.slice(1)));
      const tagClass = sel.match(/^([a-z0-9-]+)\.([a-z0-9_-]+)$/i);
      if (tagClass) {
        return el.tagName === tagClass[1].toUpperCase() && Boolean(el.classList && el.classList.contains(tagClass[2]));
      }
      const attrMatch = sel.match(/^([a-z0-9-]+)?\[([a-z0-9-]+)(?:=["']?([^\]"']+)["']?)?\]$/i);
      if (attrMatch) {
        const [, tag, attr, val] = attrMatch;
        if (tag && el.tagName !== tag.toUpperCase()) return false;
        if (typeof el.hasAttribute !== "function" || !el.hasAttribute(attr)) return false;
        return val === undefined ? true : el.getAttribute(attr) === val;
      }
      return el.tagName === sel.toUpperCase();
    };
    const walk = (node) => {
      for (const child of node.children) {
        if (matchOne(child, selector)) results.push(child);
        walk(child);
      }
    };
    walk(this);
    return results;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

function parseAttrs(raw) {
  const attrs = {};
  const re = /([a-zA-Z_:][-a-zA-Z0-9_:.]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(raw))) {
    attrs[m[1]] = m[2] ?? m[3] ?? m[4] ?? "";
  }
  return attrs;
}

function parseHtmlDocument(html) {
  const root = new FakeElement("DOCUMENT");
  const stack = [root];
  const tokenRe = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/gi;
  let m;
  while ((m = tokenRe.exec(html))) {
    if (m[1]) {
      const closeTag = m[1].toUpperCase();
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === closeTag) {
          stack.length = i;
          break;
        }
      }
    } else if (m[2]) {
      const tag = m[2].toLowerCase();
      const attrs = parseAttrs(m[3] || "");
      const el = tag === "option" ? new FakeOption("", attrs.value ?? "") : new FakeElement(tag, attrs);
      if (tag === "option") {
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
      }
      stack[stack.length - 1].append(el);
      if (!VOID_TAGS.has(tag) && !(m[3] || "").trim().endsWith("/")) {
        stack.push(el);
      }
    } else if (m[4]) {
      const text = m[4];
      const current = stack[stack.length - 1];
      if (current && text.trim()) {
        if (current.tagName === "OPTION") {
          current.textContent = (current.textContent + text).trim();
        } else if (current.children.length === 0) {
          current._text += text;
        }
      }
    }
  }

  return {
    root,
    documentElement: root.querySelector("html") || root,
    body: root.querySelector("body") || root,
    createElement(tag) {
      return new FakeElement(tag);
    },
    getElementById(id) {
      return root.querySelector("#" + id);
    },
    querySelector(sel) {
      return root.querySelector(sel);
    },
    querySelectorAll(sel) {
      return root.querySelectorAll(sel);
    },
  };
}

// --- Slice 1: 4-Zone HTML Structure, Strict CSP, Zero Consent Checkboxes & Clean Copy ---

test("Slice 1: 4-zone Studio HTML satisfies strict CSP, omits consent checkboxes and decorative emojis, and keeps script editing tucked inside collapsed details", () => {
  const html = fs.readFileSync(INDEX_PATH, "utf8");
  const panelJs = fs.readFileSync(PANEL_JS_PATH, "utf8");
  assert.ok(fs.existsSync(STYLE_CSS_PATH), "web/style.css must exist");

  assert.match(html, /<link\b[^>]*rel="stylesheet"[^>]*href="\/style\.css"[^>]*>/i);
  assert.match(html, /<script\b[^>]*defer[^>]*src="\/panel\.js"[^>]*><\/script>/i);

  // Strict CSP: zero inline scripts, zero inline event handlers, zero inline style attributes
  const scriptTags = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
  assert.equal(scriptTags.length, 1, "expected exactly one external script tag");
  assert.equal(scriptTags[0][2].trim(), "", "script tag must contain no inline code");
  assert.doesNotMatch(html, /\son[a-z]+\s*=/i, "must not contain inline event handlers");
  assert.doesNotMatch(html, /\sstyle\s*=/i, "must not contain inline style attributes");

  // Clean developer copy: no decorative emojis anywhere in HTML/CSS/JS
  const styleCss = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  for (const [name, src] of [
    ["web/index.html", html],
    ["web/style.css", styleCss],
    ["web/panel.js", panelJs],
  ]) {
    assert.doesNotMatch(src, /[✨▶⏹⚙🛠☁️🔥🚀🎉💡📌✅❌⚠️]/u, `${name} must not contain decorative emojis`);
  }

  // Strict DOM & browser API safety in web/panel.js
  assert.doesNotMatch(panelJs, /\b(innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\()\b/, "panel.js must use safe DOM APIs only");
  assert.doesNotMatch(panelJs, /\.options\.(some|map|filter|find)\b/, "HTMLOptionsCollection does not implement Array methods directly");

  const doc = parseHtmlDocument(html);
  // 4-zone structure
  assert.ok(doc.querySelector("header.topbar"), "must have topbar header zone");
  assert.ok(doc.querySelector("main.studio-grid"), "must have 3-column studio-grid main zone");
  assert.ok(doc.getElementById("nb-list"), "left zone must have #nb-list");
  assert.ok(doc.getElementById("dynamic-inputs"), "center zone must have #dynamic-inputs");
  assert.ok(doc.getElementById("hud-grid"), "center zone must have #hud-grid");
  assert.ok(doc.getElementById("chat-thread"), "right zone must have #chat-thread");

  // Collapsed drawers by default
  const scriptDrawer = doc.getElementById("script-drawer");
  const apiDrawer = doc.getElementById("api-drawer");
  assert.ok(scriptDrawer && scriptDrawer.tagName === "DETAILS", "must have #script-drawer <details>");
  assert.equal(scriptDrawer.open, false, "#script-drawer must be collapsed by default");
  assert.ok(apiDrawer && apiDrawer.tagName === "DETAILS", "must have #api-drawer <details>");
  assert.equal(apiDrawer.open, false, "#api-drawer must be collapsed by default");

  // No consent checkboxes anywhere
  const htmlIds = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  for (const forbidden of [
    "confirm",
    "confirm-cu",
    "confirm_cu",
    "share-ok",
    "balance",
    "allow-hf-runtime",
    "allow_hf_runtime",
    "load-parameters",
    "parameters",
    "custom-load-code",
    "custom-infer-code",
  ]) {
    assert.equal(htmlIds.has(forbidden), false, `forbidden legacy ID #${forbidden} must not exist`);
  }

  // Every static DOM ID referenced by $("...") in web/panel.js must exist in web/index.html
  const referencedIds = new Set([...panelJs.matchAll(/\$\(\s*["']([^"']+)["']\s*\)/g)].map((m) => m[1]));
  const missing = [...referencedIds].filter((id) => !htmlIds.has(id));
  assert.deepEqual(missing, [], `DOM IDs referenced by web/panel.js missing in web/index.html: ${missing.join(", ")}`);
});

// --- Slice 2a & 2b: Quick Input Classification & URL Safety Validation ---

test("Slice 2a: classifyQuickInput distinguishes HF URLs, repo IDs, direct weight files, and natural-language prompts", () => {
  const mod = loadPanelModule();

  assert.deepEqual(mod.classifyQuickInput("https://huggingface.co/Qwen/Qwen3-8B"), {
    type: "model",
    model: "Qwen/Qwen3-8B",
    payload: { model: "Qwen/Qwen3-8B", auto_adapt: true },
  });

  assert.deepEqual(mod.classifyQuickInput("https://hf.co/black-forest-labs/FLUX.1-schnell/tree/main"), {
    type: "model",
    model: "black-forest-labs/FLUX.1-schnell",
    payload: { model: "black-forest-labs/FLUX.1-schnell", auto_adapt: true },
  });

  assert.deepEqual(mod.classifyQuickInput("meta-llama/Llama-3.1-8B-Instruct"), {
    type: "model",
    model: "meta-llama/Llama-3.1-8B-Instruct",
    payload: { model: "meta-llama/Llama-3.1-8B-Instruct", auto_adapt: true },
  });

  assert.deepEqual(mod.classifyQuickInput("yolo11n.pt"), {
    type: "model",
    model: "yolo11n.pt",
    payload: { model: "yolo11n.pt", auto_adapt: true },
  });

  const nl = mod.classifyQuickInput("用 LoRA 微调 Qwen2.5-3B 并实时输出 loss HUD");
  assert.equal(nl.type, "prompt");
  assert.equal(nl.payload.auto_adapt, true);
  assert.equal(nl.payload.prompt, "用 LoRA 微调 Qwen2.5-3B 并实时输出 loss HUD");
  assert.ok(nl.payload.title.length > 0 && nl.payload.title.length <= 40);

  assert.equal(mod.classifyQuickInput("   "), null);
});

test("Slice 2b: validateGoogleAuthUrl enforces https:// Google origins and isSafeArtifactUrl rejects unsafe schemes", () => {
  const mod = loadPanelModule();

  assert.equal(
    mod.validateGoogleAuthUrl("https://accounts.google.com/o/oauth2/auth?client_id=abc"),
    "https://accounts.google.com/o/oauth2/auth?client_id=abc"
  );
  assert.equal(
    mod.validateGoogleAuthUrl("https://colab.research.google.com/drive/auth"),
    "https://colab.research.google.com/drive/auth"
  );

  for (const bad of [
    "",
    "javascript:alert(1)",
    "http://accounts.google.com/o/oauth2/auth",
    "https://evil.example/oauth",
    "https://accounts.google.com.evil.com/oauth",
    "https://user:pass@accounts.google.com/auth",
    "data:text/html,<script>alert(1)</script>",
  ]) {
    assert.equal(mod.validateGoogleAuthUrl(bad), null, `must reject: ${bad}`);
  }

  assert.equal(mod.isSafeArtifactUrl("/api/jobs/0123456789abcdef0123456789abcdef/artifacts/out.png"), true);
  assert.equal(mod.isSafeArtifactUrl("blob:http://127.0.0.1:8870/abc"), true);
  assert.equal(mod.isSafeArtifactUrl("data:image/png;base64,AAAA"), true);
  assert.equal(mod.isSafeArtifactUrl("javascript:alert(1)"), false);
  assert.equal(mod.isSafeArtifactUrl("//evil.example/a.png"), false);
  assert.equal(mod.isSafeArtifactUrl("https://evil.example/a.png"), false);
});

// --- Slice 2c & 2d: Live HUD Merging & Warm Runtime Formatting ---

test("Slice 2c: mergeHudMetrics merges ui_schema.hud with live job.hud, ignores _updated_at, and preserves dynamic keys", () => {
  const mod = loadPanelModule();

  const schemaHud = [
    { key: "step", label: "步数", unit: "" },
    { key: "loss", label: "Loss", unit: "" },
    { key: "vram_gb", label: "显存", unit: "GB" },
  ];
  const jobHud = {
    step: 42,
    loss: 0.31415926,
    tokens_per_sec: 128.5,
    _updated_at: "2026-12-09T05:00:00Z",
    _internal_seq: 9,
  };

  const merged = mod.mergeHudMetrics(schemaHud, jobHud);
  assert.equal(merged.updatedAt, "2026-12-09T05:00:00Z");
  assert.deepEqual(
    merged.metrics.map((m) => ({ key: m.key, label: m.label, formattedValue: m.formattedValue, unit: m.unit, hasValue: m.hasValue })),
    [
      { key: "step", label: "步数", formattedValue: "42", unit: "", hasValue: true },
      { key: "loss", label: "Loss", formattedValue: "0.3142", unit: "", hasValue: true },
      { key: "vram_gb", label: "显存", formattedValue: "—", unit: "GB", hasValue: false },
      { key: "tokens_per_sec", label: "tokens_per_sec", formattedValue: "128.5", unit: "", hasValue: true },
    ]
  );

  // Empty schema & empty job HUD -> empty metrics
  assert.deepEqual(mod.mergeHudMetrics([], null), { metrics: [], updatedAt: null });
});

test("Slice 2d: formatWarmRuntimeSummary handles always_on, countdown, busy/idle, live_assignments count, and idle state", () => {
  const mod = loadPanelModule();

  // Idle without assignments
  const idle = mod.formatWarmRuntimeSummary({ warm: null });
  assert.equal(idle.active, false);
  assert.equal(idle.text, "Idle");

  // Idle with live_assignments
  const withAssignments = mod.formatWarmRuntimeSummary({
    warm: null,
    live_assignments: [{ endpoint: "m-s-1" }, { endpoint: "m-s-2" }],
  });
  assert.equal(withAssignments.active, false);
  assert.equal(withAssignments.activeAssignmentsCount, 2);
  assert.match(withAssignments.text, /2/);

  // Always-on warm runtime
  const alwaysOn = mod.formatWarmRuntimeSummary({
    warm: {
      endpoint: "m-s-warm-1",
      gpu: "NVIDIA L4",
      model: "Qwen/Qwen3-8B",
      keep_alive_seconds: -1,
      always_on: true,
      state: "idle",
    },
  });
  assert.equal(alwaysOn.active, true);
  assert.equal(alwaysOn.alwaysOn, true);
  assert.equal(alwaysOn.remainingSeconds, null);
  assert.match(alwaysOn.text, /L4/);
  assert.match(alwaysOn.text, /Qwen3-8B/);
  assert.match(alwaysOn.text, /Always On/);

  // Countdown warm runtime
  const countdown = mod.formatWarmRuntimeSummary({
    warm: {
      endpoint: "m-s-warm-2",
      spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
      idle_remaining_seconds: 412,
      keep_alive_seconds: 1800,
      state: "busy",
      busy: true,
    },
  });
  assert.equal(countdown.active, true);
  assert.equal(countdown.busy, true);
  assert.equal(countdown.alwaysOn, false);
  assert.equal(countdown.remainingSeconds, 412);
  assert.match(countdown.text, /Running/);
  assert.match(countdown.text, /A100/);
  assert.match(countdown.text, /412|7 分钟|6m 52s/);
});

// --- Slice 2e & 2f: Notebook Run Payload Builder & Local API Snippets ---

test("Slice 2e: buildNotebookRunPayload converts all ui_schema input types, files, and runtime controls, and enforces 20 MiB single / 25 MiB total file bounds", () => {
  const mod = loadPanelModule();

  const notebook = {
    id: "nb_demo_1",
    title: "Image Edit",
    kind: "inference",
    runner: "custom",
    ui_schema: {
      inputs: [
        { key: "prompt", label: "提示词", type: "textarea", required: true },
        { key: "seed", label: "Seed", type: "number", default: 42 },
        { key: "guidance", label: "引导强度", type: "slider", min: 1, max: 15, step: 0.5, default: 7.5 },
        { key: "sampler", label: "采样器", type: "select", options: ["euler", "dpm"], default: "euler" },
        { key: "enhance", label: "高清修复", type: "checkbox", default: false },
        { key: "ref_image", label: "参考图", type: "image", required: true },
      ],
    },
  };

  const payload = mod.buildNotebookRunPayload(notebook, {
    rawValues: {
      prompt: "cyberpunk skyline",
      seed: "123",
      guidance: "8.5",
      sampler: "dpm",
      enhance: true,
    },
    filesByField: {
      ref_image: [
        { name: "ref.png", mime: "image/png", size: 1024, base64: "AAAA" },
      ],
    },
    spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
    keepAliveSeconds: -1,
    useDriveCache: true,
    driveCacheDir: "/content/drive/MyDrive/colab-inference-cache",
  });

  assert.deepEqual(payload, {
    values: {
      prompt: "cyberpunk skyline",
      seed: 123,
      guidance: 8.5,
      sampler: "dpm",
      enhance: true,
    },
    files: [{ name: "ref.png", mime: "image/png", base64: "AAAA" }],
    spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
    keep_alive_seconds: -1,
    use_drive_cache: true,
    drive_cache_dir: "/content/drive/MyDrive/colab-inference-cache",
    async: true,
  });

  // Missing required field fails explicitly
  assert.throws(
    () =>
      mod.buildNotebookRunPayload(notebook, {
        rawValues: { prompt: "   " },
        filesByField: { ref_image: [{ name: "a.png", mime: "image/png", size: 10, base64: "AA==" }] },
        spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      }),
    /提示词/
  );

  // Missing required file field fails explicitly
  assert.throws(
    () =>
      mod.buildNotebookRunPayload(notebook, {
        rawValues: { prompt: "ok" },
        filesByField: {},
        spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      }),
    /参考图/
  );

  // Attachment bounds: >20 MiB single file rejected
  assert.throws(
    () => mod.validateAttachmentBounds([], [{ name: "huge.mp4", size: 21 * 1024 * 1024 }]),
    /20 MiB/
  );
  // Attachment bounds: >25 MiB total rejected
  assert.throws(
    () =>
      mod.validateAttachmentBounds(
        [{ name: "part1.bin", size: 15 * 1024 * 1024 }],
        [{ name: "part2.bin", size: 11 * 1024 * 1024 }]
      ),
    /25 MiB/
  );
});

test("Slice 2f: generateNotebookApiSnippets builds curl and Python snippets for /api/notebooks/{id}/run with compacted base64", () => {
  const mod = loadPanelModule();

  const notebook = {
    id: "nb_qwen_1",
    title: "Qwen Chat",
    kind: "inference",
    runner: "sglang",
    model: "Qwen/Qwen3-8B",
  };
  const longBase64 = "A".repeat(300);
  const snippets = mod.generateNotebookApiSnippets(
    notebook,
    {
      values: { prompt: "你好" },
      files: [{ name: "img.png", mime: "image/png", base64: longBase64 }],
      spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      keep_alive_seconds: 1800,
      use_drive_cache: true,
      drive_cache_dir: "/content/drive/MyDrive/colab-inference-cache",
      async: true,
    },
    "http://127.0.0.1:8870",
    "/tmp/.local-inference-key"
  );

  assert.match(snippets.curl, /http:\/\/127\.0\.0\.1:8870\/api\/notebooks\/nb_qwen_1\/run/);
  assert.match(snippets.curl, /Authorization: Bearer/);
  assert.match(snippets.curl, /\.\.\.<base64>/);
  assert.doesNotMatch(snippets.curl, new RegExp(longBase64));
  // External business API snippets must NOT expose GPU spec, keep-alive, or Drive settings
  assert.doesNotMatch(snippets.curl, /"spec"|keep_alive_seconds|use_drive_cache|drive_cache_dir/);
  assert.doesNotMatch(snippets.python, /"spec"|keep_alive_seconds|use_drive_cache|drive_cache_dir/);

  assert.match(snippets.python, /http:\/\/127\.0\.0\.1:8870\/api\/notebooks\/nb_qwen_1\/run/);
  assert.match(snippets.python, /\/tmp\/\.local-inference-key/);
  assert.match(snippets.python, /\/v1\/chat\/completions|base_url=/);
});

// --- Boundary Test Fixture for createPanelApp ---

function createMemoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    },
    removeItem(k) {
      map.delete(k);
    },
  };
}

function createFileFixture(name, content, type = "application/octet-stream") {
  const bytes = Buffer.isBuffer(content) ? content : Buffer.from(String(content), "utf8");
  return {
    name,
    type,
    size: bytes.length,
    async text() {
      return bytes.toString("utf8");
    },
    async arrayBuffer() {
      return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    },
  };
}

function jsonResponse(status, data) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return structuredClone(data);
    },
    async text() {
      return JSON.stringify(data);
    },
  };
}

function createStudioHarness({
  routes = {},
  hash = "",
  storage = {},
  local = {},
  origin = "http://127.0.0.1:8870",
  confirmAnswer = true,
  now = () => Date.now(),
} = {}) {
  const html = fs.readFileSync(INDEX_PATH, "utf8");
  const document = parseHtmlDocument(html);
  const sessionStorage = createMemoryStorage(storage);
  const localStorage = createMemoryStorage(local);
  const requests = [];
  const openedTabs = [];
  const copied = [];
  let nextTimerId = 1;
  const timers = new Map();

  const fetch = async (url, options = {}) => {
    const method = (options.method || "GET").toUpperCase();
    const headers = options.headers || {};
    const parsedBody =
      typeof options.body === "string"
        ? JSON.parse(options.body)
        : options.body !== undefined
          ? options.body
          : undefined;
    requests.push({ url, method, headers, body: parsedBody, rawBody: options.body });

    const exactKey = `${method} ${url}`;
    const handler = routes[exactKey] ?? routes[url];
    if (!handler) {
      throw new Error(`Unexpected fetch in test: ${exactKey}`);
    }
    const result =
      typeof handler === "function"
        ? await handler({ url, method, headers, body: parsedBody, rawBody: options.body, signal: options.signal })
        : handler;
    if (result instanceof Error) throw result;
    if (result && result.rawResponse) return result.rawResponse;
    return jsonResponse(result.status ?? 200, result.data ?? result);
  };

  const docListeners = new Map();
  document.hidden = false;
  document.addEventListener = (type, fn) => {
    if (!docListeners.has(type)) docListeners.set(type, new Set());
    docListeners.get(type).add(fn);
  };
  document.removeEventListener = (type, fn) => {
    docListeners.get(type)?.delete(fn);
  };
  document.dispatchEvent = async (evt) => {
    const type = typeof evt === "string" ? evt : evt.type;
    const handlers = [...(docListeners.get(type) || [])];
    for (const fn of handlers) {
      await fn(typeof evt === "string" ? { type } : evt);
    }
  };
  const winListeners = new Map();

  const window = {
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, new Set());
      winListeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      winListeners.get(type)?.delete(fn);
    },
    async dispatchEvent(evt) {
      const type = typeof evt === "string" ? evt : evt.type;
      const handlers = [...(winListeners.get(type) || [])];
      for (const fn of handlers) {
        await fn(typeof evt === "string" ? { type } : evt);
      }
    },
    open(url, target) {
      const tabDoc = parseHtmlDocument("<html><head><title></title></head><body></body></html>");
      const tab = {
        url,
        target,
        opener: window,
        closed: false,
        navigatedTo: null,
        document: tabDoc,
        location: {
          replace(nextUrl) {
            tab.navigatedTo = nextUrl;
          },
        },
      };
      openedTabs.push(tab);
      return tab;
    },
    confirm(msg) {
      return typeof confirmAnswer === "function" ? confirmAnswer(msg) : confirmAnswer;
    },
  };

  const location = {
    origin,
    pathname: "/",
    hash,
  };
  const history = {
    replaceState(_state, _title, nextPath) {
      location.pathname = nextPath;
      location.hash = "";
    },
  };
  const navigator = {
    clipboard: {
      async writeText(val) {
        copied.push(val);
      },
    },
  };

  const env = {
    document,
    window,
    fetch,
    sessionStorage,
    localStorage,
    location,
    history,
    crypto: { randomUUID: () => crypto.randomUUID() },
    navigator,
    setTimeout(fn, ms) {
      const id = nextTimerId++;
      timers.set(id, { id, fn, ms });
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    Option: FakeOption,
    now,
  };

  const panelMod = loadPanelModule();
  const app = panelMod.createPanelApp(env);
  const $ = (id) => document.getElementById(id);
  return { app, env, document, $, sessionStorage, localStorage, requests, openedTabs, copied, timers, panelMod };
}

function baseStudioRoutes(overrides = {}) {
  return {
    "GET /health": { status: 200, data: { build: "studio-v12-abc", key_file: "/tmp/.local-inference-key" } },
    "POST /api/ui-session": { status: 200, data: { session: "ui-sess-studio" } },
    "GET /api/settings": {
      status: 200,
      data: {
        default_gpu: "L4",
        default_shape: "SHAPE_STANDARD",
        keep_alive_seconds: 1800,
        use_drive_cache: true,
        drive_cache_dir: "/content/drive/MyDrive/colab-inference-cache",
        has_hf_token: false,
        drive_sync: { ok: false, synced_at: null, error: null, code: null },
      },
    },
    "GET /api/pi/status": { status: 200, data: { available: true, path: "/usr/local/bin/pi", version: "0.40.0", error: null } },
    "GET /api/pi/activity": { status: 200, data: { running: false, can_steer: false, notebook_id: null, events: [], partial_text: "", error: null } },
    "GET /api/notebooks": { status: 200, data: { notebooks: [] } },
    "GET /api/jobs": { status: 200, data: { active_id: null, waiting_ids: [], active_resources: 0, jobs: [] } },
    "GET /api/runtime": { status: 200, data: { warm: null, recovery_error: null } },
    "GET /api/network": {
      status: 200,
      data: {
        ok: true,
        checked_at: "2026-12-17T12:00:00+00:00",
        google: { ok: true, status: 200, latency_ms: 120 },
        huggingface: { ok: true, status: 200, latency_ms: 180 },
        egress: {
          google_region: { ok: true, ip: "45.8.204.131", country_code: "US", country_name: "United States", colab_restricted: false },
          ipv4: { ip: "45.8.204.131", country_code: "US", location: "Los Angeles", colo: "LAX" },
          ipv6: null,
        },
      },
    },
    "GET /api/account/status": { status: 200, data: { previous: null, attempt: null } },
    ...overrides,
  };
}

// --- Slice 3: Boot, Auto-Unlock, Fallback Unlock, Stale-Session Recovery, Account/OAuth/Settings ---

test("Slice 3a: Boot auto-unlocks via POST /api/ui-session, loads initial state, and surfaces unlock errors visibly", async () => {
  const h = createStudioHarness({ routes: baseStudioRoutes() });
  await h.app.boot();

  assert.equal(h.$("build").textContent, "studio-v12-abc");
  assert.equal(h.$("key-path").textContent, "/tmp/.local-inference-key");
  assert.equal(h.sessionStorage.getItem("panelSession"), "ui-sess-studio");
  assert.equal(h.$("unlock").hidden, true);
  assert.equal(h.$("controls").hidden, false);
  assert.equal(h.$("runtime-group").hidden, false);
  assert.match(h.$("pi-status").textContent, /Pi 0\.40\.0/);
  assert.ok(h.requests.some((r) => r.method === "GET" && r.url === "/api/notebooks"));
  h.app.destroy();

  // Auto-unlock failure surfaces real error visibly
  const hFail = createStudioHarness({
    routes: {
      "GET /health": { status: 200, data: { build: "studio-v12", key_file: "/k" } },
      "POST /api/ui-session": { status: 403, data: { error: "仅允许同源解锁" } },
    },
  });
  await hFail.app.boot();
  assert.equal(hFail.$("unlock").hidden, false);
  assert.equal(hFail.$("controls").hidden, true);
  assert.match(hFail.$("notice").textContent, /仅允许同源解锁/);
  hFail.app.destroy();
});

test("Slice 3b: #ticket claim, keyfile fallback, and bounded 1-shot 401 recovery work properly", async () => {
  // 1) #ticket
  const h1 = createStudioHarness({
    hash: "#ticket-123",
    routes: baseStudioRoutes({
      "POST /api/browser-claim": ({ headers }) => {
        assert.equal(headers.Authorization, "Bearer ticket-123");
        return { status: 200, data: { session: "sess-ticket" } };
      },
    }),
  });
  await h1.app.boot();
  assert.equal(h1.sessionStorage.getItem("panelSession"), "sess-ticket");
  assert.equal(h1.env.location.hash, "");
  assert.equal(h1.requests.some((r) => r.url === "/api/ui-session"), false);
  h1.app.destroy();

  // 2) Stale cached session -> 401 -> recovers once via /api/ui-session
  let firstAttempt = true;
  const h2 = createStudioHarness({
    storage: { panelSession: "stale-sess" },
    routes: baseStudioRoutes({
      "GET /api/notebooks": ({ headers }) => {
        if (firstAttempt && headers.Authorization === "Bearer stale-sess") {
          firstAttempt = false;
          return { status: 401, data: { error: "会话过期" } };
        }
        assert.equal(headers.Authorization, "Bearer ui-sess-studio");
        return { status: 200, data: { notebooks: [] } };
      },
    }),
  });
  await h2.app.boot();
  assert.equal(h2.sessionStorage.getItem("panelSession"), "ui-sess-studio");
  assert.equal(h2.$("unlock").hidden, true);
  assert.equal(h2.requests.filter((r) => r.url === "/api/ui-session").length, 1);
  h2.app.destroy();

  // 3) Keyfile fallback after failed auto-unlock
  const h3 = createStudioHarness({
    routes: baseStudioRoutes({
      "POST /api/ui-session": { status: 403, data: { error: "blocked" } },
      "POST /api/browser-ticket": ({ headers }) => {
        assert.equal(headers.Authorization, "Bearer secret-key-12345678901234567890123456");
        return { status: 200, data: { ticket: "t-from-file" } };
      },
      "POST /api/browser-claim": ({ headers }) => {
        assert.equal(headers.Authorization, "Bearer t-from-file");
        return { status: 200, data: { session: "sess-from-file" } };
      },
    }),
  });
  await h3.app.boot();
  assert.equal(h3.$("unlock").hidden, false);
  h3.$("keyfile").files = [createFileFixture(".local-inference-key", "secret-key-12345678901234567890123456\n")];
  await h3.$("keyfile").dispatchEvent({ type: "change" });
  assert.equal(h3.sessionStorage.getItem("panelSession"), "sess-from-file");
  assert.equal(h3.$("unlock").hidden, true);
  h3.app.destroy();
});

test("Slice 3c: Top bar OAuth flow, CU account refresh, connectivity check, HF token, and localStorage Drive root path", async () => {
  let savedHf = null;
  const h = createStudioHarness({
    local: { panelDriveCacheDir: "/content/drive/MyDrive/custom-cache" },
    routes: baseStudioRoutes({
      "POST /api/login/start": {
        status: 200,
        data: { url: "https://accounts.google.com/o/oauth2/auth?state=ok", attempt: "att-1" },
      },
      "POST /api/login/finish": ({ body }) => {
        assert.deepEqual(body, { code: "4/0A_code", attempt: "att-1" });
        return { status: 200, data: { saved: true } };
      },
      "POST /api/login/cancel": { status: 200, data: { cancelled: true } },
      "GET /api/account": {
        status: 200,
        data: {
          connected: true,
          identity_verified: true,
          email: "alice@gmail.com",
          tier: "SUBSCRIPTION_TIER_PRO",
          usage: { paid_compute_units_balance: 88.5, consumption_rate_hourly: 2.1, assignments_count: 0 },
          specs: [
            { key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" }, eligible: true },
            { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" }, eligible: true },
          ],
          warnings: { usage: "示例非阻塞告警" },
        },
      },
      "GET /api/network": {
        status: 200,
        data: {
          ok: false,
          google: { ok: true, status: 200 },
          huggingface: { ok: false, error: "timeout" },
        },
      },
      "POST /api/models/token": ({ body }) => {
        savedHf = body.token;
        return { status: 200, data: { saved: true } };
      },
    }),
  });

  await h.app.boot();
  // Restored Drive root dir from localStorage
  assert.equal(h.$("drive-cache-dir").value, "/content/drive/MyDrive/custom-cache");

  // Settings drawer toggles
  assert.equal(h.$("settings-panel").hidden, true);
  await h.$("btn-settings").click();
  assert.equal(h.$("settings-panel").hidden, false);

  // Update Drive root dir -> persisted to localStorage
  h.$("drive-cache-dir").value = "/content/drive/MyDrive/new-root";
  await h.$("drive-cache-dir").dispatchEvent({ type: "change" });
  assert.equal(h.localStorage.getItem("panelDriveCacheDir"), "/content/drive/MyDrive/new-root");

  // Save HF token clears input
  h.$("hf-key").value = "hf_test_token_12345";
  await h.$("save-hf").click();
  assert.equal(savedHf, "hf_test_token_12345");
  assert.equal(h.$("hf-key").value, "");

  // Live top-bar network status automatically loads on unlock without needing Settings open
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(h.$("net-live-bar").hidden, false);
  assert.match(h.$("net-live-bar").textContent, /Colab ✓/);
  assert.match(h.$("net-live-bar").textContent, /HF ✕/);
  assert.match(h.$("net-live-bar").title, /timeout/);

  // OAuth start -> finish -> account pill updated
  await h.$("login").click();
  assert.equal(h.openedTabs.length, 1);
  assert.equal(h.openedTabs[0].navigatedTo, "https://accounts.google.com/o/oauth2/auth?state=ok");
  assert.equal(h.$("consent").hidden, false);
  h.$("code").value = "4/0A_code";
  await h.$("code-form").dispatchEvent({ type: "submit" });
  assert.equal(h.$("consent").hidden, true);
  assert.match(h.$("account-pill").textContent, /alice@gmail\.com/);
  assert.match(h.$("account-pill").textContent, /88\.5 CU/);
  assert.equal(h.$("account-warnings").hidden, false);
  assert.equal(h.$("spec").options.length, 4);
  h.app.destroy();
});

// --- Slice 4: Warm Runtime Direct Controls ---

test("Slice 4: Top bar warm runtime supports live keep-alive update, live check (?live=1), release, and cleanup with partial failure visibility", async () => {
  let appliedKa = null;
  let releasedCalled = false;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/runtime": {
        status: 200,
        data: {
          warm: {
            endpoint: "m-s-warm-7",
            gpu: "NVIDIA L4",
            model: "Qwen/Qwen3-8B",
            keep_alive_seconds: 1800,
            always_on: false,
            idle_remaining_seconds: 320,
            state: "idle",
          },
          recovery_error: "旧实例 m-s-old 释放超时",
        },
      },
      "POST /api/runtime/keep-alive": ({ body }) => {
        appliedKa = body.keep_alive_seconds;
        return {
          status: 200,
          data: {
            warm: {
              endpoint: "m-s-warm-7",
              gpu: "NVIDIA L4",
              model: "Qwen/Qwen3-8B",
              keep_alive_seconds: -1,
              always_on: true,
              state: "idle",
            },
            recovery_error: null,
          },
        };
      },
      "GET /api/runtime?live=1": {
        status: 200,
        data: {
          warm: null,
          live_assignments: [{ endpoint: "m-s-orphan-1", accelerator: "T4", variant: "VARIANT_GPU" }],
        },
      },
      "POST /api/runtime/release": () => {
        releasedCalled = true;
        return { status: 200, data: { released: true } };
      },
      "POST /api/runtime/cleanup": {
        status: 200,
        data: {
          released: ["m-s-orphan-1"],
          failed: [{ endpoint: "m-s-orphan-2", error: "HTTP 503 timeout" }],
        },
      },
    }),
  });

  await h.app.boot();
  assert.match(h.$("runtime-status").textContent, /L4/);
  assert.match(h.$("runtime-status").textContent, /Qwen3-8B/);
  assert.equal(h.$("runtime-recovery-error").hidden, false);

  h.$("warm-keep-alive").value = "-1";
  await h.$("runtime-save-keep-alive").click();
  assert.equal(appliedKa, -1);
  assert.match(h.$("runtime-status").textContent, /Always On/);

  await h.$("runtime-live").click();
  assert.equal(h.$("runtime-live-list").hidden, false);
  assert.match(h.$("runtime-live-list").textContent, /m-s-orphan-1/);

  await h.$("runtime-release").click();
  assert.equal(releasedCalled, true);

  await h.$("runtime-cleanup").click();
  assert.equal(h.$("runtime-cleanup-result").hidden, false);
  assert.match(h.$("runtime-cleanup-result").textContent, /m-s-orphan-1/);
  assert.match(h.$("runtime-cleanup-result").textContent, /m-s-orphan-2/);
  assert.match(h.$("runtime-cleanup-result").textContent, /HTTP 503 timeout/);
  assert.match(h.$("notice").textContent, /failure|failed/i);
  h.app.destroy();
});

// --- Slice 5: Left Column Notebook Library CRUD, Search, Cache Reuse, Export & Drive Sync ---

test("Slice 5: Notebook library lists, filters, auto-adapts with cache hit notice, creates blank, exports .ipynb, syncs to Drive, and deletes", async () => {
  const nb1 = {
    id: "nb_qwen3",
    title: "Qwen3 8B 推理",
    description: "对话推理",
    kind: "inference",
    model: "Qwen/Qwen3-8B",
    runner: "sglang",
    recommended_gpu: "L4",
    synced_to_drive_at: "2026-12-09T01:00:00Z",
    ui_schema: { inputs: [{ key: "prompt", label: "提示词", type: "textarea" }], hud: [] },
    chat_history: [],
  };
  const nb2 = {
    id: "nb_lora",
    title: "LoRA 微调",
    description: "监督微调",
    kind: "finetune",
    model: "Qwen/Qwen2.5-3B",
    runner: "custom",
    recommended_gpu: "A100",
    synced_to_drive_at: null,
    ui_schema: { inputs: [{ key: "epochs", label: "轮数", type: "number", default: 3 }], hud: [] },
    chat_history: [],
  };

  let createdPayloads = [];
  let deletedIds = [];

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb1, nb2] } },
      "GET /api/notebooks/nb_qwen3": { status: 200, data: { notebook: nb1 } },
      "GET /api/notebooks/nb_lora": { status: 200, data: { notebook: nb2 } },
      "POST /api/notebooks": ({ body }) => {
        createdPayloads.push(body);
        if (body.model === "Qwen/Qwen3-8B") {
          return { status: 200, data: { notebook: nb1, cached: true } };
        }
        const created = {
          id: "nb_blank_new",
          title: body.title || "未命名 Notebook",
          kind: "custom",
          model: "",
          runner: "custom",
          recommended_gpu: "L4",
          synced_to_drive_at: null,
          ui_schema: { inputs: [], hud: [] },
          chat_history: [],
        };
        return { status: 201, data: { notebook: created, cached: false } };
      },
      "POST /api/notebooks/nb_lora/sync-drive": {
        status: 200,
        data: {
          notebook: { ...nb2, synced_to_drive_at: "2026-12-09T06:00:00Z" },
          synced: true,
          drive_file_id: "file-123",
          drive_ipynb_file_id: "ipynb-456",
        },
      },
      "DELETE /api/notebooks/nb_blank_new": () => {
        deletedIds.push("nb_blank_new");
        return { status: 200, data: { deleted: true, id: "nb_blank_new" } };
      },
    }),
  });

  await h.app.boot();

  // Auto-selects first notebook and renders 2 items in list
  assert.equal(h.$("nb-list").children.length, 2);
  assert.equal(h.$("workbench-empty").hidden, true);
  assert.equal(h.$("workbench-active").hidden, false);
  assert.equal(h.$("nb-title").textContent, "Qwen3 8B 推理");
  assert.equal(h.$("btn-export-ipynb").href, "/api/notebooks/nb_qwen3/export.ipynb");
  assert.match(h.$("nb-list").textContent, /Drive/);

  // Search filters list
  h.$("nb-search").value = "LoRA";
  await h.$("nb-search").dispatchEvent({ type: "input" });
  assert.equal(h.$("nb-list").children.length, 1);
  assert.match(h.$("nb-list").textContent, /LoRA 微调/);

  // Click filtered card to select nb2 (Drive sync is automatic — no redundant manual button)
  const filteredBtn = h.$("nb-list").querySelector("button");
  await filteredBtn.click();
  assert.equal(h.$("nb-title").textContent, "LoRA 微调");
  assert.equal(h.$("btn-export-ipynb").href, "/api/notebooks/nb_lora/export.ipynb");
  assert.equal(h.$("btn-sync-drive"), null, "redundant manual per-notebook sync button should be removed");

  // Clear search
  h.$("nb-search").value = "";
  await h.$("nb-search").dispatchEvent({ type: "input" });
  assert.equal(h.$("nb-list").children.length, 2);

  // Quick Auto-Adapt hits cache -> shows reuse message
  h.$("quick-input").value = "https://huggingface.co/Qwen/Qwen3-8B";
  await h.$("btn-auto-adapt").click();
  assert.deepEqual(createdPayloads[0], { model: "Qwen/Qwen3-8B", auto_adapt: true, locale: "en", auto_gpu_test: true });
  assert.equal(h.$("nb-title").textContent, "Qwen3 8B 推理");
  assert.equal(h.$("quick-status").hidden, false);
  assert.match(h.$("quick-status").textContent, /cache|reused/i);

  // Create Blank -> sends auto_adapt: false
  h.$("quick-input").value = "自定义实验";
  await h.$("btn-new-blank").click();
  assert.deepEqual(createdPayloads[1], { title: "自定义实验", auto_adapt: false });
  assert.equal(h.$("nb-title").textContent, "自定义实验");
  assert.equal(h.$("nb-list").children.length, 3);

  // Delete blank notebook -> removed from list
  await h.$("btn-delete-nb").click();
  assert.deepEqual(deletedIds, ["nb_blank_new"]);
  assert.equal(h.$("nb-list").children.length, 2);
  h.app.destroy();
});

// --- Slice 6: Center Dynamic Visual Workbench, Run + 1.2s Poll + HUD + Artifacts + Script Drawer + API Drawer ---

test("Slice 6a: Dynamic visual inputs, GPU auto-select, POST /api/notebooks/{id}/run, 1.2s job polling, Live HUD, artifacts, Drive output dir, and cancel", async () => {
  const nb = {
    id: "nb_train_vis",
    title: "视觉微调与推理",
    kind: "training",
    model: "Qwen/Qwen2.5-VL-3B",
    runner: "custom",
    recommended_gpu: "A100",
    recommended_shape: "SHAPE_HIGHMEM",
    ui_schema: {
      notes: "支持图片输入与实时指标",
      inputs: [
        { key: "prompt", label: "提示词", type: "textarea", default: "默认描述", required: true },
        { key: "lr", label: "学习率", type: "number", default: 0.0002 },
        { key: "steps", label: "步数", type: "slider", min: 10, max: 200, step: 10, default: 50 },
        { key: "precision", label: "精度", type: "select", options: ["bf16", "fp16"], default: "bf16" },
        { key: "lora", label: "启用 LoRA", type: "checkbox", default: true },
        { key: "sample_img", label: "样例图", type: "image" },
      ],
      hud: [
        { key: "step", label: "步数", unit: "" },
        { key: "loss", label: "Loss", unit: "" },
      ],
      output_type: "image",
    },
    chat_history: [],
  };

  let runPayload = null;
  let pollCount = 0;
  let cancelled = false;
  const jobId = "11112222333344445555666677778888";

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "POST /api/notebooks/nb_train_vis/run": ({ body }) => {
        runPayload = body;
        return {
          status: 202,
          data: {
            id: jobId,
            notebook_id: "nb_train_vis",
            status: "running",
            stages: { allocate: { outcome: "completed", duration_ms: 1200 }, infer: { outcome: "running", duration_ms: null } },
            hud: { step: 10, loss: 0.8421, vram_gb: 18.5, _updated_at: "2026-12-09T06:00:00Z" },
            logs: ["step 10 loss=0.8421"],
          },
        };
      },
      [`GET /api/jobs/${jobId}`]: () => {
        pollCount++;
        return {
          status: 200,
          data: {
            id: jobId,
            notebook_id: "nb_train_vis",
            status: "succeeded",
            total_ms: 8400,
            drive_output_dir: "/content/drive/MyDrive/colab-inference-cache/outputs/job1",
            stages: {
              allocate: { outcome: "completed", duration_ms: 1200 },
              mount_drive: { outcome: "completed", duration_ms: 800 },
              load: { outcome: "completed", duration_ms: 2100 },
              infer: { outcome: "completed", duration_ms: 4100 },
              return: { outcome: "completed", duration_ms: 200 },
            },
            hud: { step: 50, loss: 0.1234, vram_gb: 19.2, _updated_at: "2026-12-09T06:01:00Z" },
            logs: ["step 10 loss=0.8421", "step 50 loss=0.1234", "done"],
            result: {
              text: "训练完成",
              artifacts: [
                { name: "out.png", kind: "image", mime: "image/png", size: 2048, url: `/api/jobs/${jobId}/artifacts/out.png` },
                { name: "demo.mp4", kind: "video", mime: "video/mp4", size: 4096, url: `/api/jobs/${jobId}/artifacts/demo.mp4` },
                { name: "clip.wav", kind: "audio", mime: "audio/wav", size: 1024, url: `/api/jobs/${jobId}/artifacts/clip.wav` },
                { name: "bad.html", kind: "file", mime: "text/html", size: 64, url: "javascript:alert(1)" },
              ],
            },
          },
        };
      },
      [`POST /api/jobs/${jobId}/cancel`]: () => {
        cancelled = true;
        return { status: 202, data: { id: jobId, status: "cancelling" } };
      },
    }),
  });

  await h.app.boot();

  // Auto-selected A100 Highmem from notebook.recommended_gpu
  assert.match(h.$("spec").value, /A100/);
  assert.equal(h.$("schema-notes").hidden, false);
  assert.match(h.$("schema-notes").textContent, /支持图片输入/);

  // HUD placeholder cards rendered from ui_schema.hud before run
  assert.equal(h.$("hud-section").hidden, false);
  assert.equal(h.$("hud-grid").querySelectorAll(".hud-card").length, 2);

  // Slider live readout updates on input
  const slider = h.$("dynamic-inputs").querySelector('input[type="range"]');
  assert.ok(slider, "slider field must exist");
  slider.value = "80";
  await slider.dispatchEvent({ type: "input" });
  assert.match(h.$("dynamic-inputs").querySelector(".slider-val").textContent, /80/);

  // Attach image file
  const fileInput = h.$("dynamic-inputs").querySelector('input[type="file"]');
  fileInput.files = [createFileFixture("cat.png", Buffer.from("png-data"), "image/png")];
  await fileInput.dispatchEvent({ type: "change" });
  assert.equal(h.$("dynamic-inputs").querySelectorAll(".file-thumb").length, 1);

  // Submit run form
  await h.$("run-form").dispatchEvent({ type: "submit" });
  assert.ok(runPayload, "POST /api/notebooks/{id}/run must be called");
  assert.equal(runPayload.async, true);
  assert.equal(runPayload.values.prompt, "默认描述");
  assert.equal(runPayload.values.steps, 80);
  assert.equal(runPayload.values.precision, "bf16");
  assert.equal(runPayload.values.lora, true);
  assert.equal(runPayload.files.length, 1);
  assert.equal(runPayload.files[0].name, "cat.png");

  // While running: cancel button visible, HUD shows step=10 + dynamic vram_gb=18.5
  assert.equal(h.$("btn-cancel").hidden, false);
  assert.equal(h.$("hud-grid").querySelectorAll(".hud-card").length, 3);
  assert.match(h.$("hud-grid").textContent, /0\.8421/);
  assert.match(h.$("hud-grid").textContent, /18\.5/);

  // Cancel works while active
  await h.$("btn-cancel").click();
  assert.equal(cancelled, true);

  // Fast-forward the 1200ms active job poll timer
  const pollEntry = [...h.timers.values()].find((t) => t.ms === 1200);
  assert.ok(pollEntry, "must schedule 1200ms active job poll timer");
  h.timers.delete(pollEntry.id);
  await pollEntry.fn();
  assert.equal(pollCount, 1);

  // After completion: cancel hidden, HUD updated to step=50 / loss=0.1234, rich artifacts & Drive output rendered
  assert.equal(h.$("btn-cancel").hidden, true);
  assert.match(h.$("hud-grid").textContent, /0\.1234/);
  assert.match(h.$("job-output-slot").textContent, /训练完成/);
  assert.match(h.$("job-output-slot").textContent, /\/content\/drive\/MyDrive\/colab-inference-cache\/outputs\/job1/);
  assert.equal(h.$("job-output-slot").querySelectorAll("img").length, 1);
  assert.equal(h.$("job-output-slot").querySelectorAll("video").length, 1);
  assert.equal(h.$("job-output-slot").querySelectorAll("audio").length, 1);
  assert.equal(h.$("job-output-slot").querySelectorAll("a[download]").length, 3, "unsafe javascript: artifact must be blocked");
  h.app.destroy();
});

test("Slice 6b: Safe Drive auth banner, direct script editing via PUT /api/notebooks/{id}, and live API snippets copy", async () => {
  const nb = {
    id: "nb_edit_1",
    title: "原始标题",
    kind: "inference",
    model: "Qwen/Qwen3-8B",
    runner: "custom",
    recommended_gpu: "L4",
    extra_packages: ["einops"],
    trust_remote_code: false,
    load_code: "STATE['m'] = 1",
    run_code: "RESULT = {'text': 'ok'}",
    ui_schema: { inputs: [{ key: "prompt", label: "提示词", type: "textarea", default: "hi" }], hud: [] },
    chat_history: [],
  };

  let putBody = null;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/jobs": {
        status: 200,
        data: {
          jobs: [
            {
              id: "aaaa2222333344445555666677778888",
              notebook_id: "nb_edit_1",
              status: "failed",
              error: "需要 Drive 授权",
              error_code: "drive_auth_required",
              error_detail: { auth_url: "https://accounts.google.com/o/oauth2/auth?client_id=xyz" },
            },
          ],
        },
      },
      "PUT /api/notebooks/nb_edit_1": ({ body }) => {
        putBody = body;
        return { status: 200, data: { notebook: { ...nb, ...body } } };
      },
    }),
  });

  await h.app.boot();

  // Safe Drive auth banner rendered with https://accounts.google.com link
  const authLinks = h.$("drive-auth-slot").querySelectorAll("a");
  assert.equal(authLinks.length, 1);
  assert.equal(authLinks[0].href, "https://accounts.google.com/o/oauth2/auth?client_id=xyz");
  assert.equal(authLinks[0].target, "_blank");
  assert.equal(authLinks[0].rel, "noreferrer");

  // Direct script editing inside #script-drawer
  assert.equal(h.$("edit-title").value, "原始标题");
  assert.equal(h.$("edit-load-code").value, "STATE['m'] = 1");
  h.$("edit-title").value = "新标题";
  h.$("edit-extra-packages").value = "einops, timm";
  h.$("edit-trust-remote-code").checked = true;
  h.$("edit-run-code").value = "RESULT = {'text': 'updated'}";
  await h.$("script-form").dispatchEvent({ type: "submit" });

  assert.ok(putBody, "PUT /api/notebooks/{id} must be called");
  assert.equal(putBody.title, "新标题");
  assert.deepEqual(putBody.extra_packages, ["einops", "timm"]);
  assert.equal(putBody.trust_remote_code, true);
  assert.equal(putBody.run_code, "RESULT = {'text': 'updated'}");
  assert.equal(h.$("nb-title").textContent, "新标题");

  // API snippets rendered and copy buttons work
  assert.match(h.$("snippet-curl").textContent, /\/api\/notebooks\/nb_edit_1\/run/);
  await h.$("copy-curl").click();
  await h.$("copy-python").click();
  assert.equal(h.copied.length, 2);
  h.app.destroy();
});

// --- Slice 7: Pi Agent Multi-Turn Chat, Quick Chips, One-Click Fix, Error Visibility & Reset ---

test("Slice 7: Pi chat updates active Notebook UI & HUD live, handles one-click fix from failed job, surfaces errors + model config shortcut, and resets", async () => {
  const initialNb = {
    id: "nb_chat_1",
    title: "视觉检测",
    kind: "inference",
    model: "yolo11n.pt",
    runner: "ultralytics",
    recommended_gpu: "T4",
    ui_schema: {
      inputs: [{ key: "image", label: "图片", type: "image" }],
      hud: [],
    },
    chat_history: [{ role: "assistant", content: "已就绪" }],
  };

  const updatedNb = {
    ...initialNb,
    ui_schema: {
      inputs: [
        { key: "image", label: "图片", type: "image" },
        { key: "conf", label: "置信度", type: "slider", min: 0.1, max: 0.9, step: 0.05, default: 0.25 },
      ],
      hud: [{ key: "fps", label: "FPS", unit: "" }],
    },
    chat_history: [
      { role: "assistant", content: "已就绪" },
      { role: "user", content: "加一个置信度滑块" },
      { role: "assistant", content: "已添加置信度滑块与 FPS 指标", updated_notebook: true },
    ],
  };

  const chatCalls = [];
  let chatMode = "update";
  let resetCalled = false;

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [initialNb] } },
      "GET /api/jobs": {
        status: 200,
        data: {
          jobs: [
            {
              id: "fail9999000011112222333344445555",
              notebook_id: "nb_chat_1",
              status: "failed",
              error: "ModuleNotFoundError: No module named 'ultralytics'",
            },
          ],
        },
      },
      "POST /api/notebooks/nb_chat_1/chat": ({ body }) => {
        chatCalls.push(body);
        if (chatMode === "model_missing") {
          return {
            status: 428,
            data: { error: "尚未配置 Pi 模型或 API Key", code: "pi_model_not_configured" },
          };
        }
        if (chatMode === "fix") {
          return {
            status: 200,
            data: {
              assistant_message: "已补充 ultralytics 依赖",
              updated: true,
              notebook: {
                ...updatedNb,
                extra_packages: ["ultralytics"],
                chat_history: [
                  ...updatedNb.chat_history,
                  { role: "user", content: body.message },
                  { role: "assistant", content: "已补充 ultralytics 依赖", updated_notebook: true },
                ],
              },
              chat_history: [
                ...updatedNb.chat_history,
                { role: "user", content: body.message },
                { role: "assistant", content: "已补充 ultralytics 依赖", updated_notebook: true },
              ],
            },
          };
        }
        return {
          status: 200,
          data: {
            assistant_message: "已添加置信度滑块与 FPS 指标",
            updated: true,
            notebook: updatedNb,
            chat_history: updatedNb.chat_history,
          },
        };
      },
      "POST /api/notebooks/nb_chat_1/chat/reset": () => {
        resetCalled = true;
        return { status: 200, data: { notebook: { ...updatedNb, chat_history: [] }, reset: true } };
      },
      "GET /api/pi/catalog": {
        status: 200,
        data: {
          sdk_version: "0.65.0",
          settings: { defaultProvider: "", defaultModel: "", defaultThinkingLevel: "medium" },
          thinking_levels: ["off", "low", "medium", "high"],
          apis: ["openai-completions"],
          configured_providers: [],
          providers: [{ id: "openai", name: "OpenAI", configured: false, has_stored_key: false, models: [{ id: "gpt-4o", name: "GPT-4o" }] }],
          custom_providers: {},
        },
      },
    }),
  });

  await h.app.boot();

  // Initial chat history rendered
  assert.match(h.$("chat-thread").textContent, /已就绪/);

  // Send multi-turn chat via Ctrl+Enter -> updates center dynamic inputs & HUD live
  h.$("chat-input").value = "加一个置信度滑块";
  await h.$("chat-input").dispatchEvent({ type: "keydown", key: "Enter", ctrlKey: true });
  assert.equal(chatCalls.length, 1);
  assert.equal(chatCalls[0].message, "加一个置信度滑块");
  assert.match(h.$("chat-thread").textContent, /Updated/);
  assert.ok(h.$("dynamic-inputs").querySelector('input[type="range"]'), "new slider control must render live");
  assert.equal(h.$("hud-section").hidden, false);
  assert.match(h.$("hud-grid").textContent, /FPS/);

  // One-click "交给 Pi 修复" from failed job attaches job_id
  chatMode = "fix";
  const fixBtn = h.$("job-error-slot").querySelector("#btn-fix-with-pi");
  assert.ok(fixBtn, "failed job must show one-click Pi fix button");
  await fixBtn.click();
  assert.equal(chatCalls.length, 2);
  assert.equal(chatCalls[1].job_id, "fail9999000011112222333344445555");
  assert.match(h.$("edit-extra-packages").value, /ultralytics/);

  // Pi model_not_configured error surfaces inline with 1-click config shortcut and preserves existing Notebook
  chatMode = "model_missing";
  h.$("chat-input").value = "继续优化";
  await h.$("chat-form").dispatchEvent({ type: "submit" });
  assert.match(h.$("chat-thread").textContent, /尚未配置 Pi 模型/);
  const shortcutBtn = h.$("chat-thread").querySelector(".btn-open-pi-config-inline");
  assert.ok(shortcutBtn, "pi_model_not_configured error must render inline Model Config button");
  await shortcutBtn.click();
  assert.equal(h.$("pi-config-panel").hidden, false, "inline shortcut must open #pi-config-panel");
  assert.ok(h.$("dynamic-inputs").querySelector('input[type="range"]'), "prior valid Notebook UI must remain intact");

  // Reset chat clears thread
  await h.$("btn-chat-reset").click();
  assert.equal(resetCalled, true);
  assert.match(h.$("chat-thread").textContent, /Describe a change/);
  h.app.destroy();
});

// --- Slice 8: Google Account First + Unified Drive Settings Sync + Native Pi Model Configuration ---

test("Slice 8a: Google-first banner shows when disconnected, hides after OAuth finish, GET/PUT /api/settings syncs to Drive, and POST /api/drive/pull reloads state", async () => {
  let savedSettingsBody = null;
  let pulledCount = 0;
  let remoteNotebooks = [];
  let currentSettings = {
    default_gpu: "A100",
    default_shape: "SHAPE_HIGHMEM",
    keep_alive_seconds: -1,
    use_drive_cache: true,
    drive_cache_dir: "/content/drive/MyDrive/synced-studio",
    has_hf_token: true,
    drive_sync: { ok: true, synced_at: "2026-12-09T06:10:00Z", error: null, code: null },
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/settings": () => ({ status: 200, data: currentSettings }),
      "PUT /api/settings": ({ body }) => {
        savedSettingsBody = body;
        currentSettings = {
          ...currentSettings,
          ...body,
          has_hf_token: body.hf_token ? true : currentSettings.has_hf_token,
          drive_sync: { ok: true, synced_at: "2026-12-09T06:20:00Z", error: null, code: null },
        };
        return { status: 200, data: { settings: currentSettings, drive_sync: currentSettings.drive_sync } };
      },
      "POST /api/drive/pull": () => {
        pulledCount++;
        remoteNotebooks = [
          {
            id: "nb_pulled_1",
            title: "云端同步 Notebook",
            kind: "inference",
            runner: "transformers",
            recommended_gpu: "L4",
            synced_to_drive_at: "2026-12-09T06:15:00Z",
            ui_schema: { inputs: [], hud: [] },
            chat_history: [],
          },
        ];
        return {
          status: 200,
          data: {
            ok: true,
            pulled_settings: true,
            pulled_pi_files: 2,
            pulled_notebooks: 1,
            pulled_sessions: 1,
            synced_at: "2026-12-09T06:25:00Z",
          },
        };
      },
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: remoteNotebooks } }),
      "POST /api/login/start": {
        status: 200,
        data: { url: "https://accounts.google.com/o/oauth2/auth?state=s8", attempt: "att-s8" },
      },
      "POST /api/login/finish": {
        status: 200,
        data: {
          saved: true,
          drive_sync: { ok: true, synced_at: "2026-12-09T06:12:00Z", error: null },
        },
      },
      "GET /api/account": {
        status: 200,
        data: {
          connected: true,
          identity_verified: true,
          email: "sync@gmail.com",
          usage: { paid_compute_units_balance: 50 },
          specs: [
            { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" }, eligible: true },
          ],
          warnings: {},
        },
      },
    }),
  });

  await h.app.boot();

  // Not connected yet -> Google-first banner visible
  assert.equal(h.$("google-first-banner").hidden, false);
  // Settings loaded from GET /api/settings
  assert.equal(h.$("drive-cache-dir").value, "/content/drive/MyDrive/synced-studio");
  assert.equal(h.$("setting-keep-alive").value, "-1");
  assert.equal(h.$("keep-alive").value, "-1");
  assert.match(h.$("hf-key").placeholder, /Saved/i);
  assert.match(h.$("drive-sync-pill").textContent, /Drive Synced/);
  assert.equal(h.$("btn-drive-pull").hidden, true, "retry button stays hidden while automatic Drive sync is healthy");

  // Click banner button to connect Google -> finish hides banner
  await h.$("btn-connect-google-banner").click();
  assert.equal(h.openedTabs.length, 1);
  h.$("code").value = "4/0A_sync";
  await h.$("code-form").dispatchEvent({ type: "submit" });
  assert.equal(h.$("google-first-banner").hidden, true);

  // Save settings via PUT /api/settings
  h.$("setting-keep-alive").value = "600";
  h.$("drive-cache-dir").value = "/content/drive/MyDrive/updated-root";
  await h.$("settings-form").dispatchEvent({ type: "submit" });
  assert.ok(savedSettingsBody, "PUT /api/settings must be called");
  assert.equal(savedSettingsBody.keep_alive_seconds, 600);
  assert.equal(savedSettingsBody.drive_cache_dir, "/content/drive/MyDrive/updated-root");
  assert.equal(h.$("keep-alive").value, "600");

  // Pull from Drive refreshes notebooks & settings
  await h.$("btn-drive-pull").click();
  assert.equal(pulledCount, 1);
  assert.equal(h.$("nb-list").children.length, 1);
  assert.equal(h.$("nb-title").textContent, "云端同步 Notebook");
  h.app.destroy();
});

test("Slice 8b: Native Pi Model Config UI loads /api/pi/catalog, cascades provider/models, saves/clears API key, and manages custom providers via PUT /api/pi/config", async () => {
  const configCalls = [];
  let catalogState = {
    sdk_version: "0.65.0",
    settings: { defaultProvider: "openai", defaultModel: "gpt-4o", defaultThinkingLevel: "medium" },
    thinking_levels: ["off", "minimal", "low", "medium", "high", "xhigh"],
    apis: ["openai-completions", "openai-responses", "anthropic-messages", "google-generative-ai"],
    configured_providers: ["openai"],
    providers: [
      {
        id: "openai",
        name: "OpenAI",
        configured: true,
        has_stored_key: true,
        is_custom: false,
        models: [
          { id: "gpt-4o", name: "GPT-4o", reasoning: false },
          { id: "o3-mini", name: "o3-mini", reasoning: true },
        ],
      },
      {
        id: "anthropic",
        name: "Anthropic",
        configured: false,
        has_stored_key: false,
        is_custom: false,
        models: [{ id: "claude-sonnet-4-5", name: "Claude Sonnet 4.5", reasoning: true }],
      },
    ],
    custom_providers: {},
    models_error: null,
  };

  let piStatusState = {
    available: true,
    sdk_version: "0.65.0",
    default_provider: "openai",
    default_model: "gpt-4o",
    thinking_level: "medium",
    configured_providers: ["openai"],
    providers_count: 2,
    error: null,
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/pi/status": () => ({ status: 200, data: piStatusState }),
      "GET /api/pi/catalog": () => ({ status: 200, data: catalogState }),
      "PUT /api/pi/config": ({ body }) => {
        configCalls.push(body);
        if (body.custom_provider) {
          const cp = body.custom_provider;
          catalogState = {
            ...catalogState,
            custom_providers: { ...catalogState.custom_providers, [cp.id]: cp },
            providers: [
              ...catalogState.providers.filter((p) => p.id !== cp.id),
              {
                id: cp.id,
                name: cp.name || cp.id,
                configured: true,
                has_stored_key: Boolean(cp.apiKey),
                is_custom: true,
                base_url: cp.baseUrl,
                api: cp.api,
                models: cp.models,
              },
            ],
          };
        } else if (body.delete_custom_provider) {
          const delId = body.delete_custom_provider;
          const nextCustom = { ...catalogState.custom_providers };
          delete nextCustom[delId];
          catalogState = {
            ...catalogState,
            custom_providers: nextCustom,
            providers: catalogState.providers.filter((p) => p.id !== delId),
          };
        } else {
          const nextProvider = body.default_provider || catalogState.settings.defaultProvider;
          const nextModel = body.default_model || catalogState.settings.defaultModel;
          const nextThinking = body.default_thinking_level || catalogState.settings.defaultThinkingLevel;
          catalogState = {
            ...catalogState,
            settings: { defaultProvider: nextProvider, defaultModel: nextModel, defaultThinkingLevel: nextThinking },
            providers: catalogState.providers.map((p) =>
              body.provider_auth && p.id === body.provider_auth.provider
                ? { ...p, configured: Boolean(body.provider_auth.api_key), has_stored_key: Boolean(body.provider_auth.api_key) }
                : p
            ),
          };
          piStatusState = {
            ...piStatusState,
            default_provider: nextProvider,
            default_model: nextModel,
            thinking_level: nextThinking,
          };
        }
        return {
          status: 200,
          data: {
            catalog: catalogState,
            drive_sync: { ok: true, synced_at: "2026-12-09T06:30:00Z", error: null },
          },
        };
      },
    }),
  });

  await h.app.boot();
  assert.equal(h.$("pi-status").textContent, "openai / gpt-4o");

  // Open Pi Model Config
  await h.$("btn-pi-config").click();
  assert.equal(h.$("pi-config-panel").hidden, false);
  assert.equal(h.$("pi-provider").value, "openai");
  assert.equal(h.$("pi-model").value, "gpt-4o");
  assert.match(h.$("pi-api-key").placeholder, /Saved/i);

  // Switch provider to anthropic -> models cascade and placeholder resets
  h.$("pi-provider").value = "anthropic";
  await h.$("pi-provider").dispatchEvent({ type: "change" });
  assert.equal(h.$("pi-model").value, "claude-sonnet-4-5");
  assert.match(h.$("pi-api-key").placeholder, /Enter API Key/);

  // Save provider + model + thinking + timeout + API key
  assert.equal(h.$("pi-timeout").value, "0");
  h.$("pi-thinking").value = "high";
  h.$("pi-timeout").value = "600";
  h.$("pi-api-key").value = "sk-ant-test-123";
  await h.$("pi-config-form").dispatchEvent({ type: "submit" });
  assert.deepEqual(configCalls[0], {
    default_provider: "anthropic",
    default_model: "claude-sonnet-4-5",
    default_thinking_level: "high",
    chat_timeout_seconds: 600,
    provider_auth: { provider: "anthropic", api_key: "sk-ant-test-123" },
  });
  assert.equal(h.$("pi-api-key").value, "");
  assert.equal(h.$("pi-status").textContent, "anthropic / claude-sonnet-4-5");

  // Clear key
  await h.$("btn-pi-clear-key").click();
  assert.deepEqual(configCalls[1], {
    provider_auth: { provider: "anthropic", api_key: "" },
  });

  // Add custom provider
  h.$("pi-custom-id").value = "deepseek";
  h.$("pi-custom-name").value = "DeepSeek";
  h.$("pi-custom-base-url").value = "https://api.deepseek.com/v1";
  h.$("pi-custom-api").value = "openai-completions";
  h.$("pi-custom-api-key").value = "sk-ds-123";
  h.$("pi-custom-models").value = "deepseek-chat, deepseek-reasoner";
  await h.$("pi-custom-form").dispatchEvent({ type: "submit" });
  assert.deepEqual(configCalls[2], {
    custom_provider: {
      id: "deepseek",
      name: "DeepSeek",
      baseUrl: "https://api.deepseek.com/v1",
      api: "openai-completions",
      apiKey: "sk-ds-123",
      models: [
        { id: "deepseek-chat", name: "deepseek-chat", reasoning: false },
        { id: "deepseek-reasoner", name: "deepseek-reasoner", reasoning: false },
      ],
    },
  });
  assert.match(h.$("pi-custom-list").textContent, /deepseek/);

  // Delete custom provider
  const delBtn = h.$("pi-custom-list").querySelector(".btn-delete-custom-provider");
  assert.ok(delBtn, "custom provider list must expose delete button");
  await delBtn.click();
  assert.deepEqual(configCalls[3], { delete_custom_provider: "deepseek" });
  h.app.destroy();
});

test("Slice 9: Left auto-adapt streams live Pi activity logs into the right Pi Agent pane", async () => {
  let resolveAdapt;
  let adaptStarted = false;
  const adaptPromise = new Promise((r) => {
    resolveAdapt = r;
  });

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/pi/activity": () => ({
        status: 200,
        data: adaptStarted
          ? {
              running: true,
              label: "自动适配：lightx2v/Minimax-H3-Turbo-Fusion",
              events: [
                { kind: "status", text: "拉取模型文档 lightx2v/Minimax-H3-Turbo-Fusion", time: "22:45:01" },
                { kind: "tool_start", text: "调用 fetch_model_docs", time: "22:45:02" },
              ],
              partial_text: "正在生成加载与推理脚本…",
            }
          : { running: false, events: [], partial_text: "" },
      }),
      "POST /api/notebooks": async () => {
        adaptStarted = true;
        await adaptPromise;
        return {
          status: 201,
          data: {
            cached: false,
            updated: true,
            assistant_message: "已适配完成。",
            notebook: {
              id: "nb-h3live",
              title: "Minimax H3",
              kind: "inference",
              model: "lightx2v/Minimax-H3-Turbo-Fusion",
              runner: "custom",
              recommended_gpu: "H100",
              ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", target: "prompt" }], hud: [], output_type: "video" },
              chat_history: [
                { role: "user", content: "适配 lightx2v/Minimax-H3-Turbo-Fusion" },
                { role: "assistant", content: "已适配完成。", updated_notebook: true },
              ],
            },
          },
        };
      },
    }),
  });

  await h.app.boot();
  h.$("quick-input").value = "lightx2v/Minimax-H3-Turbo-Fusion";
  const clickTask = h.$("btn-auto-adapt").click();

  // While auto-adapt is in flight, fire the 400ms Pi activity poll timer and verify logs render in right Pi pane
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(h.$("chat-loading").hidden, false);
  const pollTimer = [...h.timers.values()].find((t) => t.ms === 400);
  assert.ok(pollTimer, "expected 400ms Pi activity poll timer during auto-adapt");
  h.timers.delete(pollTimer.id);
  await pollTimer.fn();
  const threadText = h.$("chat-thread").textContent;
  assert.match(threadText, /fetch_model_docs/);
  assert.match(threadText, /正在生成加载与推理脚本/);

  // Complete auto-adapt and confirm final Notebook & chat history render cleanly
  resolveAdapt();
  await clickTask;
  assert.equal(h.$("chat-loading").hidden, true);
  assert.equal(h.$("nb-title").textContent, "Minimax H3");
  assert.match(h.$("chat-thread").textContent, /已适配完成/);
  h.app.destroy();
});

test("Slice 10: Backend ui_schema.inputs using name renders all visual controls, avoids string filename in values, and Start Service works without prompt", async () => {
  const startCalls = [];
  const nb = {
    id: "nb-h3schema",
    title: "MiniMax-H3 Turbo Fusion",
    kind: "inference",
    model: "lightx2v/Minimax-H3-Turbo-Fusion",
    runner: "custom",
    recommended_gpu: "H100",
    recommended_shape: "SHAPE_HIGHMEM",
    ui_schema: {
      inputs: [
        { name: "prompt", label: "提示词", type: "textarea", target: "prompt", default: "", required: true },
        { name: "reference_images", label: "参考图", type: "file", target: "files", default: "", required: false },
        { name: "steps", label: "步数", type: "select", target: "parameters", default: "4", options: [{ value: "4", label: "4" }, { value: "8", label: "8" }] },
        { name: "duration", label: "时长", type: "slider", target: "parameters", default: 6, min: 4, max: 15, step: 1 },
      ],
      hud: [{ key: "stage", label: "阶段", unit: "" }],
      output_type: "video",
    },
    chat_history: [],
  };

  // Pure helper check: name-based inputs normalize cleanly and file attachments go only into files[]
  const panelMod = loadPanelModule();
  const fields = panelMod.getEffectiveInputFields(nb);
  assert.equal(fields.length, 4);
  assert.equal(fields[0].key, "prompt");
  const payload = panelMod.buildNotebookRunPayload(nb, {
    rawValues: { prompt: "海边日落", steps: "4", duration: "8" },
    filesByField: {
      reference_images: [{ name: "ref.png", mime: "image/png", size: 4, base64: "AAAA" }],
    },
  });
  assert.equal(payload.values.prompt, "海边日落");
  assert.equal(payload.values.steps, "4");
  assert.equal(payload.values.duration, 8);
  assert.equal(payload.values.reference_images, undefined, "file field must NOT put filename string into values");
  assert.equal(payload.files.length, 1);

  // DOM check: all 4 inputs render + clicking Start Service calls POST /api/notebooks/{id}/start with zero prompt!
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-h3schema": () => ({ status: 200, data: { notebook: nb } }),
      "POST /api/notebooks/nb-h3schema/start": ({ body }) => {
        startCalls.push(body);
        return {
          status: 202,
          data: {
            id: "11112222333344445555666677778888",
            notebook_id: "nb-h3schema",
            status: "succeeded",
            resource_state: "retained",
            hud: { stage: "就绪" },
            stages: { allocate: { outcome: "completed" }, load: { outcome: "completed" } },
            result: { ready: true, text: "服务已启动" },
          },
        };
      },
    }),
  });

  await h.app.boot();
  assert.ok(h.$("dyn-prompt"), "prompt textarea must render from name-based ui_schema");
  assert.ok(h.$("dyn-reference_images"), "file input must render from name-based ui_schema");
  assert.ok(h.$("dyn-steps"), "select input must render from name-based ui_schema");
  assert.ok(h.$("dyn-duration"), "slider input must render from name-based ui_schema");

  // Leave prompt EMPTY and click Start Service -> succeeds without prompt error!
  h.$("dyn-prompt").value = "";
  await h.$("btn-start-service").click();
  assert.equal(startCalls.length, 1);
  assert.equal(startCalls[0].async, true);
  assert.equal(h.$("notice").classList.contains("notice-error"), false);
  h.app.destroy();
});

test("Slice 11: Studio stylesheet locks viewport height and gives each pane an internal scrollbar", () => {
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  assert.match(css, /\.app-shell\s*\{[^}]*height:\s*100d?vh;/);
  assert.match(css, /\.app-shell\s*\{[^}]*overflow:\s*hidden;/);
  assert.match(css, /\.studio-grid\s*\{[^}]*overflow:\s*hidden;/);
  assert.match(css, /\.pane\s*\{[^}]*overflow:\s*hidden;/);
  assert.match(css, /\.pane-center\s*\{[^}]*overflow-y:\s*auto;/);
  assert.match(css, /\.nb-list\s*\{[^}]*overflow-y:\s*auto;/);
  assert.match(css, /\.chat-thread\s*\{[^}]*overflow-y:\s*auto;/);
  assert.match(css, /\.settings-panel\s*\{[^}]*overflow-y:\s*auto;/);
  assert.doesNotMatch(css, /var\(--ink\b|var\(--ink-muted\b|var\(--danger\b/, "no undefined CSS custom properties");
});

test("Slice 12: Switching notebooks isolates Pi sessions & badge, and running job live drive_auth_url renders auto-resume banner", async () => {
  const nbA = {
    id: "nb-alpha",
    title: "Alpha 模型",
    kind: "inference",
    runner: "custom",
    model: "org/alpha",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "text" },
    chat_history: [
      { role: "user", content: "适配 Alpha" },
      { role: "assistant", content: "Alpha 会话回复" },
    ],
  };
  const nbB = {
    id: "nb-beta",
    title: "Beta 训练",
    kind: "training",
    runner: "custom",
    model: "org/beta",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "text" },
    chat_history: [
      { role: "user", content: "适配 Beta" },
      { role: "assistant", content: "Beta 会话回复" },
    ],
  };
  let liveJob = {
    id: "aaaa1111bbbb2222cccc3333dddd4444",
    notebook_id: "nb-alpha",
    status: "running",
    phase: "mount_drive",
    drive_auth_url: "https://accounts.google.com/o/oauth2/v2/auth?client_id=test",
    stages: { allocate: { outcome: "completed" }, mount_drive: { outcome: "running" } },
    logs: ["请在浏览器完成 Google Drive 授权，授权后系统会自动继续挂载…"],
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nbA, nbB] } }),
      "GET /api/notebooks/nb-alpha": () => ({ status: 200, data: { notebook: nbA } }),
      "GET /api/notebooks/nb-beta": () => ({ status: 200, data: { notebook: nbB } }),
      "GET /api/jobs": () => ({ status: 200, data: { jobs: [liveJob] } }),
    }),
  });

  await h.app.boot();
  // Active notebook is Alpha -> badge & chat show Alpha + live Drive auto-resume banner
  assert.match(h.$("pi-session-badge").textContent, /Alpha 模型/);
  assert.match(h.$("chat-thread").textContent, /Alpha 会话回复/);
  assert.doesNotMatch(h.$("chat-thread").textContent, /Beta 会话回复/);
  assert.match(h.$("drive-auth-slot").textContent, /resume automatically/i);
  const link = h.$("drive-auth-slot").querySelector("a");
  assert.ok(link && link.href.startsWith("https://accounts.google.com/"));

  // Switch to Beta -> badge & chat switch cleanly to Beta's session
  const nbButtons = h.$("nb-list").querySelectorAll("button");
  await nbButtons[1].click();
  assert.match(h.$("pi-session-badge").textContent, /Beta 训练/);
  assert.match(h.$("chat-thread").textContent, /Beta 会话回复/);
  assert.doesNotMatch(h.$("chat-thread").textContent, /Alpha 会话回复/);
  h.app.destroy();
});

test("Slice 13: Start Service button locks while starting/ready, default keep-alive is always-on, mid-session keep-alive updates live, and ready popup alerts when away", async () => {
  const nb = {
    id: "nb-lock",
    title: "Lock Test",
    kind: "inference",
    runner: "custom",
    model: "org/lock",
    recommended_gpu: "A100",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "text" },
    chat_history: [],
  };
  const nbOther = {
    id: "nb-other",
    title: "Other NB",
    kind: "inference",
    runner: "custom",
    model: "org/other",
    recommended_gpu: "L4",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "text" },
    chat_history: [],
  };
  let startCount = 0;
  let lastStartBody = null;
  let keepAliveUpdates = [];
  let currentJobs = [];
  let currentRuntime = { warm: null, orphaned_endpoints: [], recovery_error: null };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/account": () => ({
        status: 200,
        data: {
          connected: true,
          email: "me@example.com",
          usage: { paid_compute_units_balance: 500 },
          specs: [
            { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" }, eligible: true },
          ],
        },
      }),
      "GET /api/settings": () => ({
        status: 200,
        data: {
          default_gpu: "A100",
          default_shape: "SHAPE_STANDARD",
          keep_alive_seconds: -1,
          use_drive_cache: true,
          drive_cache_dir: "/content/drive/MyDrive/colab-inference-cache",
          drive_sync: { ok: true },
        },
      }),
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb, nbOther] } }),
      "GET /api/notebooks/nb-lock": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/notebooks/nb-other": () => ({ status: 200, data: { notebook: nbOther } }),
      "GET /api/jobs": () => ({ status: 200, data: { jobs: currentJobs } }),
      "GET /api/runtime": () => ({ status: 200, data: currentRuntime }),
      "POST /api/runtime/keep-alive": ({ body }) => {
        keepAliveUpdates.push(body.keep_alive_seconds);
        if (currentRuntime.warm) {
          currentRuntime = {
            ...currentRuntime,
            warm: { ...currentRuntime.warm, keep_alive_seconds: body.keep_alive_seconds, always_on: body.keep_alive_seconds === -1 },
          };
        }
        return { status: 200, data: currentRuntime };
      },
      "POST /api/notebooks/nb-lock/start": ({ body }) => {
        startCount += 1;
        lastStartBody = body;
        const job = {
          id: "bbbb1111cccc2222dddd3333eeee4444",
          notebook_id: "nb-lock",
          model_label: "org/lock",
          spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" },
          load_only: true,
          status: "running",
          stages: { allocate: { outcome: "completed" }, load: { outcome: "running" } },
          logs: ["加载中…"],
        };
        currentJobs = [job];
        return { status: 202, data: job };
      },
      "GET /api/jobs/bbbb1111cccc2222dddd3333eeee4444": () => ({ status: 200, data: currentJobs[0] }),
    }),
  });

  await h.app.boot();
  assert.equal(h.$("keep-alive").value, "-1");
  assert.equal(h.$("btn-start-service").disabled, false);
  assert.equal(h.$("btn-start-service").textContent, "Start Service");

  // Click Start Service -> defaults to always-on (-1) and locks button as "Starting…"
  await h.$("btn-start-service").click();
  assert.equal(startCount, 1);
  assert.equal(lastStartBody.keep_alive_seconds, -1);
  assert.equal(h.$("btn-start-service").disabled, true);
  assert.equal(h.$("btn-start-service").textContent, "Starting…");

  // Second click while starting is ignored
  await h.$("btn-start-service").click();
  assert.equal(startCount, 1);

  // Switch keep-alive mid-startup to 30 min -> calls POST /api/runtime/keep-alive immediately
  h.$("keep-alive").value = "1800";
  await h.$("keep-alive").dispatchEvent({ type: "change" });
  assert.deepEqual(keepAliveUpdates, [1800]);

  // Switch to another Notebook while nb-lock is still starting
  const nbButtons = h.$("nb-list").querySelectorAll("button");
  await nbButtons[1].click();
  assert.equal(h.$("nb-title").textContent, "Other NB");

  // Now nb-lock finishes loading (ready to test!) -> global popup alerts user on the other page!
  currentJobs = [{ ...currentJobs[0], status: "succeeded", gpu: "A100", resource_state: "retained" }];
  currentRuntime = {
    warm: {
      endpoint: "gpu-a100-1",
      spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" },
      notebook_id: "nb-lock",
      model: "org/lock",
      gpu: "A100",
      state: "idle",
      always_on: false,
      keep_alive_seconds: 1800,
    },
    orphaned_endpoints: [],
    recovery_error: null,
  };
  const pollEntry = [...h.timers.values()].find((t) => t.ms === 1200);
  assert.ok(pollEntry, "must schedule 1200ms active job poll timer");
  h.timers.delete(pollEntry.id);
  await pollEntry.fn();

  assert.equal(h.$("global-service-popup").hidden, false);
  assert.match(h.$("global-popup-body").textContent, /Lock Test.*ready/i);

  // Click "Go to Test" -> switches back to nb-lock, hides popup, and Start Service button is locked ("Started")
  await h.$("btn-global-popup-open").click();
  assert.equal(h.$("global-service-popup").hidden, true);
  assert.equal(h.$("nb-title").textContent, "Lock Test");
  assert.equal(h.$("btn-start-service").textContent, "Started");
  assert.equal(h.$("btn-start-service").disabled, true);

  // Switching GPU spec dropdown to L4 unlocks button as "Switch GPU"
  const otherOpt = h.$("spec").options.find((o) => o.value && o.value.includes('"L4"'));
  assert.ok(otherOpt);
  h.$("spec").value = otherOpt.value;
  await h.$("spec").dispatchEvent({ type: "change" });
  assert.equal(h.$("btn-start-service").disabled, false);
  assert.equal(h.$("btn-start-service").textContent, "Switch GPU");
  h.app.destroy();
});

test("Slice 14: No global popup or desktop notify fires when user is viewing the active Notebook in a focused window; desktop notify fires when window is hidden/unfocused", async () => {
  const nb = {
    id: "nb-here",
    title: "Current NB",
    kind: "inference",
    runner: "custom",
    model: "org/here",
    recommended_gpu: "A100",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "text" },
    chat_history: [],
  };
  let desktopNotifies = [];
  let job1 = {
    id: "cccc1111dddd2222eeee3333ffff4444",
    notebook_id: "nb-here",
    load_only: true,
    status: "running",
    spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" },
  };
  let job2 = {
    id: "dddd1111eeee2222ffff3333aaaa4444",
    notebook_id: "nb-here",
    load_only: true,
    status: "running",
    spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" },
  };
  let activeJob = job1;

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-here": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/jobs": () => ({ status: 200, data: { jobs: [activeJob] } }),
      "POST /api/notify/desktop": ({ body }) => {
        desktopNotifies.push(body);
        return { status: 200, data: { ok: true, sent: true } };
      },
    }),
  });

  // 1. User IS on nb-here in a focused visible tab -> NO popup and NO desktop notify
  h.document.hidden = false;
  h.document.hasFocus = () => true;
  await h.app.boot();
  activeJob = { ...job1, status: "succeeded", gpu: "A100" };
  const bgTimer1 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bgTimer1.id);
  await bgTimer1.fn();
  assert.equal(h.$("global-service-popup").hidden, true, "popup must stay hidden when user is right on the page");
  assert.equal(desktopNotifies.length, 0, "desktop notify must NOT fire when user is looking at the page");

  // 2. User switches away to another app (window unfocused) -> BOTH popup and desktop notify fire
  activeJob = job2;
  const bgTimer2 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bgTimer2.id);
  await bgTimer2.fn();
  h.document.hidden = true;
  h.document.hasFocus = () => false;
  activeJob = { ...job2, status: "succeeded", gpu: "A100" };
  const bgTimer3 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bgTimer3.id);
  await bgTimer3.fn();
  assert.equal(h.$("global-service-popup").hidden, false);
  assert.equal(desktopNotifies.length, 1);
  assert.match(desktopNotifies[0].message, /Current NB.*ready/i);
  h.app.destroy();
});

test("Slice 15: GPU dropdown displays VRAM, filters GPUs below Notebook min_vram_gb, and real-time syncs GPU/keep-alive/Drive changes", async () => {
  const nb80 = {
    id: "nb-vram80",
    title: "H3 Video",
    kind: "inference",
    runner: "custom",
    model: "lightx2v/Minimax-H3-Turbo-Fusion",
    recommended_gpu: "A100",
    recommended_shape: "SHAPE_HIGHMEM",
    ui_schema: {
      inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }],
      hud: [],
      output_type: "video",
      notes: "33B 主干，需 80GB 显存",
    },
    chat_history: [],
  };
  const nbSmall = {
    id: "nb-small",
    title: "Small Model",
    kind: "inference",
    runner: "transformers",
    model: "Qwen/Qwen3-4B",
    recommended_gpu: "T4",
    min_vram_gb: 16,
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea" }], hud: [], output_type: "text" },
    chat_history: [],
  };

  const savedNbPatches = [];
  const savedSettingsPatches = [];

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb80, nbSmall] } }),
      "GET /api/notebooks/nb-vram80": () => ({ status: 200, data: { notebook: nb80 } }),
      "GET /api/notebooks/nb-small": () => ({ status: 200, data: { notebook: nbSmall } }),
      "PUT /api/notebooks/nb-vram80": ({ body }) => {
        savedNbPatches.push(body);
        Object.assign(nb80, body);
        return { status: 200, data: { notebook: nb80, drive_sync: { ok: true, synced_at: "2026-12-09T09:20:00Z" } } };
      },
      "PUT /api/settings": ({ body }) => {
        savedSettingsPatches.push(body);
        return { status: 200, data: { settings: body, drive_sync: { ok: true, synced_at: "2026-12-09T09:20:00Z" } } };
      },
    }),
  });

  await h.app.boot();

  // 80GB Notebook -> dropdown shows ONLY >= 80GB GPUs with VRAM labels (no T4 16GB, L4 24GB, or A100 40GB!)
  const labels80 = h.$("spec").options.map((o) => o.textContent);
  assert.ok(labels80.length >= 3);
  assert.ok(labels80.every((t) => /80GB|96GB/.test(t)), `expected only >=80GB GPUs, got: ${labels80.join(", ")}`);
  assert.ok(!labels80.some((t) => /T4|L4|40GB/.test(t)));
  assert.match(h.$("nb-badges").textContent, /VRAM ≥ 80GB/);

  // Switching GPU from A100 Highmem -> H100 immediately persists to PUT /api/notebooks/nb-vram80 (Drive sync!)
  const h100Opt = h.$("spec").options.find((o) => o.textContent.includes("H100"));
  assert.ok(h100Opt);
  h.$("spec").value = h100Opt.value;
  await h.$("spec").dispatchEvent({ type: "change" });
  assert.equal(savedNbPatches.length, 1);
  assert.equal(savedNbPatches[0].recommended_gpu, "H100");
  assert.equal(savedNbPatches[0].recommended_shape, "SHAPE_STANDARD");

  // Switching keep-alive & Drive checkbox immediately persists to PUT /api/settings (Drive sync!)
  h.$("keep-alive").value = "1800";
  await h.$("keep-alive").dispatchEvent({ type: "change" });
  h.$("use-drive-cache").checked = false;
  await h.$("use-drive-cache").dispatchEvent({ type: "change" });
  assert.ok(savedSettingsPatches.some((p) => p.keep_alive_seconds === 1800));
  assert.ok(savedSettingsPatches.some((p) => p.use_drive_cache === false));

  // Switching to 16GB Small Model restores all GPUs (T4 16GB, L4 24GB, ...)
  const nbButtons = h.$("nb-list").querySelectorAll("button");
  await nbButtons[1].click();
  const labelsSmall = h.$("spec").options.map((o) => o.textContent);
  assert.ok(labelsSmall.some((t) => /T4 · 16GB/.test(t)));
  assert.ok(labelsSmall.some((t) => /L4 · 24GB/.test(t)));
  h.app.destroy();
});

test("Slice 16: Top bar displays real-time CU remaining time across all active runtimes and hides when idle", async () => {
  const panelMod = loadPanelModule();

  // Pure helper assertions
  assert.equal(
    panelMod.formatCuRemainingTime({ paid_compute_units_balance: 2495.99, consumption_rate_hourly: 0, assignments_count: 0 }),
    null
  );
  assert.equal(
    panelMod.formatCuRemainingTime({ paid_compute_units_balance: 2495.99, consumption_rate_hourly: 10, assignments_count: 0 }),
    null
  );
  const eta1 = panelMod.formatCuRemainingTime({
    paid_compute_units_balance: 125.0,
    consumption_rate_hourly: 10.0,
    assignments_count: 2,
  });
  assert.equal(eta1.text, "12h 30m");
  assert.equal(eta1.level, "ok");
  assert.equal(eta1.count, 2);

  // Elapsed 180s (3 minutes) ticks down cleanly from 12h 30m -> 12h 27m
  const etaTicked = panelMod.formatCuRemainingTime(
    { paid_compute_units_balance: 125.0, consumption_rate_hourly: 10.0, assignments_count: 2 },
    { elapsedSec: 180 }
  );
  assert.equal(etaTicked.text, "12h 27m");

  // Warning (< 2h) and Error (< 30m) levels
  const etaWarn = panelMod.formatCuRemainingTime({ paid_compute_units_balance: 15, consumption_rate_hourly: 10, assignments_count: 1 });
  assert.equal(etaWarn.text, "1h 30m");
  assert.equal(etaWarn.level, "warn");
  const etaErr = panelMod.formatCuRemainingTime({ paid_compute_units_balance: 4, consumption_rate_hourly: 10, assignments_count: 1 });
  assert.equal(etaErr.text, "0h 24m");
  assert.equal(etaErr.level, "err");

  // Live DOM integration with controllable clock
  let fakeNow = 1_700_000_000_000;
  let usageState = {
    paid_compute_units_balance: 2495.9933754438925,
    consumption_rate_hourly: 0.0,
    assignments_count: 0,
  };
  let activeAssignments = [];
  let warmState = null;

  const h = createStudioHarness({
    now: () => fakeNow,
    routes: baseStudioRoutes({
      "GET /api/account/status": {
        status: 200,
        data: { previous: { identity_verified: true, connected: true, time: 1 }, attempt: null },
      },
      "GET /api/account": () => ({
        status: 200,
        data: {
          connected: true,
          email: "user@gmail.com",
          specs: [],
          usage: usageState,
          active_assignments: activeAssignments,
          warnings: {},
        },
      }),
      "GET /api/runtime": () => ({
        status: 200,
        data: { warm: warmState, recovery_error: null },
      }),
    }),
  });

  await h.app.boot();

  // Idle (no runtimes): CU pill formatted cleanly to 2 decimals, ETA pill MUST be hidden!
  assert.equal(h.$("account-pill").textContent, "user@gmail.com · 2495.99 CU");
  assert.equal(h.$("cu-eta-pill").hidden, true);

  // Two active runtimes appear (combined burn rate 20 CU/hr, 125 CU balance -> 6小时15分钟)
  usageState = {
    paid_compute_units_balance: 125.0,
    consumption_rate_hourly: 20.0,
    assignments_count: 2,
  };
  activeAssignments = [
    { endpoint: "m-s-1", accelerator: "A100" },
    { endpoint: "m-s-2", accelerator: "L4" },
  ];
  warmState = {
    endpoint: "m-s-1",
    spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
    keep_alive_seconds: -1,
    busy: false,
  };

  // Next 3s bgPoll detects warm runtime transition -> immediately refreshes account & shows ETA!
  const t1 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(t1.id);
  await t1.fn();
  // Wait microtasks for fire-and-forget refreshAccountQuiet triggered by warm endpoint change
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(h.$("cu-eta-pill").hidden, false);
  assert.equal(h.$("cu-eta-pill").textContent, "6h 15m left");
  assert.match(h.$("cu-eta-pill").title, /2 active runtime\(s\).*20 CU\/hr/);

  // Advance clock by 2 minutes (120s) and fire next 3s bgPoll -> real-time countdown ticks to 6h 13m left!
  fakeNow += 120_000;
  const t2 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(t2.id);
  await t2.fn();
  assert.equal(h.$("cu-eta-pill").textContent, "6h 13m left");

  // All runtimes stop -> warmState becomes null, usage rate returns to 0 -> ETA pill hides immediately!
  warmState = null;
  usageState = { paid_compute_units_balance: 124.33, consumption_rate_hourly: 0.0, assignments_count: 0 };
  activeAssignments = [];
  const t3 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(t3.id);
  await t3.fn();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(h.$("cu-eta-pill").hidden, true);
  assert.equal(h.$("account-pill").textContent, "user@gmail.com · 124.33 CU");

  h.app.destroy();
});

test("Slice 17: Auto-GPU rotation option syncs AUTO to Drive, sends candidate_specs, and Auto-Adapt switches Pi pane to a fresh isolated session", async () => {
  const existingNb = {
    id: "nb-old",
    title: "MiniMax-H3 Turbo Fusion",
    kind: "inference",
    runner: "custom",
    model: "lightx2v/Minimax-H3-Turbo-Fusion",
    recommended_gpu: "G4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 80,
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea" }], hud: [], output_type: "video" },
    chat_history: [
      { role: "user", content: "旧项目消息：不要出现在新适配会话里" },
      { role: "assistant", content: "旧项目回复" },
    ],
  };
  const newNb = {
    id: "nb-newqwen",
    title: "Qwen-Image-2.1 量化版",
    kind: "inference",
    runner: "custom",
    model: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea" }], hud: [], output_type: "image" },
    chat_history: [
      { role: "user", content: "自动适配" },
      { role: "assistant", content: "Qwen-Image 适配完成", updated_notebook: true },
    ],
  };

  const savedPatches = [];
  const startBodies = [];
  let resolveAdapt;
  let adaptStarted = false;
  const adaptGate = new Promise((r) => {
    resolveAdapt = r;
  });

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [existingNb] } }),
      "GET /api/notebooks/nb-old": () => ({ status: 200, data: { notebook: existingNb } }),
      "PUT /api/notebooks/nb-old": ({ body }) => {
        savedPatches.push(body);
        Object.assign(existingNb, body);
        return { status: 200, data: { notebook: existingNb, drive_sync: { ok: true, synced_at: "2026-12-09T10:20:00Z" } } };
      },
      "POST /api/notebooks/nb-old/start": ({ body }) => {
        startBodies.push(body);
        return {
          status: 202,
          data: {
            id: "aaaa1111bbbb2222cccc3333dddd4444",
            notebook_id: "nb-old",
            status: "succeeded",
            load_only: true,
            spec: { variant: "VARIANT_GPU", accelerator: "H100", shape: "SHAPE_STANDARD" },
            candidate_specs: body.candidate_specs,
            result: { ready: true },
          },
        };
      },
      "GET /api/pi/activity": () => ({
        status: 200,
        data: adaptStarted
          ? {
              running: true,
              notebook_id: "nb-draft-temp",
              label: "处理：Qwen-Image",
              events: [{ kind: "tool_start", text: "调用 fetch_model_docs", time: "02:20:01" }],
              partial_text: "正在分析 Qwen-Image-2.1…",
            }
          : { running: false, events: [], partial_text: "" },
      }),
      "POST /api/notebooks": async () => {
        adaptStarted = true;
        await adaptGate;
        return {
          status: 201,
          data: {
            notebook: newNb,
            notebooks: [newNb, existingNb],
            cached: false,
            updated: true,
            assistant_message: "Qwen-Image 适配完成",
          },
        };
      },
    }),
  });

  await h.app.boot();

  // 1. Select AUTO GPU rotation option -> persists recommended_gpu: "AUTO" and submits auto_gpu + ordered >=80GB candidate_specs
  assert.equal(h.$("spec").options[0].value, "AUTO");
  assert.match(h.$("spec").options[0].textContent, /Auto-rotate GPUs.*80GB/);
  h.$("spec").value = "AUTO";
  await h.$("spec").dispatchEvent({ type: "change" });
  assert.equal(savedPatches.length, 1);
  assert.equal(savedPatches[0].recommended_gpu, "AUTO");

  await h.$("btn-start-service").click();
  assert.equal(startBodies.length, 1);
  assert.equal(startBodies[0].auto_gpu, true);
  assert.deepEqual(
    startBodies[0].candidate_specs.map((s) => `${s.accelerator}:${s.shape}`),
    ["G4:SHAPE_STANDARD", "H100:SHAPE_STANDARD", "A100:SHAPE_HIGHMEM"]
  );

  // 2. Click Auto-Adapt for a brand new model -> right Pi pane IMMEDIATELY switches to a clean fresh session (NO old MiniMax-H3 chat!)
  assert.match(h.$("chat-thread").textContent, /旧项目消息/);
  h.$("quick-input").value = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized";
  const adaptTask = h.$("btn-auto-adapt").click();
  await Promise.resolve();
  await Promise.resolve();

  assert.match(h.$("pi-session-badge").textContent, /New Session/);
  assert.doesNotMatch(h.$("chat-thread").textContent, /旧项目消息/, "old notebook messages must NOT appear in new adapt session");

  // Live poll returns backend draft notebook_id -> MUST still render inside the fresh adapting session!
  const actTimer = [...h.timers.values()].find((t) => t.ms === 400);
  assert.ok(actTimer);
  h.timers.delete(actTimer.id);
  await actTimer.fn();
  assert.match(h.$("chat-thread").textContent, /fetch_model_docs/);
  assert.match(h.$("chat-thread").textContent, /正在分析 Qwen-Image-2\.1/);

  // Complete Auto-Adapt -> switches cleanly to newNb and its fresh session
  resolveAdapt();
  await adaptTask;
  assert.equal(h.$("nb-title").textContent, "Qwen-Image-2.1 量化版");
  assert.match(h.$("pi-session-badge").textContent, /Qwen-Image-2\.1/);
  assert.match(h.$("chat-thread").textContent, /Qwen-Image 适配完成/);
  assert.doesNotMatch(h.$("chat-thread").textContent, /旧项目消息/);
  h.app.destroy();
});

test("Slice 18: Clicking Run Test on an already-warm service sends pure business inputs only and keeps service status Ready", async () => {
  const nb = {
    id: "nb-warmcall",
    title: "Qwen-Image-2.1",
    kind: "inference",
    runner: "custom",
    model: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    ui_schema: {
      inputs: [{ name: "prompt", label: "提示词", type: "textarea", target: "prompt", required: true }],
      hud: [],
      output_type: "image",
    },
    chat_history: [],
  };

  const runBodies = [];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-warmcall": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/runtime": () => ({
        status: 200,
        data: {
          warm: {
            endpoint: "gpu-l4-1",
            notebook_id: "nb-warmcall",
            model: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
            gpu: "NVIDIA L4",
            spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
            drive_mounted: false,
            keep_alive_seconds: 1800,
            state: "idle",
          },
          recovery_error: null,
        },
      }),
      "POST /api/notebooks/nb-warmcall/run": ({ body }) => {
        runBodies.push(body);
        return {
          status: 202,
          data: {
            id: "12345678123456781234567812345678",
            notebook_id: "nb-warmcall",
            load_only: false,
            status: "running",
            phase: "infer",
            spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
          },
        };
      },
    }),
  });

  await h.app.boot();
  assert.match(h.$("service-status").textContent, /Ready · L4/);
  assert.equal(h.$("btn-start-service").textContent, "Started");
  assert.equal(h.$("btn-run").textContent, "Run Test");

  // Even with Google Drive checked in UI, Run Test on warm service MUST send pure business payload only!
  h.$("use-drive-cache").checked = true;
  h.$("dyn-prompt").value = "小猪佩奇身上纹";
  await h.$("run-form").dispatchEvent({ type: "submit" });

  assert.equal(runBodies.length, 1);
  assert.deepEqual(runBodies[0].values, { prompt: "小猪佩奇身上纹" });
  assert.equal(runBodies[0].spec, undefined, "must not resend spec to warm service");
  assert.equal(runBodies[0].use_drive_cache, undefined, "must not trigger Drive mount on warm service");
  assert.equal(runBodies[0].keep_alive_seconds, undefined, "must not resend keep_alive on warm service");

  // While test inference is running, service stays Ready and run button shows Running…
  assert.match(h.$("service-status").textContent, /Ready · L4/);
  assert.equal(h.$("btn-start-service").textContent, "Started");
  assert.equal(h.$("btn-run").disabled, true);
  assert.equal(h.$("btn-run").textContent, "Running…");
  h.app.destroy();
});

test("Slice 19: Entering or returning to page auto-refreshes timed-out Drive auth, notifies when Drive auth needed away, and skips ancient jobs", async () => {
  const nb = {
    id: "nb-drive-retry",
    title: "Qwen-Image-2.1",
    kind: "inference",
    runner: "custom",
    model: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "image" },
    chat_history: [],
  };

  // Part A: Opening page after Drive auth timed out with retained L4 GPU -> auto-refreshes start ONCE reusing L4
  const startCallsA = [];
  let jobsA = [
    {
      id: "11111111222222223333333344444444",
      notebook_id: "nb-drive-retry",
      status: "failed",
      load_only: true,
      endpoint: "gpu-l4-retained",
      resource_state: "retained",
      keep_alive_seconds: -1,
      use_drive_cache: true,
      drive_cache_dir: "/content/drive/MyDrive/colab-inference-cache",
      spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      error: "首次使用 Google Drive 缓存需要授权 Drive 访问权限。",
      error_code: "drive_auth_required",
      error_detail: { auth_url: "https://accounts.google.com/o/oauth2/auth?expired=1" },
      finished_at: "2026-12-09T16:15:00.000Z",
    },
  ];
  const warmL4 = {
    endpoint: "gpu-l4-retained",
    spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
    model: null,
    notebook_id: null,
    drive_mounted: false,
    always_on: true,
    keep_alive_seconds: -1,
    state: "idle",
  };
  let nowMs = Date.parse("2026-12-09T16:18:00.000Z");

  const hA = createStudioHarness({
    now: () => nowMs,
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-drive-retry": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/jobs": () => ({ status: 200, data: { jobs: jobsA } }),
      "GET /api/runtime": () => ({ status: 200, data: { warm: warmL4, recovery_error: null } }),
      "POST /api/notebooks/nb-drive-retry/start": ({ body }) => {
        startCallsA.push(body);
        const freshJob = {
          id: "aaaaaaaa11111111bbbbbbbb22222222",
          notebook_id: "nb-drive-retry",
          status: "running",
          load_only: true,
          phase: "mount_drive",
          drive_auth_url: "https://accounts.google.com/o/oauth2/auth?fresh=2",
          spec: body.spec,
        };
        jobsA = [freshJob, ...jobsA];
        return { status: 202, data: freshJob };
      },
    }),
  });

  await hA.app.boot();
  assert.equal(startCallsA.length, 1, "entering page after Drive auth timeout must auto-refresh request");
  assert.deepEqual(startCallsA[0].spec, { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" });
  assert.equal(startCallsA[0].use_drive_cache, true);
  assert.equal(startCallsA[0].keep_alive_seconds, -1);
  assert.match(hA.$("notice").textContent, /requesting a fresh auth link/i);
  const freshLink = hA.$("drive-auth-slot").querySelector("a");
  assert.ok(freshLink && freshLink.href === "https://accounts.google.com/o/oauth2/auth?fresh=2");
  hA.app.destroy();

  // Part B: Tab hidden while Drive auth appears (desktop popup!), times out while hidden, then returning to tab (visibilitychange + focus) auto-refreshes ONCE
  let nowB = Date.parse("2026-12-09T16:09:00.000Z");
  const startCallsB = [];
  const desktopAlertsB = [];
  let jobsB = [
    {
      id: "bbbbbbbb111111112222222233333333",
      notebook_id: "nb-drive-retry",
      status: "running",
      load_only: true,
      phase: "allocate",
      endpoint: null,
      spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
    },
  ];
  let warmB = null;

  const hB = createStudioHarness({
    now: () => nowB,
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-drive-retry": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/jobs": () => ({ status: 200, data: { jobs: jobsB } }),
      "GET /api/runtime": () => ({ status: 200, data: { warm: warmB, recovery_error: null } }),
      "POST /api/notify/desktop": ({ body }) => {
        desktopAlertsB.push(body);
        return { status: 200, data: { ok: true } };
      },
      "POST /api/notebooks/nb-drive-retry/start": ({ body }) => {
        startCallsB.push(body);
        const retried = {
          id: "cccccccc111111112222222233333333",
          notebook_id: "nb-drive-retry",
          status: "running",
          load_only: true,
          phase: "mount_drive",
          drive_auth_url: "https://accounts.google.com/o/oauth2/auth?returned=3",
          spec: body.spec,
        };
        jobsB = [retried, ...jobsB];
        return { status: 202, data: retried };
      },
    }),
  });

  await hB.app.boot();
  assert.equal(startCallsB.length, 0);

  // User leaves tab -> Drive auth URL arrives -> pops global popup & desktop notification
  hB.document.hidden = true;
  jobsB = [
    {
      ...jobsB[0],
      phase: "mount_drive",
      endpoint: "gpu-l4-retained",
      drive_auth_url: "https://accounts.google.com/o/oauth2/auth?while_away=1",
    },
  ];
  const bgTimer1 = [...hB.timers.values()].find((t) => t.ms === 3000);
  hB.timers.delete(bgTimer1.id);
  await bgTimer1.fn();
  assert.equal(desktopAlertsB.length, 1);
  assert.match(desktopAlertsB[0].subtitle, /Drive authorization/i);
  assert.equal(hB.$("global-service-popup").hidden, false);

  // Still away for 5 min -> job times out with drive_auth_required & retains L4 GPU (must NOT auto-refresh while hidden!)
  nowB = Date.parse("2026-12-09T16:15:00.000Z");
  jobsB = [
    {
      ...jobsB[0],
      status: "failed",
      phase: null,
      drive_auth_url: null,
      resource_state: "retained",
      error: "等待 Google Drive 授权超时。",
      error_code: "drive_auth_required",
      error_detail: { auth_url: "https://accounts.google.com/o/oauth2/auth?while_away=1" },
      finished_at: "2026-12-09T16:15:00.000Z",
    },
  ];
  warmB = warmL4;
  const bgTimer2 = [...hB.timers.values()].find((t) => t.ms === 3000);
  hB.timers.delete(bgTimer2.id);
  await bgTimer2.fn();
  assert.equal(startCallsB.length, 0, "must not auto-refresh while tab is still hidden");

  // User returns to the tab -> visibilitychange + focus fire back-to-back -> debounced to EXACTLY ONE auto-refresh!
  nowB = Date.parse("2026-12-09T16:17:00.000Z");
  hB.document.hidden = false;
  await hB.document.dispatchEvent("visibilitychange");
  await hB.env.window.dispatchEvent("focus");
  assert.equal(startCallsB.length, 1, "returning to tab must auto-refresh timed-out Drive auth once");
  assert.equal(hB.$("global-service-popup").hidden, true, "stale popup must hide on auto-refresh");
  assert.equal(hB.$("drive-auth-slot").querySelector("a").href, "https://accounts.google.com/o/oauth2/auth?returned=3");
  hB.app.destroy();

  // Part C: Ancient timeout (>30m ago, no warm GPU) does NOT auto-burn CU on boot, but manual button works
  const startCallsC = [];
  const hC = createStudioHarness({
    now: () => Date.parse("2026-12-09T20:00:00.000Z"),
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-drive-retry": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/jobs": () => ({
        status: 200,
        data: {
          jobs: [
            {
              id: "dddddddd111111112222222233333333",
              notebook_id: "nb-drive-retry",
              status: "failed",
              load_only: true,
              error: "授权超时",
              error_code: "drive_auth_required",
              error_detail: { auth_url: "https://accounts.google.com/o/oauth2/auth?old=1" },
              finished_at: "2026-12-09T16:00:00.000Z",
            },
          ],
        },
      }),
      "POST /api/notebooks/nb-drive-retry/start": ({ body }) => {
        startCallsC.push(body);
        return {
          status: 202,
          data: { id: "eeeeeeee111111112222222233333333", notebook_id: "nb-drive-retry", status: "running", load_only: true },
        };
      },
    }),
  });
  await hC.app.boot();
  assert.equal(startCallsC.length, 0, "must not auto-allocate new GPU for ancient expired timeout");
  const manualBtn = hC.$("btn-refresh-drive-auth");
  assert.ok(manualBtn, "manual refresh Drive auth button must be rendered");
  await manualBtn.click();
  assert.equal(startCallsC.length, 1, "manual refresh button must trigger fresh start request");
  hC.app.destroy();
});

test("Slice 20: Panel transparently recovers from server restart 401, keeps job polling alive across transient drops, and quiets single bgPoll blips", async () => {
  const nb = {
    id: "nb-resilient",
    title: "Resilience Model",
    kind: "inference",
    runner: "custom",
    model: "org/resilient",
    recommended_gpu: "L4",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea", required: true }], hud: [], output_type: "text" },
    chat_history: [],
  };

  let sessionIssued = 0;
  let serverRestarted = false;
  let jobPollAttempt = 0;
  let bgJobsFailNext = false;

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "POST /api/ui-session": () => {
        sessionIssued += 1;
        return { status: 200, data: { session: `ui-sess-${sessionIssued}` } };
      },
      "GET /api/notebooks": ({ headers }) => {
        if (serverRestarted && headers.Authorization === "Bearer ui-sess-1") {
          return { status: 401, data: { error: "请解锁推理台" } };
        }
        return { status: 200, data: { notebooks: [nb] } };
      },
      "GET /api/notebooks/nb-resilient": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/jobs": ({ headers }) => {
        if (serverRestarted && headers.Authorization === "Bearer ui-sess-1") {
          return { status: 401, data: { error: "请解锁推理台" } };
        }
        if (bgJobsFailNext) {
          bgJobsFailNext = false;
          throw new Error("Failed to fetch");
        }
        return { status: 200, data: { jobs: [] } };
      },
      "GET /api/runtime": ({ headers }) => {
        if (serverRestarted && headers.Authorization === "Bearer ui-sess-1") {
          return { status: 401, data: { error: "请解锁推理台" } };
        }
        return { status: 200, data: { warm: null, recovery_error: null } };
      },
      "POST /api/notebooks/nb-resilient/start": () => ({
        status: 202,
        data: { id: "99998888777766665555444433332222", notebook_id: "nb-resilient", status: "running", load_only: true, phase: "allocate" },
      }),
      "GET /api/jobs/99998888777766665555444433332222": () => {
        jobPollAttempt += 1;
        if (jobPollAttempt === 1) {
          return { status: 503, data: { error: "temporary hiccup" } };
        }
        return {
          status: 200,
          data: {
            id: "99998888777766665555444433332222",
            notebook_id: "nb-resilient",
            status: "succeeded",
            load_only: true,
            phase: null,
            result: { text: "服务已就绪" },
          },
        };
      },
    }),
  });

  await h.app.boot();
  assert.equal(sessionIssued, 1);
  assert.equal(h.sessionStorage.getItem("panelSession"), "ui-sess-1");

  // 1) Local server restarts -> old ui-sess-1 gets 401 on bgPoll -> auto-recovers ui-sess-2 transparently!
  serverRestarted = true;
  const bg1 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bg1.id);
  await bg1.fn();
  assert.equal(sessionIssued, 2, "must silently re-establish UI session on local server restart 401");
  assert.equal(h.sessionStorage.getItem("panelSession"), "ui-sess-2");
  assert.equal(h.$("controls").hidden, false, "must stay unlocked");

  // 2) Single transient network blip on bgPoll stays quiet (does not flash scary error notice)
  bgJobsFailNext = true;
  const bg2 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bg2.id);
  await bg2.fn();
  assert.equal(h.$("notice").hidden, true, "single transient bgPoll drop must not flash error banner");

  // 3) Job polling survives transient 503 with backoff and succeeds on next poll!
  await h.$("btn-start-service").click();
  const jp1 = [...h.timers.values()].find((t) => t.ms === 1200);
  assert.ok(jp1, "initial job poll scheduled at 1200ms");
  h.timers.delete(jp1.id);
  await jp1.fn();

  const jpRetry = [...h.timers.values()].find((t) => t.ms === 2400);
  assert.ok(jpRetry, "job poll must reschedule with 2400ms backoff after transient 503 instead of stopping");
  h.timers.delete(jpRetry.id);
  await jpRetry.fn();
  assert.equal(jobPollAttempt, 2);
  assert.match(h.$("run-status").textContent, /Done/);
  h.app.destroy();
});

test("Slice 21: Log viewer defaults scrolled to bottom, preserves DOM across polls, and respects user scroll-up", async () => {
  const nb = {
    id: "nb-logs",
    title: "日志滚动测试",
    kind: "inference",
    model: "org/log-model",
    runner: "custom",
    recommended_gpu: "L4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 16,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "text", notes: "" },
    chat_history: [],
  };

  let pollNum = 0;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-logs": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/jobs": () => {
        pollNum += 1;
        const lines = Array.from({ length: pollNum * 10 }, (_, i) => `line-${i + 1}`);
        return {
          status: 200,
          data: {
            jobs: [
              {
                id: "aaaa1111bbbb2222cccc3333dddd4444",
                notebook_id: "nb-logs",
                status: "running",
                phase: "load",
                logs: lines,
              },
            ],
          },
        };
      },
    }),
  });

  await h.app.boot();
  const det1 = h.$("job-logs-slot").querySelector("details");
  const pre1 = h.$("job-logs-slot").querySelector(".logs-pre");
  assert.ok(det1 && pre1, "logs details and pre must render");
  assert.equal(det1.open, true);

  // Simulate scrollable box height and trigger a poll with more log lines
  pre1.clientHeight = 200;
  pre1.scrollHeight = 1000;
  const bg1 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bg1.id);
  await bg1.fn();

  // Same DOM node reused and pinned to bottom (scrollTop === scrollHeight)
  assert.equal(h.$("job-logs-slot").querySelector(".logs-pre"), pre1, "must reuse pre element instead of replacing DOM");
  assert.equal(pre1.scrollTop, 1000, "must stay auto-scrolled to bottom by default");

  // User scrolls up to read older log lines -> next poll must NOT jump back to top or yank to bottom
  pre1.scrollTop = 320;
  pre1.dispatchEvent({ type: "scroll" });
  pre1.scrollHeight = 1400;
  const bg2 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bg2.id);
  await bg2.fn();
  assert.equal(pre1.scrollTop, 320, "user scroll-up position must be preserved across polls");

  // User scrolls back down near bottom -> auto-follow resumes on next poll
  pre1.scrollTop = 1190;
  pre1.dispatchEvent({ type: "scroll" });
  pre1.scrollHeight = 1800;
  const bg3 = [...h.timers.values()].find((t) => t.ms === 3000);
  h.timers.delete(bg3.id);
  await bg3.fn();
  assert.equal(pre1.scrollTop, 1800, "scrolling back to bottom must re-enable auto-follow");

  h.app.destroy();
});

test("Slice 22: Reused stages render 复用 and Run Test button stays locked while viewing an older job during an active run", async () => {
  const nb = {
    id: "nb-busy",
    title: "复用与按钮锁",
    kind: "inference",
    model: "org/m",
    runner: "custom",
    recommended_gpu: "L4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 16,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "text", notes: "" },
    chat_history: [],
  };
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nb] } }),
      "GET /api/notebooks/nb-busy": () => ({ status: 200, data: { notebook: nb } }),
      "GET /api/runtime": () => ({
        status: 200,
        data: {
          warm: {
            endpoint: "gpu-l4-1",
            notebook_id: "nb-busy",
            model: "org/m",
            gpu: "NVIDIA L4",
            spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
            state: "busy",
            always_on: true,
          },
        },
      }),
      "GET /api/jobs": () => ({
        status: 200,
        data: {
          jobs: [
            {
              id: "11111111111111111111111111111111",
              notebook_id: "nb-busy",
              status: "running",
              phase: "infer",
              stages: {
                allocate: { outcome: "completed", duration_ms: 1.2, reused: true },
                mount_drive: { outcome: "completed", duration_ms: 0.5, reused: true },
                load: { outcome: "completed", duration_ms: 0.4, reused: true },
                infer: { outcome: "running" },
              },
            },
            {
              id: "22222222222222222222222222222222",
              notebook_id: "nb-busy",
              status: "succeeded",
              load_only: true,
              stages: { allocate: { outcome: "completed", duration_ms: 40000 } },
            },
          ],
        },
      }),
    }),
  });

  await h.app.boot();
  // Active job stages show 复用 for allocate/mount_drive/load
  const stagesText = h.$("job-stages-slot").textContent;
  assert.match(stagesText, /Allocate Reused/);
  assert.match(stagesText, /Load Reused/);
  assert.equal(h.$("btn-run").disabled, true);

  // Switch view to the older completed start job -> Run Test button must STILL stay disabled while job 1 is running!
  const pills = h.$("nb-jobs-list").querySelectorAll(".job-pill");
  assert.equal(pills.length, 2);
  await pills[1].click();
  assert.equal(h.$("btn-run").disabled, true, "Run Test must stay disabled while another job is active");
  assert.equal(h.$("btn-run").textContent, "Running…");

  h.app.destroy();
});

test("Slice 23: Sidebar CSS prevents card overflow and UI supports concurrent multi-Notebook multi-GPU runtimes", async () => {
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  assert.match(css, /\.nb-list\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/s);
  assert.match(css, /\.nb-list\s*\{[^}]*overflow-x:\s*hidden/s);
  assert.match(css, /\.nb-card\s*\{[^}]*min-width:\s*0/s);
  assert.match(css, /\.nb-card-title\s*\{[^}]*text-overflow:\s*ellipsis/s);

  const nbA = {
    id: "nb-a",
    title: "Qwen-Image-2.1-Uncensored-Omni-Super-Long-Name",
    kind: "inference",
    model: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
    runner: "custom",
    recommended_gpu: "L4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 24,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "image", notes: "" },
    chat_history: [],
  };
  const nbB = {
    id: "nb-b",
    title: "MiniMax-H3",
    kind: "inference",
    model: "lightx2v/Minimax-H3-Turbo-Fusion",
    runner: "custom",
    recommended_gpu: "H100",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 80,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "video", notes: "" },
    chat_history: [],
  };
  const nbC = {
    id: "nb-c",
    title: "Qwen2.5 LoRA",
    kind: "finetune",
    model: "Qwen/Qwen2.5-0.5B-Instruct",
    runner: "custom",
    recommended_gpu: "T4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 16,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "json", notes: "" },
    chat_history: [],
  };

  let runtimes = [
    {
      endpoint: "gpu-l4-a",
      notebook_id: "nb-a",
      model: nbA.model,
      gpu: "NVIDIA L4",
      spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      state: "idle",
      always_on: true,
      keep_alive_seconds: -1,
    },
    {
      endpoint: "gpu-h100-b",
      notebook_id: "nb-b",
      model: nbB.model,
      gpu: "NVIDIA H100",
      spec: { variant: "VARIANT_GPU", accelerator: "H100", shape: "SHAPE_STANDARD" },
      state: "idle",
      always_on: true,
      keep_alive_seconds: -1,
    },
  ];
  const releaseCalls = [];

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nbA, nbB, nbC] } }),
      "GET /api/notebooks/nb-a": () => ({ status: 200, data: { notebook: nbA } }),
      "GET /api/notebooks/nb-b": () => ({ status: 200, data: { notebook: nbB } }),
      "GET /api/notebooks/nb-c": () => ({ status: 200, data: { notebook: nbC } }),
      "GET /api/runtime": () => ({ status: 200, data: { warm: runtimes[0] || null, runtimes } }),
      "POST /api/runtime/release": ({ body }) => {
        releaseCalls.push(body);
        if (body?.endpoint) {
          runtimes = runtimes.filter((r) => r.endpoint !== body.endpoint);
        } else {
          runtimes = [];
        }
        return { status: 200, data: { released: true, endpoint: body?.endpoint || null } };
      },
    }),
  });

  await h.app.boot();

  // Top bar shows multi-runtime summary and "Release All"
  assert.match(h.$("runtime-status").textContent, /2 online/);
  assert.match(h.$("runtime-status").textContent, /L4 \+ H100/);
  assert.equal(h.$("runtime-release").textContent, "Release All");

  // Sidebar cards show per-Notebook GPU online tags and preserve full title tooltip
  const cards = h.$("nb-list").querySelectorAll(".nb-card");
  assert.equal(cards.length, 3);
  assert.match(cards[0].textContent, /L4 Online/);
  assert.equal(cards[0].querySelector(".nb-card-title").title, nbA.title);
  assert.match(cards[1].textContent, /H100 Online/);

  // Switching to unstarted nb-c shows "Stopped" + clickable "Start Service" (parallel start allowed!)
  await cards[2].click();
  assert.equal(h.$("service-status").textContent, "Stopped");
  assert.equal(h.$("btn-start-service").disabled, false);
  assert.equal(h.$("btn-start-service").textContent, "Start Service");

  // Switch back to nb-a and click "Stop Service" -> releases ONLY nb-a, leaving nb-b online!
  await h.$("nb-list").querySelectorAll(".nb-card")[0].click();
  assert.match(h.$("service-status").textContent, /Ready · L4/);
  await h.$("btn-stop-service").click();
  assert.deepEqual(releaseCalls, [{ endpoint: "gpu-l4-a", notebook_id: "nb-a" }]);
  assert.equal(runtimes.length, 1);
  assert.equal(runtimes[0].notebook_id, "nb-b");
  assert.match(h.$("runtime-status").textContent, /H100/);

  h.app.destroy();
});

test("Slice 24: EN/ZH i18n defaults to English, switches cleanly to Chinese with Drive settings sync & Pi locale forwarding, syncs newly added Colab GPUs, and enables hot-reload on updated Notebook", async () => {
  const settingsPatches = [];
  const chatBodies = [];
  const nb = {
    id: "nb-i18n",
    title: "Demo Model",
    kind: "inference",
    model: "org/demo",
    runner: "custom",
    recommended_gpu: "L4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 24,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'hi'",
    updated_at: "2026-12-14T04:05:00.000Z",
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea" }], hud: [], output_type: "text" },
    chat_history: [],
  };
  const liveSpecs = [
    { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 24 },
    { key: { variant: "VARIANT_GPU", accelerator: "B200", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 180 },
    { key: { variant: "VARIANT_GPU", accelerator: "GPU_NEXT", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: null },
  ];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/account/status": {
        status: 200,
        data: { previous: { identity_verified: true, connected: true, time: "2026-12-14T04:00:00Z" }, attempt: null },
      },
      "GET /api/account": {
        status: 200,
        data: { connected: true, email: "demo@example.com", specs: liveSpecs, specs_source: "colab_live", usage: { paid_compute_units_balance: 500 } },
      },
      "GET /api/runtime": {
        status: 200,
        data: {
          runtimes: [
            {
              endpoint: "gpu-l4-1",
              spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
              notebook_id: "nb-i18n",
              model: "org/demo",
              gpu: "L4",
              state: "idle",
              always_on: true,
              keep_alive_seconds: -1,
              loaded_at: "2026-12-14T04:00:00.000Z",
            },
          ],
          orphaned_endpoints: [],
          recovery_error: null,
        },
      },
      "PUT /api/settings": (req) => {
        settingsPatches.push(req.body);
        return { status: 200, data: { settings: { ui_locale: req.body.ui_locale || "en" }, drive_sync: { ok: true } } };
      },
      "POST /api/notebooks/nb-i18n/chat": (req) => {
        chatBodies.push(req.body);
        return { status: 200, data: { assistant_message: "ok", updated: false, notebook: nb, chat_history: [] } };
      },
    }),
  });

  await h.app.boot();
  // 1. Default English UI & hot-reload enabled (updated_at > loaded_at on same warm GPU!)
  assert.equal(h.$("btn-locale").textContent, "中文");
  assert.equal(h.$("btn-settings").textContent, "Settings");
  assert.equal(h.$("btn-start-service").disabled, false);
  assert.equal(h.$("btn-start-service").textContent, "Reload Service");

  // 2. Live Colab GPUs (B200 + unknown-VRAM GPU_NEXT) dynamically synced to GPU selects!
  assert.ok(h.$("spec").options.some((o) => o.textContent.includes("B200 · 180GB")));
  assert.ok(h.$("spec").options.some((o) => o.textContent.includes("GPU_NEXT")));
  assert.ok(h.$("edit-recommended-gpu").options.some((o) => o.value === "GPU_NEXT"));

  // 3. Click locale button -> switches live to Simplified Chinese, syncs ui_locale: "zh", forwards locale: "zh" to Pi!
  await h.$("btn-locale").click();
  assert.equal(h.$("btn-locale").textContent, "EN");
  assert.equal(h.$("btn-settings").textContent, "设置");
  assert.equal(h.$("btn-start-service").textContent, "重新加载");
  assert.ok(settingsPatches.some((p) => p.ui_locale === "zh"));

  h.$("chat-input").value = "检查脚本";
  await h.$("chat-form").dispatchEvent({ type: "submit" });
  assert.equal(chatBodies.length, 1);
  assert.equal(chatBodies[0].locale, "zh");

  h.app.destroy();
});

test("Slice 25: Paste images/files in Pi chat & quick-create, and render sandboxed custom/3D/HTML/code previews", async () => {
  const chatBodies = [];
  const createBodies = [];
  const nb = {
    id: "nb-3d",
    title: "Code-Any-Shape",
    kind: "inference",
    model: "Dyfcalid/code-any-shape-4b",
    runner: "custom",
    recommended_gpu: "L4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 24,
    ui_schema: {
      inputs: [{ name: "prompt", label: "Prompt", type: "textarea", target: "prompt", required: true }],
      hud: [],
      output_type: "3d",
      preview_html: "<div id='custom-3d'></div><script>window.addEventListener('colab-studio:render',()=>{});</script>",
    },
    chat_history: [],
  };
  const job = {
    id: "abcdef1234567890abcdef1234567890",
    notebook_id: "nb-3d",
    status: "succeeded",
    result: {
      text: "def shape(): pass",
      artifacts: [
        { name: "shape.glb", mime: "model/gltf-binary", kind: "file", size: 128, url: "/api/jobs/abcdef1234567890abcdef1234567890/artifacts/shape.glb" },
        { name: "shape.py", mime: "text/x-python", kind: "file", size: 32, url: "/api/jobs/abcdef1234567890abcdef1234567890/artifacts/shape.py" },
        { name: "report.html", mime: "text/html", kind: "file", size: 64, url: "/api/jobs/abcdef1234567890abcdef1234567890/artifacts/report.html" },
      ],
    },
    logs: ["done"],
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/jobs": { status: 200, data: { jobs: [job] } },
      "GET /api/jobs/abcdef1234567890abcdef1234567890/artifacts/shape.glb": { status: 200, data: "glTF" },
      "GET /api/jobs/abcdef1234567890abcdef1234567890/artifacts/shape.py": { status: 200, data: "print('hi')" },
      "GET /api/jobs/abcdef1234567890abcdef1234567890/artifacts/report.html": { status: 200, data: "<h1>Report</h1>" },
      "POST /api/notebooks/nb-3d/chat": (req) => {
        chatBodies.push(req.body);
        return { status: 200, data: { assistant_message: "ok", updated: false, notebook: nb, chat_history: [] } };
      },
      "POST /api/notebooks": (req) => {
        createBodies.push(req.body);
        return { status: 201, data: { notebook: nb, notebooks: [nb], cached: false } };
      },
    }),
  });

  await h.app.boot();

  // 1. Sandboxed preview iframes rendered for BOTH ui_schema.preview_html AND report.html (strictly sandbox="allow-scripts", NO allow-same-origin!)
  const iframes = h.$("job-output-slot").querySelectorAll("iframe");
  assert.ok(iframes.length >= 2, `expected >=2 preview iframes (custom preview + report.html), got ${iframes.length}`);
  for (const fr of iframes) {
    assert.equal(fr.getAttribute("sandbox"), "allow-scripts");
    assert.ok(String(fr.src || "").startsWith("/preview-sandbox#"), `unexpected iframe src: ${fr.src}`);
  }
  // Collapsible code preview rendered for shape.py
  const codeDetails = h.$("job-output-slot").querySelectorAll("details");
  assert.ok(codeDetails.length >= 1, "expected collapsible preview for shape.py");
  // Script drawer syncs preview_html
  assert.equal(h.$("edit-preview-html").value, nb.ui_schema.preview_html);

  // 2. Paste image into Pi chat and send with empty text
  const fakePng = {
    name: "clip.png",
    type: "image/png",
    size: 8,
    async arrayBuffer() {
      return new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]).buffer;
    },
  };
  await h.$("chat-input").dispatchEvent({
    type: "paste",
    clipboardData: { files: [fakePng] },
  });
  assert.equal(h.$("chat-attachments").hidden, false);
  h.$("chat-input").value = "";
  await h.$("chat-form").dispatchEvent({ type: "submit" });
  assert.equal(chatBodies.length, 1);
  assert.equal(chatBodies[0].attachments.length, 1);
  assert.equal(chatBodies[0].attachments[0].name, "clip.png");
  assert.equal(chatBodies[0].attachments[0].mime, "image/png");
  assert.equal(h.$("chat-attachments").hidden, true);

  // 3. Paste text file into top-left quick input and click Auto Adapt with empty text
  const fakePy = {
    name: "infer.py",
    type: "text/x-python",
    size: 11,
    async arrayBuffer() {
      return new TextEncoder().encode("print('ok')").buffer;
    },
  };
  await h.$("quick-input").dispatchEvent({
    type: "paste",
    clipboardData: { files: [fakePy] },
  });
  assert.equal(h.$("quick-attachments").hidden, false);
  h.$("quick-input").value = "";
  await h.$("btn-auto-adapt").click();
  assert.equal(createBodies.length, 1);
  assert.equal(createBodies[0].auto_adapt, true);
  assert.equal(createBodies[0].attachments.length, 1);
  assert.equal(createBodies[0].attachments[0].name, "infer.py");
  assert.equal(h.$("quick-attachments").hidden, true);

  h.app.destroy();
});

test("GPU dropdown lists qualifying existing warm GPUs to reuse without overwriting Notebook recommended_gpu", async () => {
  const nbA = {
    id: "nb-a100",
    title: "LTX-2.5",
    kind: "inference",
    model: "ChrisColeTech/LTX-2.5",
    runner: "custom",
    recommended_gpu: "AUTO",
    min_vram_gb: 70,
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea", target: "prompt" }], hud: [], output_type: "video" },
    chat_history: [],
  };
  const nbSmall = {
    id: "nb-t4",
    title: "Small T4",
    kind: "inference",
    model: "org/small",
    runner: "custom",
    recommended_gpu: "T4",
    min_vram_gb: 16,
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea", target: "prompt" }], hud: [], output_type: "text" },
    chat_history: [],
  };
  const nbTarget = {
    id: "nb-target",
    title: "Target 24GB",
    kind: "inference",
    model: "org/target-24g",
    runner: "custom",
    recommended_gpu: "AUTO",
    min_vram_gb: 24,
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea", target: "prompt" }], hud: [], output_type: "image" },
    chat_history: [],
  };

  const startBodies = [];
  const putNbCalls = [];
  const warmRuntimes = [
    {
      endpoint: "ep-a100",
      notebook_id: "nb-a100",
      gpu: "NVIDIA A100-SXM4-80GB",
      spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
      state: "idle",
      keep_alive_seconds: -1,
      always_on: true,
      model: "ChrisColeTech/LTX-2.5",
    },
    {
      endpoint: "ep-t4",
      notebook_id: "nb-t4",
      gpu: "Tesla T4",
      spec: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" },
      state: "idle",
      keep_alive_seconds: -1,
      always_on: true,
      model: "org/small",
    },
  ];

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/account": {
        status: 200,
        data: {
          connected: true,
          email: "u@example.com",
          tier: "PRO",
          specs: [
            { key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 16 },
            { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 24 },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" }, eligible: true, vram_gb: 80 },
          ],
        },
      },
      "GET /api/runtime": { status: 200, data: { warm: warmRuntimes[0], runtimes: warmRuntimes } },
      "GET /api/jobs": { status: 200, data: { jobs: [], warm_runtimes: warmRuntimes, active_id: null } },
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbTarget, nbA, nbSmall] } },
      "PUT /api/notebooks/nb-target": (req) => {
        putNbCalls.push(req.body);
        return { status: 200, data: { notebook: nbTarget } };
      },
      "POST /api/notebooks/nb-target/start": (req) => {
        startBodies.push(req.body);
        return { status: 202, data: { id: "job-takeover-1", notebook_id: "nb-target", status: "queued", load_only: true } };
      },
    }),
  });

  await h.app.boot();

  const specSel = h.$("spec");
  const optValues = specSel.options.map((o) => o.value);
  assert.ok(optValues.includes("REUSE:ep-a100"), `expected REUSE:ep-a100 in ${JSON.stringify(optValues)}`);
  assert.ok(!optValues.includes("REUSE:ep-t4"), "T4 16GB should be filtered out for 24GB notebook");
  assert.equal(specSel.value, "AUTO");
  assert.ok(h.$("spec-label").textContent.includes("1 reusable"));

  specSel.value = "REUSE:ep-a100";
  await specSel.dispatchEvent({ type: "change" });
  assert.equal(putNbCalls.length, 0);
  assert.equal(h.$("btn-start-service").textContent, "Use Existing GPU");
  assert.equal(h.$("btn-run").textContent, "Use GPU & Test");

  await h.$("btn-start-service").click();
  assert.equal(startBodies.length, 1);
  assert.equal(startBodies[0].reuse_endpoint, "ep-a100");
  assert.equal(startBodies[0].auto_gpu, undefined);
  assert.equal(startBodies[0].spec.accelerator, "A100");

  h.app.destroy();
});

test("Auto GPU Test toggle, Run Test auto-diagnosis + reminder banner, and random-on-submit seed controls", async () => {
  const mod = loadPanelModule();

  // 1. Unit checks for detectJobRunIssues
  assert.equal(
    mod.detectJobRunIssues({ status: "succeeded", artifacts: [{ name: "a.mp4" }], logs: ["all good"] }, { ui_schema: { output_type: "video" } }),
    null
  );
  assert.equal(
    mod.detectJobRunIssues({ status: "failed", error_code: "drive_auth_required", error: "auth" }),
    null
  );
  assert.equal(
    mod.detectJobRunIssues({ status: "failed", load_only: true, error: "load err" }),
    null
  );
  const anom1 = mod.detectJobRunIssues(
    { status: "succeeded", artifacts: [], logs: ["done"] },
    { ui_schema: { output_type: "video" } }
  );
  assert.equal(anom1?.kind, "anomaly");
  const anom2 = mod.detectJobRunIssues(
    { status: "succeeded", artifacts: [{ name: "out.mp4" }], logs: ["[ltx25] dropped unsupported pipeline args: [\"image\"]", "[ltx25] audio written: 1 Hz, 2.00s"] },
    { ui_schema: { output_type: "video" } }
  );
  assert.equal(anom2?.kind, "anomaly");
  assert.equal(anom2.reasons.length, 2);

  // 2. End-to-end UI flow: Auto GPU Test toggle, seed randomization on submit, and Run Test auto-fix reminder
  const settingsPutCalls = [];
  const chatCalls = [];
  const runBodies = [];
  let pollCount = 0;

  const nbGen = {
    id: "nb-gen",
    title: "Video Gen",
    kind: "inference",
    runner: "custom",
    model: "org/video",
    recommended_gpu: "A100",
    ui_schema: {
      inputs: [
        { name: "prompt", label: "Prompt", type: "textarea", default: "a sunset" },
        { name: "seed", label: "Seed", type: "seed", default: -1, randomize: true },
      ],
      hud: [{ key: "seed", label: "Seed" }],
      output_type: "video",
    },
    chat_history: [],
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbGen] } },
      "PUT /api/settings": (req) => {
        settingsPutCalls.push(req.body);
        return { status: 200, data: { settings: { pi_auto_gpu_test: req.body.pi_auto_gpu_test } } };
      },
      "POST /api/notebooks/nb-gen/run": (req) => {
        runBodies.push(req.body);
        const id = `job-run-${runBodies.length}`;
        if (runBodies.length === 1) {
          return { status: 202, data: { id, notebook_id: "nb-gen", status: "running", load_only: false } };
        }
        if (runBodies.length === 2) {
          return {
            status: 200,
            data: { id, notebook_id: "nb-gen", status: "succeeded", load_only: false, artifacts: [{ name: "ok.mp4", url: "/api/jobs/x/artifacts/ok.mp4" }], logs: [] },
          };
        }
        return {
          status: 200,
          data: {
            id,
            notebook_id: "nb-gen",
            status: "failed",
            load_only: false,
            error_code: "remote_execution_error",
            error: "Colab infer · RuntimeError: should not auto-trigger when Auto Fix is off",
          },
        };
      },
      "GET /api/jobs/job-run-1": () => {
        pollCount += 1;
        return {
          status: 200,
          data: {
            id: "job-run-1",
            notebook_id: "nb-gen",
            status: "failed",
            load_only: false,
            error_code: "remote_execution_error",
            error: "Colab infer · ValueError: bad audio shape",
            logs: ["Traceback (most recent call last):", "ValueError: bad audio shape"],
          },
        };
      },
      "POST /api/notebooks/nb-gen/chat": (req) => {
        chatCalls.push(req.body);
        return {
          status: 200,
          data: {
            updated: true,
            assistant_message: "Fixed audio shape bug.",
            notebook: { ...nbGen, chat_history: [{ role: "assistant", content: "Fixed audio shape bug.", updated_notebook: true }] },
            chat_history: [{ role: "assistant", content: "Fixed audio shape bug.", updated_notebook: true }],
          },
        };
      },
    }),
  });

  await h.app.boot();

  // Auto GPU Test defaults checked -> uncheck syncs to settings and disables auto_gpu_test in chat
  assert.equal(h.$("pi-auto-gpu-test").checked, true);
  h.$("pi-auto-gpu-test").checked = false;
  await h.$("pi-auto-gpu-test").dispatchEvent({ type: "change" });
  assert.equal(settingsPutCalls.length, 1);
  assert.equal(settingsPutCalls[0].pi_auto_gpu_test, false);

  // Seed field starts with Random checked; submitting Run Test rolls a positive integer seed
  const seedInput = h.$("dyn-seed");
  assert.ok(seedInput, "seed input must render");
  await h.$("run-form").dispatchEvent({ type: "submit" });
  assert.equal(runBodies.length, 1);
  assert.equal(typeof runBodies[0].values.seed, "number");
  assert.ok(runBodies[0].values.seed >= 0);
  const firstSeed = runBodies[0].values.seed;
  assert.equal(seedInput.value, String(firstSeed));

  // Advance 1200ms job poll timer so job-run-1 polls to failed -> triggers auto-diagnosis ONCE with auto_gpu_test: false
  const pollEntry = [...h.timers.values()].find((t) => t.ms === 1200);
  assert.ok(pollEntry, "1200ms job poll timer must be scheduled");
  h.timers.delete(pollEntry.id);
  await pollEntry.fn();
  // Drain microtasks for async maybeAutoDiagnoseRunJob
  for (let i = 0; i < 10; i++) await Promise.resolve();
  assert.equal(pollCount, 1);
  assert.equal(chatCalls.length, 1);
  assert.equal(chatCalls[0].job_id, "job-run-1");
  assert.equal(chatCalls[0].auto_gpu_test, false);
  assert.equal(h.$("pi-autofix-banner").hidden, false);
  assert.match(h.$("pi-autofix-banner").textContent, /updated|Auto GPU Test is off/i);

  // Manual edit to seed locks it (unchecks Random) and sends exact value on next submit
  const liveSeedInput = h.$("dyn-seed");
  liveSeedInput.value = "987654";
  await liveSeedInput.dispatchEvent({ type: "input" });
  await h.$("run-form").dispatchEvent({ type: "submit" });
  assert.equal(runBodies.length, 2);
  assert.equal(runBodies[1].values.seed, 987654);

  // Unchecking Auto Fix persists setting and stops automatic Pi diagnosis on failing Run Test
  assert.equal(h.$("pi-auto-diagnose").checked, true);
  h.$("pi-auto-diagnose").checked = false;
  await h.$("pi-auto-diagnose").dispatchEvent({ type: "change" });
  assert.equal(settingsPutCalls[settingsPutCalls.length - 1].pi_auto_diagnose, false);
  await h.$("run-form").dispatchEvent({ type: "submit" });
  for (let i = 0; i < 6; i++) await Promise.resolve();
  assert.equal(runBodies.length, 3);
  assert.equal(chatCalls.length, 1, "Auto Fix disabled must NOT auto-invoke Pi on failed Run Test");

  h.app.destroy();
});

test("Pi Agent supports mid-run message steering and stop button while executing", async () => {
  const steerCalls = [];
  const abortCalls = [];
  let resolveChat;
  const chatDone = new Promise((res) => {
    resolveChat = res;
  });

  const nb = {
    id: "nb-steer",
    title: "Steer Demo",
    kind: "inference",
    runner: "custom",
    model: "org/m",
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea" }], hud: [], output_type: "text" },
    chat_history: [],
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "POST /api/notebooks/nb-steer/chat": async () => {
        await chatDone;
        return {
          status: 200,
          data: {
            updated: false,
            assistant_message: "Adjusted and stopped.",
            notebook: {
              ...nb,
              chat_history: [
                { role: "user", content: "Long task" },
                { role: "user", content: "Switch to 576p" },
                { role: "assistant", content: "Adjusted and stopped." },
              ],
            },
            chat_history: [
              { role: "user", content: "Long task" },
              { role: "user", content: "Switch to 576p" },
              { role: "assistant", content: "Adjusted and stopped." },
            ],
          },
        };
      },
      "POST /api/pi/steer": (req) => {
        steerCalls.push(req.body);
        return { status: 200, data: { ok: true, queued: true, mode: req.body.mode || "steer" } };
      },
      "POST /api/pi/abort": (req) => {
        abortCalls.push(req.body);
        return { status: 200, data: { ok: true, aborted: true } };
      },
    }),
  });

  await h.app.boot();

  // Start initial long-running chat
  h.$("chat-input").value = "Long task";
  const initialPromise = h.$("chat-form").dispatchEvent({ type: "submit" });
  for (let i = 0; i < 4; i++) await Promise.resolve();

  // While running, composer stays usable in Steer mode with Stop visible
  assert.equal(h.$("btn-chat-send").disabled, false);
  assert.equal(h.$("btn-chat-send").textContent, "Steer");
  assert.equal(h.$("btn-chat-stop").hidden, false);

  // Send a mid-run steering message
  h.$("chat-input").value = "Switch to 576p";
  await h.$("chat-form").dispatchEvent({ type: "submit" });
  assert.equal(steerCalls.length, 1);
  assert.equal(steerCalls[0].message, "Switch to 576p");
  assert.equal(steerCalls[0].notebook_id, "nb-steer");
  assert.equal(steerCalls[0].mode, "steer");
  assert.match(h.$("chat-thread").textContent, /Switch to 576p/);
  assert.match(h.$("chat-thread").textContent, /Steered/);

  // Click Stop -> sends POST /api/pi/abort
  await h.$("btn-chat-stop").click();
  assert.equal(abortCalls.length, 1);
  assert.equal(abortCalls[0].notebook_id, "nb-steer");

  // Finish initial chat -> composer resets cleanly
  resolveChat();
  await initialPromise;
  assert.equal(h.$("btn-chat-send").textContent, "Send");
  assert.equal(h.$("btn-chat-stop").hidden, true);
  assert.match(h.$("chat-thread").textContent, /Adjusted and stopped/);

  h.app.destroy();
});

test("Slice 31: Run History supports deleting individual finished runs and clearing history while protecting active runs", async () => {
  const nb = {
    id: "nb-hist",
    title: "History Model",
    kind: "inference",
    model: "org/hist",
    runner: "custom",
    recommended_gpu: "L4",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 24,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "text", notes: "" },
    chat_history: [],
  };
  const activeId = "11111111111111111111111111111111";
  const doneId1 = "22222222222222222222222222222222";
  const doneId2 = "33333333333333333333333333333333";
  const deletedSingle = [];
  const clearedCalls = [];

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/jobs": {
        status: 200,
        data: {
          active_id: activeId,
          active_ids: [activeId],
          warm_runtime: null,
          warm_runtimes: [],
          jobs: [
            { id: activeId, notebook_id: "nb-hist", status: "running", phase: "infer", logs: ["running"] },
            { id: doneId1, notebook_id: "nb-hist", status: "succeeded", phase: "return", logs: ["ok1"] },
            { id: doneId2, notebook_id: "nb-hist", status: "failed", phase: "infer", logs: ["err2"] },
          ],
        },
      },
      [`DELETE /api/jobs/${doneId1}`]: () => {
        deletedSingle.push(doneId1);
        return { status: 200, data: { deleted: true, id: doneId1 } };
      },
      "DELETE /api/jobs?notebook_id=nb-hist": (req) => {
        clearedCalls.push(req.url);
        return {
          status: 200,
          data: {
            deleted: 1,
            deleted_ids: [doneId2],
            skipped_active: 1,
            notebook_id: "nb-hist",
            drive_cleanup: { ok: true, deleted: 1, deleted_job_ids: [doneId2] },
          },
        };
      },
    }),
  });

  await h.app.boot();

  assert.equal(h.$("nb-jobs-section").hidden, false);
  assert.equal(h.$("btn-clear-jobs").hidden, false);
  // 3 job pills, only 2 finished ones have delete (×) buttons
  assert.equal(h.$("nb-jobs-list").querySelectorAll(".job-pill").length, 3);
  const delBtns = h.$("nb-jobs-list").querySelectorAll(".job-pill-del");
  assert.equal(delBtns.length, 2, "running job must not render a delete button");

  // Delete the first finished job (doneId1)
  await delBtns[0].click();
  assert.deepEqual(deletedSingle, [doneId1]);
  assert.equal(h.$("nb-jobs-list").querySelectorAll(".job-pill").length, 2);
  assert.equal(h.$("nb-jobs-list").querySelectorAll(".job-pill-del").length, 1);

  // Clear remaining finished run history for this Notebook
  await h.$("btn-clear-jobs").click();
  assert.equal(clearedCalls.length, 1);
  assert.match(clearedCalls[0], /notebook_id=nb-hist/);
  // Only the running job remains; Clear button hides because no finished runs remain
  assert.equal(h.$("nb-jobs-list").querySelectorAll(".job-pill").length, 1);
  assert.equal(h.$("nb-jobs-list").querySelectorAll(".job-pill-del").length, 0);
  assert.equal(h.$("btn-clear-jobs").hidden, true);
  assert.match(h.$("notice").textContent, /1 Google Drive output folder/);

  h.app.destroy();
});

test("Slice 32: Auto-discovered cloud GPUs appear as reusable, live Check supports per-GPU Adopt/Release, and crash-recovered GPU enables Reload", async () => {
  const nbA = {
    id: "nb-a",
    title: "Video Gen",
    kind: "inference",
    model: "org/video",
    runner: "custom",
    recommended_gpu: "A100",
    recommended_shape: "SHAPE_STANDARD",
    min_vram_gb: 40,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = 'ok'",
    ui_schema: { inputs: [], hud: [], output_type: "text", notes: "" },
    chat_history: [],
  };
  let runtimes = [
    {
      endpoint: "gpu-a100-cloud-1",
      spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
      gpu: "A100",
      notebook_id: null,
      model: null,
      state: "idle",
      always_on: true,
      keep_alive_seconds: -1,
      adopted: true,
      needs_kernel_restart: true,
    },
  ];
  const adoptCalls = [];
  const releaseCalls = [];

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbA] } },
      "GET /api/account/status": {
        status: 200,
        data: { previous: { identity_verified: true, connected: true, time: 1 }, attempt: null },
      },
      "GET /api/account": {
        status: 200,
        data: {
          connected: true,
          email: "u@example.com",
          tier: "PRO",
          specs: [
            { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" }, eligible: true },
          ],
          usage: { paid_compute_units_balance: 100.0, consumption_rate_hourly: 5.0 },
          adopted_endpoints: ["gpu-a100-cloud-1"],
        },
      },
      "GET /api/runtime": () => ({
        status: 200,
        data: { warm: runtimes[0] || null, runtimes },
      }),
      "GET /api/runtime?live=1": () => ({
        status: 200,
        data: {
          warm: runtimes[0] || null,
          runtimes,
          live_assignments: [
            { endpoint: "gpu-a100-cloud-1", accelerator: "A100", variant: "VARIANT_GPU", managed: true, state: "idle", notebook_id: null },
            { endpoint: "gpu-l4-unmanaged", accelerator: "L4", variant: "VARIANT_GPU", managed: false, state: "unmanaged", notebook_id: null },
          ],
        },
      }),
      "POST /api/runtime/adopt": (req) => {
        adoptCalls.push(req.body);
        runtimes = [
          ...runtimes,
          {
            endpoint: req.body.endpoint,
            spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
            gpu: "L4",
            notebook_id: null,
            model: null,
            state: "idle",
            always_on: true,
            keep_alive_seconds: -1,
            adopted: true,
            needs_kernel_restart: true,
          },
        ];
        return {
          status: 200,
          data: {
            warm: runtimes[0],
            runtimes,
            adopted_endpoints: [req.body.endpoint],
            live_assignments: runtimes.map((r) => ({ endpoint: r.endpoint, accelerator: r.gpu, variant: "VARIANT_GPU", managed: true, state: "idle", notebook_id: null })),
          },
        };
      },
      "POST /api/runtime/release": (req) => {
        releaseCalls.push(req.body);
        runtimes = runtimes.filter((r) => r.endpoint !== req.body.endpoint);
        return { status: 200, data: { released: true, endpoint: req.body.endpoint } };
      },
    }),
  });

  await h.app.boot();

  // Top bar shows auto-discovered unassigned A100 and notice fired
  assert.match(h.$("runtime-status").textContent, /A100/);
  assert.match(h.$("runtime-status").textContent, /Unassigned/);
  assert.match(h.$("notice").textContent, /Auto-discovered 1 live Colab GPU/);

  // GPU dropdown automatically offers the unassigned A100 under Use Existing GPU
  const specOpts = Array.from(h.$("spec").options);
  const reuseOpt = specOpts.find((o) => o.value === "REUSE:gpu-a100-cloud-1");
  assert.ok(reuseOpt, "unassigned cloud GPU must appear in GPU dropdown");
  assert.match(reuseOpt.textContent, /Unassigned Colab GPU/);

  // Clicking Check shows per-GPU Adopt (for unmanaged) & Release buttons
  await h.$("runtime-live").click();
  const adoptBtns = h.$("runtime-live-list").querySelectorAll(".live-rt-adopt");
  assert.equal(adoptBtns.length, 1);
  await adoptBtns[0].click();
  assert.equal(adoptCalls.length, 1);
  assert.equal(adoptCalls[0].endpoint, "gpu-l4-unmanaged");

  // Click per-GPU Release on the first managed runtime
  const relBtns = h.$("runtime-live-list").querySelectorAll(".live-rt-release");
  assert.ok(relBtns.length >= 1);
  await relBtns[0].click();
  assert.equal(releaseCalls.length, 1);
  assert.equal(releaseCalls[0].endpoint, "gpu-a100-cloud-1");

  // Crash-recovered GPU bound to nbA shows GPU Preserved + enabled Reload Service
  runtimes = [
    {
      endpoint: "gpu-a100-rec",
      spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" },
      gpu: "A100",
      notebook_id: "nb-a",
      model: null,
      state: "idle",
      always_on: true,
      keep_alive_seconds: -1,
      recovered: true,
      needs_kernel_restart: true,
    },
  ];
  await h.$("runtime-live").click();
  assert.match(h.$("service-status").textContent, /GPU Preserved/);
  assert.equal(h.$("btn-start-service").disabled, false);
  assert.equal(h.$("btn-start-service").textContent, "Reload Service");

  // Regression: detectJobRunIssues must read job.result.artifacts so valid media runs never false-trigger Auto Fix
  const panelMod = loadPanelModule();
  assert.equal(
    panelMod.detectJobRunIssues(
      {
        status: "succeeded",
        load_only: false,
        result: { artifacts: [{ name: "out.png", kind: "image", mime: "image/png" }] },
        logs: ["[ok] done"],
      },
      { ui_schema: { output_type: "image" } }
    ),
    null
  );

  h.app.destroy();
});

test("Slice 33: Drive Weight Cache defaults to unchecked while Save Outputs to Drive defaults to checked and saves via Settings", async () => {
  const savedSettings = [];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/settings": {
        status: 200,
        data: {
          default_gpu: "L4",
          default_shape: "SHAPE_STANDARD",
          keep_alive_seconds: -1,
          use_drive_cache: false,
          save_outputs_to_drive: true,
          drive_cache_dir: "/content/drive/MyDrive/colab-inference-cache",
          ui_locale: "en",
          has_hf_token: false,
        },
      },
      "PUT /api/settings": (req) => {
        savedSettings.push(req.body);
        return { status: 200, data: { settings: req.body, drive_sync: { ok: true } } };
      },
    }),
  });

  await h.app.boot();
  assert.equal(h.$("setting-default-gpu"), null, "redundant Default GPU setting should be removed");
  assert.equal(h.$("use-drive-cache").checked, false, "Drive Weight Cache must default to unchecked");
  assert.equal(h.$("setting-use-drive-cache").checked, false);
  assert.equal(h.$("setting-save-outputs-to-drive").checked, true, "Sync Run History Outputs must default to checked");

  // CSS protects checkboxes inside inline bars from being squashed to 0px
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  assert.doesNotMatch(css, /\.inline-bar\s+input\s*\{/);
  assert.match(css, /\.check-inline\s+input\[type="checkbox"\]\s*\{[^}]*flex:\s*0\s+0\s+auto/s);

  // Toggling Sync Run History Outputs in Settings immediately syncs to Drive via PUT /api/settings
  h.$("setting-save-outputs-to-drive").checked = false;
  await h.$("setting-save-outputs-to-drive").dispatchEvent({ type: "change" });
  assert.ok(savedSettings.some((p) => p.save_outputs_to_drive === false));

  // Toggle both in Settings and submit
  savedSettings.length = 0;
  h.$("setting-use-drive-cache").checked = true;
  h.$("setting-save-outputs-to-drive").checked = false;
  await h.$("settings-form").dispatchEvent({ type: "submit" });
  assert.equal(savedSettings.length, 1);
  assert.equal(savedSettings[0].use_drive_cache, true);
  assert.equal(savedSettings[0].save_outputs_to_drive, false);

  h.app.destroy();
});

test("Slice 34: Dynamic image/file inputs support clipboard paste, Paste button, drag-and-drop, and smart workspace paste routing", async () => {
  const nb = {
    id: "nb-i2v",
    title: "Image to Video",
    kind: "inference",
    model: "org/ltx-i2v",
    runner: "custom",
    recommended_gpu: "AUTO",
    ui_schema: {
      inputs: [
        { name: "prompt", label: "Prompt", type: "textarea", default: "a cinematic shot" },
        { name: "first_frame", label: "First Frame", type: "image" },
        { name: "last_frame", label: "Last Frame", type: "image" },
        { name: "audio_ref", label: "Audio Prompt", type: "audio" },
        { name: "extra_files", label: "Attachments", type: "file", multiple: true },
      ],
      hud: [],
      output_type: "video",
    },
    chat_history: [],
  };

  const runBodies = [];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "POST /api/notebooks/nb-i2v/run": (req) => {
        runBodies.push(req.body);
        return {
          status: 200,
          data: { id: "job-paste-1", notebook_id: "nb-i2v", status: "succeeded", logs: ["ok"], result: { artifacts: [] } },
        };
      },
    }),
  });

  await h.app.boot();

  const zones = h.$("dynamic-inputs").querySelectorAll(".file-drop-zone");
  assert.equal(zones.length, 4, "expected 4 interactive file drop zones");
  const firstZone = zones[0];
  const lastZone = zones[1];
  const audioZone = zones[2];
  const extraZone = zones[3];

  const makeFakeFile = (name, type, bytes) => ({
    name,
    type,
    size: bytes.length,
    async arrayBuffer() {
      return new Uint8Array(bytes).buffer;
    },
  });

  const pngBytesA = [137, 80, 78, 71, 13, 10, 26, 10, 1];
  const pngBytesB = [137, 80, 78, 71, 13, 10, 26, 10, 2];
  const wavBytes = [82, 73, 70, 70, 36, 0, 0, 0];
  const txtBytes = Array.from(new TextEncoder().encode("notes"));

  // 1. Workspace-level paste while focused on Prompt textarea routes a screenshot (via clipboardData.items) into first empty image field
  const promptEl = h.$("dyn-prompt");
  assert.ok(promptEl, "prompt textarea should exist");
  let ev1Prevented = false;
  await h.document.dispatchEvent({
    type: "paste",
    target: promptEl,
    defaultPrevented: false,
    preventDefault() {
      ev1Prevented = true;
      this.defaultPrevented = true;
    },
    clipboardData: {
      files: [],
      items: [
        { kind: "string", type: "text/html" },
        {
          kind: "file",
          type: "image/png",
          getAsFile: () => makeFakeFile("image.png", "image/png", pngBytesA),
        },
      ],
    },
  });
  assert.equal(ev1Prevented, true, "pasting an image from prompt must preventDefault");
  const firstThumbs = firstZone.parentNode.querySelectorAll("img.file-thumb");
  assert.equal(firstThumbs.length, 1, "First Frame should render image thumbnail preview");
  assert.match(firstThumbs[0].src, /^data:image\/png;base64,/);

  // 2. Second workspace-level paste of another screenshot named "image.png" routes to next empty image field (Last Frame) with collision-free filename
  let ev2Prevented = false;
  await h.document.dispatchEvent({
    type: "paste",
    target: promptEl,
    defaultPrevented: false,
    preventDefault() {
      ev2Prevented = true;
      this.defaultPrevented = true;
    },
    clipboardData: {
      files: [makeFakeFile("image.png", "image/png", pngBytesB)],
    },
  });
  assert.equal(ev2Prevented, true);
  const lastThumbs = lastZone.parentNode.querySelectorAll("img.file-thumb");
  assert.equal(lastThumbs.length, 1, "Last Frame should receive the second pasted screenshot");
  const firstHintText = firstZone.querySelector(".file-picker-hint").textContent;
  const lastHintText = lastZone.querySelector(".file-picker-hint").textContent;
  assert.notEqual(firstHintText, lastHintText, "duplicate clipboard image.png across fields must get distinct filenames");

  // 3. Plain text paste into Prompt is NOT intercepted
  let textPrevented = false;
  await h.document.dispatchEvent({
    type: "paste",
    target: promptEl,
    defaultPrevented: false,
    preventDefault() {
      textPrevented = true;
      this.defaultPrevented = true;
    },
    clipboardData: { files: [], items: [{ kind: "string", type: "text/plain" }] },
  });
  assert.equal(textPrevented, false, "plain text paste must never be hijacked");

  // 4. Pasting audio routes specifically to Audio Prompt field (higher specificity than catch-all Attachments)
  let evAudioPrevented = false;
  await h.document.dispatchEvent({
    type: "paste",
    target: promptEl,
    defaultPrevented: false,
    preventDefault() {
      evAudioPrevented = true;
      this.defaultPrevented = true;
    },
    clipboardData: {
      files: [makeFakeFile("voice.wav", "audio/wav", wavBytes)],
    },
  });
  assert.equal(evAudioPrevented, true);
  assert.equal(audioZone.querySelector(".file-picker-hint").textContent, "voice.wav");

  // 5. Drag-and-drop onto a specific file field attaches to that field
  await extraZone.parentNode.dispatchEvent({
    type: "drop",
    dataTransfer: {
      files: [makeFakeFile("guide.txt", "text/plain", txtBytes)],
    },
  });
  assert.equal(extraZone.querySelector(".file-picker-hint").textContent, "guide.txt");

  // 6. Clicking the Paste button reads from navigator.clipboard.read() and replaces the targeted field
  h.env.navigator.clipboard.read = async () => [
    {
      types: ["text/html", "image/webp"],
      async getType(mime) {
        assert.equal(mime, "image/webp");
        return {
          type: "image/webp",
          size: 4,
          async arrayBuffer() {
            return new Uint8Array([82, 73, 70, 70]).buffer;
          },
        };
      },
    },
  ];
  const pasteBtnFirst = firstZone.querySelector(".file-paste-btn");
  assert.ok(pasteBtnFirst, "each file field should expose a Paste button");
  await pasteBtnFirst.click();
  assert.match(firstZone.querySelector(".file-picker-hint").textContent, /^pasted-image-\d+\.webp$/);

  // 7. Pasting inside #chat-input still routes ONLY to Pi Chat, NOT into Notebook form
  await h.$("chat-input").dispatchEvent({
    type: "paste",
    clipboardData: { files: [makeFakeFile("chat-only.png", "image/png", pngBytesA)] },
  });
  assert.equal(h.$("chat-attachments").hidden, false);
  let chatDocPrevented = false;
  await h.document.dispatchEvent({
    type: "paste",
    target: h.$("chat-input"),
    defaultPrevented: false,
    preventDefault() {
      chatDocPrevented = true;
      this.defaultPrevented = true;
    },
    clipboardData: { files: [makeFakeFile("chat-ignored.png", "image/png", pngBytesA)] },
  });
  assert.equal(chatDocPrevented, false, "workbench document paste must ignore events inside #chat-form");

  // 8. Submitting Run Test includes all pasted & dropped files in POST /api/notebooks/nb-i2v/run
  await h.$("run-form").dispatchEvent({ type: "submit" });
  assert.equal(runBodies.length, 1);
  assert.equal(runBodies[0].files.length, 4, "expected 4 uploaded files from paste/drop");
  const uploadedMimes = runBodies[0].files.map((f) => f.mime);
  assert.deepEqual(uploadedMimes, ["image/webp", "image/png", "audio/wav", "text/plain"]);
  const uploadedNames = new Set(runBodies[0].files.map((f) => f.name));
  assert.equal(uploadedNames.size, 4, "all uploaded filenames must be unique");

  // 9. destroy() removes the document paste listener cleanly
  h.app.destroy();
  let afterDestroyPrevented = false;
  await h.document.dispatchEvent({
    type: "paste",
    target: promptEl,
    defaultPrevented: false,
    preventDefault() {
      afterDestroyPrevented = true;
      this.defaultPrevented = true;
    },
    clipboardData: { files: [makeFakeFile("after.png", "image/png", pngBytesA)] },
  });
  assert.equal(afterDestroyPrevented, false, "document paste listener must be removed on destroy()");
});

test("Slice 35: Refreshing the page re-attaches to an in-progress backend Pi Agent session and reloads updated chat on completion", async () => {
  const nbBase = {
    id: "nb-mm",
    title: "MiniMax-H3 Turbo",
    kind: "inference",
    model: "lightx2v/Minimax-H3-Turbo-Fusion",
    runner: "custom",
    recommended_gpu: "AUTO",
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea" }], hud: [], output_type: "video" },
    chat_history: [{ role: "user", content: "Fix this run error" }],
  };
  let nbCurrent = { ...nbBase };
  let activityState = {
    running: true,
    can_steer: true,
    notebook_id: "nb-mm",
    target_id: "nb-mm",
    label: "Processing: Fix this run error",
    events: [
      { kind: "status", text: "Connected to deepseek/deepseek-flash", time: "05:44:16" },
      { kind: "tool_start", text: "Calling probe_warm_runtime: nb-mm", time: "05:44:28" },
    ],
    partial_text: "Checking pipeline kwargs…",
    error: null,
  };
  const steerCalls = [];

  const h = createStudioHarness({
    local: { panelActiveNotebookId: "nb-mm" },
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: [nbCurrent] } }),
      "GET /api/pi/activity": () => ({ status: 200, data: activityState }),
      "POST /api/pi/steer": (req) => {
        steerCalls.push(req.body);
        return { status: 200, data: { ok: true, steered: true } };
      },
    }),
  });

  // Simulate page refresh / cold boot while Pi is already running on the backend
  await h.app.boot();

  assert.equal(h.$("chat-loading").hidden, false, "Pi working banner must restore on refresh");
  assert.equal(h.$("btn-chat-stop").hidden, false, "Stop button must restore on refresh");
  assert.equal(h.$("btn-chat-send").textContent, "Steer", "Mid-run steering must remain available after refresh");
  assert.match(h.$("chat-thread").textContent, /probe_warm_runtime/, "Live Log events must render immediately after refresh");
  assert.match(h.$("chat-thread").textContent, /Checking pipeline kwargs/, "Partial stream text must render after refresh");
  assert.match(h.$("nb-list").textContent, /Pi Running/, "Sidebar card should mark active Pi session");

  // User can steer the re-attached session right after refresh
  h.$("chat-input").value = "Also keep audio enabled";
  await h.$("chat-form").dispatchEvent({ type: "submit" });
  assert.equal(steerCalls.length, 1);
  assert.equal(steerCalls[0].message, "Also keep audio enabled");

  // Backend Pi session finishes -> next poll detects running=false, refreshes notebooks, shows assistant reply, clears busy state
  nbCurrent = {
    ...nbBase,
    chat_history: [
      { role: "user", content: "Fix this run error" },
      { role: "assistant", content: "Updated MiniMax-H3 script and verified.", updated_notebook: true },
    ],
  };
  activityState = {
    ...activityState,
    running: false,
    can_steer: false,
    partial_text: "",
    events: [...activityState.events, { kind: "tool_end", text: "update_notebook done", time: "05:46:10" }],
  };

  // Trigger scheduled 400ms piActivityTimer
  const piTimer = [...h.timers.values()].find((t) => t.ms === 400);
  assert.ok(piTimer, "expected 400ms Pi activity poll timer while re-attached");
  h.timers.delete(piTimer.id);
  await piTimer.fn();

  assert.equal(h.$("chat-loading").hidden, true, "Pi working banner should clear once backend finishes");
  assert.equal(h.$("btn-chat-stop").hidden, true);
  assert.equal(h.$("btn-chat-send").textContent, "Send");
  assert.match(h.$("chat-thread").textContent, /Updated MiniMax-H3 script and verified\./);
  assert.doesNotMatch(h.$("nb-list").textContent, /Pi Running/);

  h.app.destroy();
});

test("Slice 36: Interactive preview_html with getUserMedia renders immediately with 0 jobs via cross-origin localhost sandbox and Open in Tab", async () => {
  const nbCam = {
    id: "nb-cam",
    title: "Gesture Cam",
    kind: "inference",
    model: "prithivMLmods/Hand-Gesture-19",
    runner: "custom",
    recommended_gpu: "T4",
    ui_schema: {
      inputs: [{ name: "image", label: "Photo", type: "image" }],
      hud: [],
      output_type: "mixed",
      preview_html:
        "<!doctype html><html><body><button id='start'>Start Camera</button><script>navigator.mediaDevices.getUserMedia({video:true});</script></body></html>",
    },
    chat_history: [],
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbCam] } },
      "GET /api/jobs": { status: 200, data: { jobs: [] } },
    }),
  });

  await h.app.boot();

  // 1. Even with ZERO jobs run, Interactive Preview renders immediately!
  const frames = h.$("job-output-slot").querySelectorAll("iframe.preview-frame");
  assert.equal(frames.length, 1, "camera preview_html must render immediately before any GPU job runs");
  assert.match(
    frames[0].src,
    /^http:\/\/localhost:8870\/preview-sandbox#pf-\d+$/,
    "media-device preview must use cross-origin localhost Secure Context"
  );
  assert.equal(frames[0].getAttribute("sandbox"), null, "cross-origin camera iframe must not impose opaque null origin");
  assert.match(frames[0].getAttribute("allow") || "", /camera \*/);

  // 2. Open in Tab button opens standalone preview tab on cross-origin localhost
  const openBtn = h.$("job-output-slot").querySelector(".btn-preview-open-tab");
  assert.ok(openBtn, "Interactive Preview header should expose Open in Tab button");
  await openBtn.click();
  assert.equal(h.openedTabs.length, 1);
  assert.match(h.openedTabs[0].url, /^http:\/\/localhost:8870\/preview-sandbox#pf-\d+$/);

  h.app.destroy();
});

test("Slice 37: Pi Model Settings displays normal context_window/max_tokens defaults, saves custom limits, resets to default, and supports custom provider limits", async () => {
  const configCalls = [];
  let catalogState = {
    sdk_version: "1.8.0",
    settings: {
      defaultProvider: "deepseek",
      defaultModel: "deepseek-flash",
      defaultThinkingLevel: "medium",
      chatTimeoutSeconds: 0,
    },
    thinking_levels: ["off", "minimal", "low", "medium", "high", "xhigh"],
    apis: ["openai-completions", "openai-responses", "anthropic-messages", "google-generative-ai"],
    configured_providers: ["deepseek"],
    providers: [
      {
        id: "deepseek",
        name: "DeepSeek",
        configured: true,
        has_stored_key: true,
        is_custom: false,
        models: [
          {
            id: "deepseek-flash",
            name: "DeepSeek Flash",
            reasoning: true,
            context_window: 1000000,
            max_tokens: 384000,
            default_context_window: 1000000,
            default_max_tokens: 384000,
            has_override: false,
          },
          {
            id: "deepseek-v4-pro",
            name: "DeepSeek V4 Pro",
            reasoning: true,
            context_window: 512000,
            max_tokens: 128000,
            default_context_window: 512000,
            default_max_tokens: 128000,
            has_override: false,
          },
        ],
      },
    ],
    custom_providers: {},
    models_error: null,
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/pi/catalog": () => ({ status: 200, data: catalogState }),
      "PUT /api/pi/config": ({ body }) => {
        configCalls.push(body);
        if (body.default_provider) catalogState.settings.defaultProvider = body.default_provider;
        if (body.default_model) catalogState.settings.defaultModel = body.default_model;
        if (body.default_provider === "deepseek") {
          const prov = catalogState.providers.find((p) => p.id === "deepseek");
          const mod = prov.models.find((m) => m.id === (body.default_model || "deepseek-flash"));
          if (mod) {
            if ("context_window" in body) {
              mod.context_window = body.context_window === null ? mod.default_context_window : body.context_window;
            }
            if ("max_tokens" in body) {
              mod.max_tokens = body.max_tokens === null ? mod.default_max_tokens : body.max_tokens;
            }
            mod.has_override =
              mod.context_window !== mod.default_context_window || mod.max_tokens !== mod.default_max_tokens;
          }
        }
        return { status: 200, data: { ok: true, catalog: catalogState } };
      },
    }),
  });

  await h.app.boot();
  await h.$("btn-pi-config").click();

  // 1. Populates selected model's normal defaults automatically
  assert.equal(h.$("pi-context-window").value, "1000000");
  assert.equal(h.$("pi-max-tokens").value, "384000");
  assert.equal(h.$("pi-limits-meta").hidden, false);
  assert.equal(h.$("btn-pi-reset-limits").hidden, true);

  // 2. Switching model updates context & output inputs automatically
  h.$("pi-model").value = "deepseek-v4-pro";
  await h.$("pi-model").dispatchEvent({ type: "change" });
  assert.equal(h.$("pi-context-window").value, "512000");
  assert.equal(h.$("pi-max-tokens").value, "128000");

  // 3. Rejects max_tokens > context_window client-side
  h.$("pi-context-window").value = "65536";
  h.$("pi-max-tokens").value = "131072";
  await h.$("pi-config-form").dispatchEvent({ type: "submit" });
  assert.equal(configCalls.length, 0);

  // 4. Saves custom context_window & max_tokens
  h.$("pi-context-window").value = "256000";
  h.$("pi-max-tokens").value = "65536";
  await h.$("pi-config-form").dispatchEvent({ type: "submit" });
  assert.equal(configCalls.length, 1);
  assert.equal(configCalls[0].context_window, 256000);
  assert.equal(configCalls[0].max_tokens, 65536);
  assert.equal(h.$("btn-pi-reset-limits").hidden, false, "Reset Default button should show for customized model");

  // 5. Clicking Reset Default sends null overrides and restores normal defaults
  await h.$("btn-pi-reset-limits").click();
  assert.equal(configCalls.length, 2);
  assert.equal(configCalls[1].context_window, null);
  assert.equal(configCalls[1].max_tokens, null);
  assert.equal(h.$("pi-context-window").value, "512000");
  assert.equal(h.$("pi-max-tokens").value, "128000");

  // 6. Custom provider form forwards custom contextWindow & maxTokens
  h.$("pi-custom-id").value = "my-vllm";
  h.$("pi-custom-base-url").value = "http://127.0.0.1:8000/v1";
  h.$("pi-custom-models").value = "qwen3-coder";
  h.$("pi-custom-context-window").value = "262144";
  h.$("pi-custom-max-tokens").value = "65536";
  await h.$("pi-custom-form").dispatchEvent({ type: "submit" });
  assert.equal(configCalls.length, 3);
  assert.equal(configCalls[2].custom_provider.models[0].contextWindow, 262144);
  assert.equal(configCalls[2].custom_provider.models[0].maxTokens, 65536);

  h.app.destroy();
});

test("Slice 38: Notebooks list CSS enforces un-squished vertical scroll, skips redundant DOM rebuilds during polling, preserves scrollTop, and keeps GPU badge compact", async () => {
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  assert.match(css, /\.nb-list\s*\{[^}]*grid-auto-rows:\s*max-content;/s, ".nb-list rows must be max-content so cards never compress instead of scrolling");
  const liRule = css.match(/\.nb-list\s*>\s*li\s*\{[^}]*\}/s);
  assert.ok(liRule, ".nb-list > li rule should exist");
  assert.doesNotMatch(liRule[0], /overflow\s*:\s*hidden/, ".nb-list > li must not set overflow: hidden (zeros grid min-height: auto)");

  const nbListData = [
    { id: "nb-1", title: "PCB Thermal & EMI", kind: "custom", runner: "custom", model: "Qwen/Qwen2.5-7B-Instruct", recommended_gpu: "AUTO" },
    { id: "nb-2", title: "Gesture Cam", kind: "inference", runner: "custom", model: "prithivMLmods/Hand-Gesture-19", recommended_gpu: "G4" },
  ];
  let rtData = {
    runtimes: [
      {
        endpoint: "gpu-g4-1",
        notebook_id: "nb-1",
        gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        spec: { accelerator: "G4", shape: "SHAPE_STANDARD" },
        state: "idle",
      },
    ],
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": () => ({ status: 200, data: { notebooks: nbListData } }),
      "GET /api/runtime": () => ({ status: 200, data: rtData }),
      "GET /api/runtime?live=1": () => ({ status: 200, data: rtData }),
    }),
  });

  await h.app.boot();

  const listEl = h.$("nb-list");
  const firstLiBefore = listEl.children[0];
  assert.ok(firstLiBefore, "sidebar should render notebook items");

  // 1. Compact GPU badge shows G4 Online (not full 40-char NVIDIA RTX PRO 6000... string that crushes title)
  const badge = firstLiBefore.querySelector(".tag-live");
  assert.ok(badge);
  assert.equal(badge.textContent, "G4 Online");
  assert.match(badge.title || "", /RTX PRO 6000/);

  // 2. Unchanged runtime refresh preserves exact DOM nodes and scrollTop
  listEl.scrollTop = 240;
  await h.$("runtime-live").click();
  assert.equal(listEl.children[0], firstLiBefore, "unchanged poll must not destroy #nb-list DOM nodes");
  assert.equal(listEl.scrollTop, 240, "scrollTop must remain untouched");

  // 3. When badge state actually changes, scrollTop is still preserved across re-render
  rtData = {
    runtimes: [
      {
        endpoint: "gpu-g4-1",
        notebook_id: "nb-1",
        gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        spec: { accelerator: "G4", shape: "SHAPE_STANDARD" },
        state: "busy",
      },
    ],
  };
  await h.$("runtime-live").click();
  assert.equal(listEl.children[0].querySelector(".tag-busy").textContent, "G4 Running");
  assert.equal(listEl.scrollTop, 240, "scrollTop must be restored when #nb-list updates");

  h.app.destroy();
});

test("Slice 39: Universal Interactive Preview host bridge supports window.colabStudio.run/cancel/status, preserves iframe across runs, and enforces strict Notebook scoping", async () => {
  const sandboxHtml = fs.readFileSync(path.join(ROOT, "web", "preview-sandbox.html"), "utf8");
  assert.match(sandboxHtml, /window\.colabStudio\s*=/, "preview-sandbox must expose window.colabStudio SDK");
  assert.match(sandboxHtml, /colab-preview:stage-api-run/, "preview-sandbox must bridge API run requests");
  assert.match(sandboxHtml, /matchLocalApi/, "preview-sandbox must transparently bridge local Notebook run fetch()");

  const nbGallery = {
    id: "nb-gallery",
    title: "Qwen Gallery",
    kind: "inference",
    model: "Qwen/Qwen-Image",
    runner: "custom",
    recommended_gpu: "G4",
    ui_schema: {
      inputs: [{ name: "prompt", label: "Prompt", type: "text" }],
      hud: [],
      output_type: "mixed",
      preview_html: "<!doctype html><html><body><div id='gallery'>Gallery App</div></body></html>",
    },
    chat_history: [],
  };

  const runCalls = [];
  const cancelCalls = [];
  let jobSeq = 0;
  const jobsById = {
    "job-other-nb": { id: "job-other-nb", notebook_id: "nb-other", status: "running" },
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbGallery] } },
      "GET /api/runtime": {
        status: 200,
        data: {
          runtimes: [
            {
              endpoint: "gpu-g4-live",
              notebook_id: "nb-gallery",
              gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
              spec: { accelerator: "G4", shape: "SHAPE_STANDARD" },
              state: "idle",
            },
          ],
        },
      },
      "POST /api/notebooks/nb-gallery/run": ({ body }) => {
        runCalls.push(body);
        const jid = `job-prev-${++jobSeq}`;
        const job = {
          id: jid,
          notebook_id: "nb-gallery",
          status: "succeeded",
          result: {
            text: `round ${jobSeq}`,
            value: { round: jobSeq, mode: body?.values?.mode || "comic" },
            artifacts: [],
          },
          hud: { round: jobSeq },
        };
        jobsById[jid] = job;
        return { status: 200, data: job };
      },
      "POST /api/notebooks/nb-other/run": () => {
        runCalls.push({ forbidden: true });
        return { status: 200, data: { id: "should-not-run" } };
      },
      "GET /api/jobs/job-other-nb": () => ({ status: 200, data: jobsById["job-other-nb"] }),
      "POST /api/jobs/job-other-nb/cancel": () => {
        cancelCalls.push("job-other-nb");
        return { status: 200, data: { id: "job-other-nb", status: "cancelling" } };
      },
    }),
  });

  await h.app.boot();

  const iframeBefore = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.ok(iframeBefore, "preview iframe must mount immediately");
  const frameId = iframeBefore.src.split("#")[1];
  assert.ok(frameId);

  const posted = [];
  iframeBefore.contentWindow = {
    postMessage(msg) {
      posted.push(msg);
    },
  };

  // Mark preview ready
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframeBefore.contentWindow,
    data: { type: "colab-preview:ready", frameId },
  });

  // 1. Safe status query returns scoped warm GPU info with zero secrets
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframeBefore.contentWindow,
    data: { type: "colab-preview:api-status", frameId, reqId: "req-status" },
  });
  await new Promise((r) => setTimeout(r, 10));
  const statusReply = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "req-status");
  assert.ok(statusReply && statusReply.ok);
  assert.equal(statusReply.data.notebook_id, "nb-gallery");
  assert.equal(statusReply.data.service_ready, true);
  assert.equal(statusReply.data.gpu, "G4");

  // 2. Scoped API run strips privileged/runtime fields and reuses warm GPU without reloading iframe
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframeBefore.contentWindow,
    data: {
      type: "colab-preview:api-run",
      frameId,
      reqId: "req-run-1",
      wait: true,
      payload: {
        values: { mode: "comic", prompt: "panel 1" },
        keep_alive_seconds: 0,
        hf_token: "hf_injected",
        load_code: "evil()",
        reuse_endpoint: "gpu-hijack",
      },
    },
  });
  await new Promise((r) => setTimeout(r, 20));

  assert.equal(runCalls.length, 1);
  assert.deepEqual(runCalls[0].values, { mode: "comic", prompt: "panel 1" });
  assert.equal(runCalls[0].keep_alive_seconds, undefined, "privileged runtime fields must be stripped");
  assert.equal(runCalls[0].hf_token, undefined);
  assert.equal(runCalls[0].load_code, undefined);
  assert.equal(runCalls[0].reuse_endpoint, undefined);

  const runReply1 = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "req-run-1");
  assert.ok(runReply1 && runReply1.ok, "bridge must reply with hydrated job result");
  assert.equal(runReply1.data.value.round, 1);

  // Iframe MUST be the exact same DOM node (never detached/reloaded!) and receive colab-preview:update
  const iframeAfter = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.equal(iframeAfter, iframeBefore, "Interactive Preview iframe must stay mounted across consecutive runs");
  assert.ok(
    posted.some((m) => m.type === "colab-preview:update" && m.payload?.job_id === "job-prev-1"),
    "existing iframe must receive incremental colab-preview:update"
  );

  // 3. Cross-notebook run / job inspect / cancel are strictly denied (403)
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframeBefore.contentWindow,
    data: {
      type: "colab-preview:api-run",
      frameId,
      reqId: "req-cross-run",
      requestedNotebookId: "nb-other",
      payload: { values: { prompt: "hi" } },
    },
  });
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframeBefore.contentWindow,
    data: { type: "colab-preview:api-job", frameId, reqId: "req-cross-job", jobId: "job-other-nb" },
  });
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframeBefore.contentWindow,
    data: { type: "colab-preview:api-cancel", frameId, reqId: "req-cross-cancel", jobId: "job-other-nb" },
  });
  await new Promise((r) => setTimeout(r, 20));

  for (const rid of ["req-cross-run", "req-cross-job", "req-cross-cancel"]) {
    const rep = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === rid);
    assert.ok(rep, `expected reply for ${rid}`);
    assert.equal(rep.ok, false);
    assert.equal(rep.status, 403);
    assert.equal(rep.code, "preview_scope_denied");
  }
  assert.equal(runCalls.length, 1, "cross-notebook run must never hit backend");
  assert.equal(cancelCalls.length, 0, "cross-notebook cancel must never hit backend");

  h.app.destroy();
});

test("Slice 40: window.colabStudio.interact appends to the current job in place, supports artifact_refs and mutate_job:false, and follows Run History job switching", async () => {
  const sandboxHtml = fs.readFileSync(path.join(ROOT, "web", "preview-sandbox.html"), "utf8");
  assert.match(sandboxHtml, /colab-preview:stage-api-interact/, "preview-sandbox must expose interact() bridge");

  const nbAlbum = {
    id: "nb-album",
    title: "Qwen Album Studio",
    kind: "inference",
    model: "Qwen/Qwen-Image",
    runner: "custom",
    recommended_gpu: "G4",
    ui_schema: {
      inputs: [{ name: "reference", label: "Ref", type: "image" }],
      hud: [],
      output_type: "mixed",
      preview_html: "<!doctype html><html><body><div id='app'>Album</div></body></html>",
    },
    chat_history: [],
  };

  const interactCalls = [];
  const jobA = {
    id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    notebook_id: "nb-album",
    status: "succeeded",
    result: { text: "Album A", value: { items: [] }, artifacts: [] },
    hud: {},
  };
  const jobB = {
    id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    notebook_id: "nb-album",
    status: "succeeded",
    result: { text: "Album B", value: { items: [] }, artifacts: [] },
    hud: {},
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbAlbum] } },
      "GET /api/jobs": { status: 200, data: { jobs: [jobA, jobB] } },
      "GET /api/runtime": {
        status: 200,
        data: {
          runtimes: [
            {
              endpoint: "gpu-g4-1",
              notebook_id: "nb-album",
              gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
              spec: { accelerator: "G4", shape: "SHAPE_STANDARD" },
              state: "idle",
            },
          ],
        },
      },
      [`POST /api/jobs/${jobA.id}/interact`]: ({ body }) => {
        interactCalls.push({ jobId: jobA.id, body });
        if (body.mutate_job === false) {
          return {
            status: 200,
            data: {
              ok: true,
              job_id: jobA.id,
              mutated: false,
              job: jobA,
              step_result: { text: "polished", value: { polished: "sunset swimsuit portrait" }, artifacts: [] },
            },
          };
        }
        jobA.result = {
          text: "Generated #1",
          value: { items: [{ id: 1, file: "img_0001.jpg" }] },
          artifacts: [],
        };
        return {
          status: 200,
          data: {
            ok: true,
            job_id: jobA.id,
            mutated: true,
            job: jobA,
            step_result: jobA.result,
          },
        };
      },
    }),
  });

  await h.app.boot();
  const iframe = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.ok(iframe);
  const frameId = iframe.src.split("#")[1];
  const posted = [];
  iframe.contentWindow = { postMessage(m) { posted.push(m); } };
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: { type: "colab-preview:ready", frameId },
  });

  // 1. Mutating interact appends to current jobA with artifact_refs
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-interact",
      frameId,
      reqId: "int-1",
      mutate_job: true,
      artifact_refs: ["ref_baseline.jpg"],
      payload: { values: { action: "generate", prompt: "swimsuit" } },
    },
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(interactCalls.length, 1);
  assert.equal(interactCalls[0].jobId, jobA.id);
  assert.deepEqual(interactCalls[0].body.artifact_refs, ["ref_baseline.jpg"]);
  assert.equal(interactCalls[0].body.mutate_job, true);
  const rep1 = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "int-1");
  assert.ok(rep1 && rep1.ok);
  assert.equal(rep1.data.value.items[0].file, "img_0001.jpg");

  // 2. Non-mutating interact (AI polish) returns step_result without overwriting album
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-interact",
      frameId,
      reqId: "int-2",
      mutate_job: false,
      payload: { values: { action: "polish", prompt: "beach" } },
    },
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(interactCalls.length, 2);
  assert.equal(interactCalls[1].body.mutate_job, false);
  const rep2 = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "int-2");
  assert.ok(rep2 && rep2.ok);
  assert.equal(rep2.data.mutated, false);
  assert.equal(rep2.data.value.polished, "sunset swimsuit portrait");

  h.app.destroy();
});

test("Slice 41: ui_schema.hide_default_output hides redundant default Output/Artifacts only when preview_html is active", async () => {
  const nbHidden = {
    id: "nb-hide-out",
    title: "Self-Contained Studio",
    model: "org/studio",
    runner: "custom",
    recommended_gpu: "G4",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "image",
      preview_html: "<div id='app'></div><script>window.onColabRender=()=>{}</script>",
      hide_default_output: true,
    },
  };
  const nbNormal = {
    id: "nb-normal-out",
    title: "Normal Preview NB",
    model: "org/normal",
    runner: "custom",
    recommended_gpu: "L4",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "image",
      preview_html: "<div id='app'></div><script>window.onColabRender=()=>{}</script>",
    },
  };
  const jobHidden = {
    id: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    notebook_id: "nb-hide-out",
    status: "succeeded",
    created_at: "2026-12-15T10:00:00Z",
    result: {
      text: '{"items":[{"id":1}]}',
      value: { items: [{ id: 1 }] },
      artifacts: [{ name: "img_0001.jpg", mime: "image/jpeg", kind: "image", size: 12, url: "/api/jobs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/artifacts/img_0001.jpg" }],
    },
  };
  const jobNormal = {
    id: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    notebook_id: "nb-normal-out",
    status: "succeeded",
    created_at: "2026-12-15T10:00:00Z",
    result: {
      text: '{"ok":true}',
      value: { ok: true },
      artifacts: [{ name: "out.jpg", mime: "image/jpeg", kind: "image", size: 12, url: "/api/jobs/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/artifacts/out.jpg" }],
    },
  };

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbHidden, nbNormal] } },
      "GET /api/jobs": { status: 200, data: { jobs: [jobHidden, jobNormal], active_id: null, warm_runtimes: [] } },
      "GET /api/jobs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/artifacts/img_0001.jpg": { status: 200, data: "jpg" },
      "GET /api/jobs/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb/artifacts/out.jpg": { status: 200, data: "jpg" },
    }),
  });
  await h.app.boot();

  // 1. Notebook with hide_default_output=true renders Interactive Preview but hides redundant Output/Artifacts slot
  const outSlot = h.$("job-output-slot");
  assert.ok(outSlot.querySelector("iframe.preview-frame"), "Interactive Preview iframe must stay visible");
  const resSlot1 = outSlot.querySelector(".job-results-slot");
  assert.ok(resSlot1 && resSlot1.hidden === true, "Default results slot must be hidden when hide_default_output=true");
  assert.equal(resSlot1.children.length, 0);

  // 2. Switching to a normal Notebook (hide_default_output omitted) keeps default Output & Artifacts visible
  const cards = h.$("nb-list").querySelectorAll(".nb-card");
  await cards[1].click();
  await new Promise((r) => setTimeout(r, 10));
  const resSlot2 = outSlot.querySelector(".job-results-slot");
  assert.ok(resSlot2 && resSlot2.hidden === false, "Normal notebook must keep default Output/Artifacts visible");
  assert.ok(resSlot2.children.length >= 1);

  h.app.destroy();
});

test("Slice 42: transient 503 network outage preserves linked Google state, retries on boot, and auto-recovers in background", async () => {
  let accountCallCount = 0;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/account/status": {
        status: 200,
        data: {
          previous: {
            time: "2026-12-16T06:15:05Z",
            identity_verified: true,
            email: "user@example.com",
            connected: false,
            runtime_error: 503,
          },
          attempt: { time: "2026-12-16T06:15:05Z", status: 503 },
        },
      },
      "GET /api/account": () => {
        accountCallCount += 1;
        if (accountCallCount === 1) {
          return {
            status: 503,
            data: {
              connected: false,
              identity_verified: true,
              email: "user@example.com",
              error: "Unable to reach Google Colab",
              blocker: { status: 503, error: "Unable to reach Google Colab" },
            },
          };
        }
        return {
          status: 200,
          data: {
            connected: true,
            identity_verified: true,
            email: "user@example.com",
            usage: { paid_compute_units_balance: 123.45 },
            specs: [{ key: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 96 }],
          },
        };
      },
    }),
  });

  await h.app.boot();

  // 1. Even though previous.connected was false from a 503, boot MUST retry /api/account instead of sticking on Disconnected
  assert.equal(accountCallCount, 1);
  assert.ok(h.$("account-pill").textContent.includes("Network Error"), `Expected Network Error pill, got: ${h.$("account-pill").textContent}`);
  assert.equal(h.$("google-first-banner").hidden, true, "Must NOT show Connect Google banner during transient 503 outage");

  // 2. Manual refresh (or next quiet background retry) heals automatically when network returns
  await h.$("detect").click();
  assert.equal(accountCallCount, 2);
  assert.ok(h.$("account-pill").textContent.includes("user@example.com"));
  assert.ok(h.$("account-pill").textContent.includes("123.45 CU"));
  assert.equal(h.$("google-first-banner").hidden, true);

  h.app.destroy();
});

test("Slice 43: interacting state hides delete button and shows stop, queued jobs show predecessor hint, failed job bootstraps fresh run on interact", async () => {
  const nb = {
    id: "nb-h3",
    title: "H3 Studio",
    kind: "inference",
    model: "org/h3",
    runner: "custom",
    recommended_gpu: "AUTO",
    min_vram_gb: 80,
    load_code: "pass",
    run_code: "RESULT = {'ok': True}",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "mixed",
      preview_html: "<!doctype html><html><body><div id='app'>H3</div></body></html>",
    },
    chat_history: [],
  };
  const jobQueued = {
    id: "11111111111111111111111111111111",
    notebook_id: "nb-h3",
    status: "queued",
    queue_position: 1,
    load_only: false,
    interacting: false,
    logs: [],
  };
  const jobRunning = {
    id: "22222222222222222222222222222222",
    notebook_id: "nb-h3",
    status: "running",
    load_only: true,
    interacting: false,
    logs: ["Allocating G4 GPU…"],
  };
  const jobInteracting = {
    id: "33333333333333333333333333333333",
    notebook_id: "nb-h3",
    status: "succeeded",
    load_only: false,
    interacting: true,
    logs: ["Step 1 done"],
    result: { text: "ok", value: { ok: true }, artifacts: [] },
  };
  const jobFailed = {
    id: "44444444444444444444444444444444",
    notebook_id: "nb-h3",
    status: "failed",
    load_only: false,
    interacting: false,
    error: "GPU busy",
    logs: ["503 busy"],
  };

  let bootstrapCalls = 0;
  let failedInteractCalls = 0;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/jobs": {
        status: 200,
        data: { jobs: [jobQueued, jobRunning, jobInteracting, jobFailed], active_id: jobRunning.id, warm_runtimes: [] },
      },
      "GET /api/runtime": {
        status: 200,
        data: {
          runtimes: [
            {
              endpoint: "gpu-h3-warm",
              notebook_id: "nb-h3",
              gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition",
              spec: { accelerator: "G4", shape: "SHAPE_STANDARD" },
              state: "idle",
            },
          ],
        },
      },
      [`POST /api/jobs/${jobFailed.id}/interact`]: () => {
        failedInteractCalls += 1;
        return { status: 400, data: { error: "should not interact with failed job" } };
      },
      "POST /api/notebooks/nb-h3/run": () => {
        bootstrapCalls += 1;
        return {
          status: 200,
          data: {
            id: "55555555555555555555555555555555",
            notebook_id: "nb-h3",
            status: "succeeded",
            result: { text: "fresh", value: { fresh: true }, artifacts: [] },
          },
        };
      },
    }),
  });
  await h.app.boot();

  // 1. Queued job (displayed first) shows queue position and predecessor hint with jump button
  assert.ok(h.$("run-status").textContent.includes("Queued (#1)"), `Unexpected run-status: ${h.$("run-status").textContent}`);
  const queueHint = h.$("job-logs-slot").querySelector(".job-queue-hint");
  assert.ok(queueHint, "Queued job with 0 logs must show queue predecessor hint");
  assert.ok(queueHint.textContent.includes("22222222"), `Hint must name running predecessor, got: ${queueHint.textContent}`);

  // 2. Run History hides × delete button on interacting job & shows Interacting… label (only failed job is deletable)
  const pills = h.$("nb-jobs-list").querySelectorAll(".job-pill");
  assert.equal(pills.length, 4);
  assert.ok(pills[2].textContent.includes("Interacting…"), `Expected Interacting… pill, got: ${pills[2].textContent}`);
  const delBtns = h.$("nb-jobs-list").querySelectorAll(".job-pill-del");
  assert.equal(delBtns.length, 1, "Only the non-interacting failed job should have a delete × button");

  // 3. Selecting the interacting job keeps Stop button visible and shows Interacting… status
  await pills[2].click();
  assert.equal(h.$("btn-cancel").hidden, false, "Stop button must be visible while job.interacting is true");
  assert.ok(h.$("run-status").textContent.includes("Interacting…"));

  // 4. Selecting the failed job and calling preview interact() auto-bootstraps via /notebooks/nb-h3/run instead of /jobs/<failed>/interact
  await pills[3].click();
  const iframe = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.ok(iframe);
  const frameId = iframe.src.split("#")[1];
  const posted = [];
  iframe.contentWindow = { postMessage(m) { posted.push(m); } };
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: { type: "colab-preview:ready", frameId },
  });
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-interact",
      frameId,
      reqId: "boot-after-fail",
      payload: { values: { prompt: "retry" } },
    },
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(failedInteractCalls, 0, "Must NEVER call /interact on a failed job");
  assert.equal(bootstrapCalls, 1, "Must auto-bootstrap a fresh run via /api/notebooks/<id>/run");
  const rep = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "boot-after-fail");
  assert.ok(rep && rep.ok && rep.data?.value?.fresh === true);

  h.app.destroy();
});

test("Slice 44: clicking Notebook header title enables inline rename with Enter/blur save, IME guard, and Escape cancel", async () => {
  const nb = {
    id: "nb-rename",
    title: "Original Title",
    kind: "inference",
    model: "org/demo",
    runner: "custom",
    recommended_gpu: "T4",
    load_code: "pass",
    run_code: "RESULT = {}",
    ui_schema: { inputs: [], hud: [], output_type: "text" },
    chat_history: [],
  };
  const putPayloads = [];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "PUT /api/notebooks/nb-rename": ({ body }) => {
        putPayloads.push(body);
        nb.title = body.title;
        return { status: 200, data: { notebook: { ...nb }, drive_sync: { ok: true, synced_at: "2026-12-17T03:25:00Z" } } };
      },
    }),
  });
  await h.app.boot();

  const titleEl = h.$("nb-title");
  const inputEl = h.$("nb-title-input");
  assert.equal(titleEl.textContent, "Original Title");
  assert.equal(titleEl.hidden, false);
  assert.equal(inputEl.hidden, true);

  // 1. Click title -> opens inline input, Escape cancels without API call
  await titleEl.click();
  assert.equal(titleEl.hidden, true);
  assert.equal(inputEl.hidden, false);
  assert.equal(inputEl.value, "Original Title");
  inputEl.value = "Discarded Title";
  await inputEl.dispatchEvent({ type: "keydown", key: "Escape", preventDefault() {} });
  assert.equal(putPayloads.length, 0);
  assert.equal(titleEl.hidden, false);
  assert.equal(inputEl.hidden, true);
  assert.equal(titleEl.textContent, "Original Title");

  // 2. Click title, IME Enter (isComposing=true) must NOT prematurely save; real Enter saves and updates header/sidebar/editor
  await titleEl.click();
  inputEl.value = "新任务标题";
  await inputEl.dispatchEvent({ type: "keydown", key: "Enter", isComposing: true, preventDefault() {} });
  assert.equal(putPayloads.length, 0, "IME composition Enter must not submit");
  assert.equal(inputEl.hidden, false);

  await inputEl.dispatchEvent({ type: "keydown", key: "Enter", isComposing: false, preventDefault() {} });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(putPayloads.length, 1);
  assert.deepEqual(putPayloads[0], { title: "新任务标题" });
  assert.equal(titleEl.hidden, false);
  assert.equal(inputEl.hidden, true);
  assert.equal(titleEl.textContent, "新任务标题");
  assert.equal(h.$("edit-title").value, "新任务标题");
  assert.ok(h.$("nb-list").textContent.includes("新任务标题"));

  // 3. Click title, change value, and blur -> saves cleanly
  await titleEl.click();
  inputEl.value = "Blur Saved Title";
  await inputEl.dispatchEvent({ type: "blur" });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(putPayloads.length, 2);
  assert.equal(titleEl.textContent, "Blur Saved Title");

  h.app.destroy();
});

test("Slice 45: Auto Fix skips Colab 503 assign_failed and allocate-phase failures while still diagnosing real load/infer errors", async () => {
  const nb = {
    id: "nb-af",
    title: "AF Guard",
    kind: "inference",
    model: "org/m",
    runner: "custom",
    recommended_gpu: "G4",
    load_code: "pass",
    run_code: "RESULT = {}",
    ui_schema: { inputs: [], hud: [], output_type: "text" },
    chat_history: [],
  };
  const chatCalls = [];
  let runSeq = 0;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "POST /api/notebooks/nb-af/run": () => {
        runSeq += 1;
        if (runSeq === 1) {
          return {
            status: 200,
            data: {
              id: "11111111111111111111111111111111",
              notebook_id: "nb-af",
              status: "failed",
              phase: "allocate",
              error_code: "assign_failed",
              error: "Colab GPU 算力池繁忙（HTTP 503）",
            },
          };
        }
        if (runSeq === 2) {
          return {
            status: 200,
            data: {
              id: "22222222222222222222222222222222",
              notebook_id: "nb-af",
              status: "failed",
              phase: "allocate",
              error_code: "some_future_alloc_error",
              error: "Cloud capacity busy",
            },
          };
        }
        return {
          status: 200,
          data: {
            id: "33333333333333333333333333333333",
            notebook_id: "nb-af",
            status: "failed",
            phase: "infer",
            error_code: "remote_execution_error",
            error: "ValueError: bad pipeline kwarg",
          },
        };
      },
      "POST /api/notebooks/nb-af/chat": ({ body }) => {
        chatCalls.push(body);
        return { status: 200, data: { reply: "Fixed", updated: false, notebook: nb } };
      },
    }),
  });
  await h.app.boot();

  // 1. assign_failed 503 during allocate must NOT auto-trigger Pi Agent
  await h.$("run-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(runSeq, 1);
  assert.equal(chatCalls.length, 0, "assign_failed 503 must NEVER trigger Pi Auto Fix");

  // 2. Any failure during allocate phase must NOT auto-trigger Pi Agent
  await h.$("run-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(runSeq, 2);
  assert.equal(chatCalls.length, 0, "allocate-phase failure must NEVER trigger Pi Auto Fix");

  // 3. Real infer-phase script error STILL auto-triggers Pi Agent
  await h.$("run-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(runSeq, 3);
  assert.equal(chatCalls.length, 1, "infer-phase script error must still trigger Pi Auto Fix");
  assert.ok(String(chatCalls[0].message || "").includes("ValueError: bad pipeline kwarg"));

  h.app.destroy();
});

test("Slice 46: sidebar Import .ipynb button imports shared tasks, selects them, and surfaces invalid file errors", async () => {
  const existing = {
    id: "nb-existing",
    title: "H3 短片台",
    kind: "inference",
    model: "org/h3",
    runner: "custom",
    recommended_gpu: "AUTO",
    load_code: "pass",
    run_code: "RESULT = {}",
    ui_schema: { inputs: [], hud: [], output_type: "text" },
    chat_history: [],
  };
  const importedPayloads = [];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [existing] } },
      "POST /api/notebooks/import": ({ body }) => {
        importedPayloads.push(body);
        return {
          status: 201,
          data: {
            imported: true,
            notebook: {
              id: "nb-imported-01",
              title: body?.metadata?.colab_studio?.notebook?.title || "Imported Task",
              description: "Shared workflow",
              kind: "inference",
              model: "org/shared",
              runner: "custom",
              recommended_gpu: "L4",
              load_code: "STATE['ok'] = True",
              run_code: "RESULT = 'ok'",
              ui_schema: { inputs: [], hud: [], output_type: "text" },
              chat_history: [],
            },
            drive_sync: { ok: true, synced_at: "2026-12-17T05:55:00Z" },
          },
        };
      },
    }),
  });
  await h.app.boot();

  // 1. Export link uses clean title-based .ipynb filename
  assert.equal(h.$("btn-export-ipynb").href, "/api/notebooks/nb-existing/export.ipynb");
  assert.equal(h.$("btn-export-ipynb").download, "H3-短片台.ipynb");

  // 2. Import a shared .ipynb via #import-ipynb-input -> creates & selects new Notebook
  const sharedIpynb = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      colab_studio: {
        format: "colab-studio-task",
        schema_version: 1,
        notebook: { title: "朋友分享的任务", model: "org/shared", runner: "custom" },
      },
    },
    cells: [],
  };
  const input = h.$("import-ipynb-input");
  await input.dispatchEvent({
    type: "change",
    target: {
      files: [{ name: "shared.ipynb", size: 256, text: async () => JSON.stringify(sharedIpynb) }],
    },
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(importedPayloads.length, 1);
  assert.equal(importedPayloads[0].metadata.colab_studio.notebook.title, "朋友分享的任务");
  assert.equal(h.$("nb-title").textContent, "朋友分享的任务");
  assert.ok(h.$("nb-list").textContent.includes("朋友分享的任务"));

  // 3. Invalid JSON file surfaces error without crashing
  await input.dispatchEvent({
    type: "change",
    target: {
      files: [{ name: "broken.ipynb", size: 12, text: async () => "{bad json" }],
    },
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(importedPayloads.length, 1, "Malformed file must not call backend");
  assert.ok(h.$("notice").textContent.includes("broken.ipynb"));

  h.app.destroy();
});

test("Slice 47: interactive preview interact() and run() strictly refuse with 409 service_not_started when no warm GPU is running", async () => {
  const nb = {
    id: "nb-cold-preview",
    title: "Qwen4 vLLM",
    kind: "inference",
    model: "org/qwen4",
    runner: "custom",
    recommended_gpu: "AUTO",
    min_vram_gb: 80,
    load_code: "pass",
    run_code: "RESULT = {'ok': True}",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "mixed",
      preview_html: "<!doctype html><html><body><div id='app'>vLLM</div></body></html>",
    },
    chat_history: [],
  };
  let runCalls = 0;
  let interactCalls = 0;
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/jobs": { status: 200, data: { jobs: [], active_id: null, warm_runtimes: [] } },
      "GET /api/runtime": { status: 200, data: { runtimes: [] } },
      "POST /api/notebooks/nb-cold-preview/run": () => {
        runCalls += 1;
        return { status: 200, data: { id: "should-never-run" } };
      },
      "POST /api/jobs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/interact": () => {
        interactCalls += 1;
        return { status: 200, data: { ok: true } };
      },
    }),
  });
  await h.app.boot();

  const iframe = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.ok(iframe);
  const frameId = iframe.src.split("#")[1];
  const posted = [];
  iframe.contentWindow = { postMessage(m) { posted.push(m); } };
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: { type: "colab-preview:ready", frameId },
  });

  // 1. preview interact() without a started warm GPU -> 409 service_not_started, 0 backend calls
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-interact",
      frameId,
      reqId: "cold-interact",
      payload: { values: { action: "status" } },
    },
  });
  await new Promise((r) => setTimeout(r, 15));
  const repInteract = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "cold-interact");
  assert.ok(repInteract && repInteract.ok === false);
  assert.equal(repInteract.status, 409);
  assert.equal(repInteract.code, "service_not_started");
  assert.equal(runCalls, 0, "Preview interact must NEVER cold-start a GPU");
  assert.equal(interactCalls, 0);

  // 2. preview run() without a started warm GPU -> 409 service_not_started, 0 backend calls
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-run",
      frameId,
      reqId: "cold-run",
      payload: { values: { prompt: "hello" } },
    },
  });
  await new Promise((r) => setTimeout(r, 15));
  const repRun = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "cold-run");
  assert.ok(repRun && repRun.ok === false);
  assert.equal(repRun.status, 409);
  assert.equal(repRun.code, "service_not_started");
  assert.equal(runCalls, 0, "Preview run must NEVER cold-start a GPU");

  h.app.destroy();
});

test("Slice 48: Top-bar live network bar shows Google/Colab region restriction, IPv6 leak, and supports click-to-refresh + 1-min auto-poll", async () => {
  let netCalls = 0;
  let forceCalls = 0;
  const netHandler = ({ url }) => {
    netCalls += 1;
    if (url.includes("force=1")) forceCalls += 1;
    return {
      status: 200,
      data: {
        ok: false,
        checked_at: "2026-12-17T12:00:00+00:00",
        google: { ok: true, status: 200, latency_ms: 180 },
        huggingface: { ok: false, status: null, error: "ConnectionResetError(54)" },
        egress: {
          google_region: {
            ok: true,
            ip: "129.227.142.130",
            country_code: "HK",
            country_name: "Hong Kong",
            colab_restricted: true,
          },
          ipv4: {
            ip: "23.236.118.85",
            country_code: "SG",
            location: "Singapore",
            colo: "SIN",
          },
          ipv6: {
            ip: "240e:47f:32e0::1",
            country_code: "CN",
            leak_warning: true,
          },
        },
      },
    };
  };
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/network": netHandler,
      "GET /api/network?force=1": netHandler,
    }),
  });
  await h.app.boot();
  await new Promise((r) => setTimeout(r, 20));

  // Old Network button and Settings net-status card must be removed
  assert.equal(h.$("net-test"), null);
  assert.equal(h.$("net-status"), null);

  const bar = h.$("net-live-bar");
  assert.ok(bar && bar.hidden === false, "Top-bar live network strip must be visible after unlock");
  assert.equal(netCalls, 1);
  assert.ok(bar.textContent.includes("Colab Blocked"), `Must flag restricted Colab region: ${bar.textContent}`);
  assert.ok(bar.textContent.includes("HK"), `Must show Google country code: ${bar.textContent}`);
  assert.ok(bar.textContent.includes("129.227.142.130"), `Must show Google egress IP: ${bar.textContent}`);
  assert.ok(bar.textContent.includes("HF ✕"), `Must show HF unreachable chip: ${bar.textContent}`);
  assert.ok(bar.textContent.includes("IPv6 Leak (CN)"), `Must show IPv6 leak chip: ${bar.textContent}`);
  assert.ok(bar.title.includes("Hong Kong (HK)"), `Tooltip must include full region detail: ${bar.title}`);
  assert.ok(bar.title.includes("23.236.118.85"), `Tooltip must include general IPv4 detail: ${bar.title}`);

  // Clicking top-bar status forces an immediate refresh (?force=1)
  await bar.click();
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(netCalls, 2);
  assert.equal(forceCalls, 1);

  h.app.destroy();
});

test("Slice 49: Failed load shows GPU Preserved + enabled Reload Service, Cancel keeps GPU, Release GPU requires confirm, and load_parameters edits enable Reload & forward values", async () => {
  const g4Spec = { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" };
  const nb = {
    id: "nb-qwen4",
    title: "Qwen4 vLLM",
    kind: "custom",
    runner: "custom",
    model: "Qwen/Qwen4-35B-A3B-FP8",
    recommended_gpu: "G4",
    recommended_shape: "SHAPE_STANDARD",
    updated_at: "2026-12-17T12:00:00.000Z",
    ui_schema: {
      inputs: [
        {
          name: "max_running_requests",
          label: "Concurrency",
          type: "select",
          target: "load_parameters",
          default: "auto",
          options: [
            { value: "auto", label: "Auto" },
            { value: "1", label: "1" },
            { value: "16", label: "16" },
          ],
        },
        {
          name: "prompt",
          label: "Prompt",
          type: "text",
          target: "parameters",
          default: "hi",
        },
      ],
    },
  };

  let currentRuntime = {
    endpoint: "gpu-g4-1",
    spec: g4Spec,
    gpu: "G4",
    notebook_id: "nb-qwen4",
    model: null,
    loaded_at: null,
    state: "idle",
    always_on: true,
    keep_alive_seconds: -1,
    needs_kernel_restart: false,
  };
  let currentJobs = [];
  let releaseCalls = 0;
  let cancelCalls = 0;
  const startBodies = [];

  const h = createStudioHarness({
    confirmAnswer: false,
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/notebooks/nb-qwen4": { status: 200, data: { notebook: nb } },
      "GET /api/runtime": () => ({ status: 200, data: { warm: currentRuntime, runtimes: currentRuntime ? [currentRuntime] : [] } }),
      "GET /api/runtime?live=1": () => ({ status: 200, data: { warm: currentRuntime, runtimes: currentRuntime ? [currentRuntime] : [] } }),
      "GET /api/jobs": () => ({ status: 200, data: { jobs: currentJobs, active_id: currentJobs[0]?.status === "running" ? currentJobs[0].id : null, warm_runtimes: currentRuntime ? [currentRuntime] : [] } }),
      "POST /api/runtime/release": () => {
        releaseCalls += 1;
        currentRuntime = null;
        return { status: 200, data: { released: true } };
      },
      "POST /api/jobs/11112222333344445555666677778888/cancel": () => {
        cancelCalls += 1;
        currentJobs = [{ ...currentJobs[0], status: "cancelled" }];
        return { status: 200, data: currentJobs[0] };
      },
      "POST /api/notebooks/nb-qwen4/start": (req) => {
        startBodies.push(req.body);
        const j = {
          id: "11112222333344445555666677778888",
          notebook_id: "nb-qwen4",
          endpoint: "gpu-g4-1",
          status: "running",
          phase: "load",
          load_only: true,
          logs: [],
        };
        currentJobs = [j];
        return { status: 202, data: j };
      },
    }),
  });
  await h.app.boot();

  // 1. Failed load leaves warm GPU with model=null & loaded_at=null: must NOT show green Ready or disabled Started!
  assert.match(h.$("service-status").textContent, /GPU Preserved · G4/);
  assert.equal(h.$("service-status").className, "pill pill-warn");
  assert.equal(h.$("btn-start-service").disabled, false, "Reload Service must be enabled after failed load");
  assert.equal(h.$("btn-start-service").textContent, "Reload Service");
  assert.equal(h.$("btn-stop-service").textContent, "Release GPU");
  assert.match(h.$("btn-stop-service").className, /danger-quiet/);

  // 2. Clicking Release GPU with confirmAnswer=false cancels safely without releasing GPU!
  await h.$("btn-stop-service").click();
  assert.equal(releaseCalls, 0, "Declining Release GPU confirmation must preserve the GPU");

  // 3. Clicking Reload Service sends load_parameters values, and while loading, Stop button clearly says Cancel (Keep GPU)
  await h.$("btn-start-service").click();
  assert.equal(startBodies.length, 1);
  assert.deepEqual(startBodies[0].values, { max_running_requests: "auto" });
  assert.equal(h.$("btn-stop-service").textContent, "Cancel (Keep GPU)");
  assert.doesNotMatch(h.$("btn-stop-service").className, /danger-quiet/);

  // Clicking Cancel (Keep GPU) cancels job without releasing GPU
  await h.$("btn-stop-service").click();
  assert.equal(cancelCalls, 1);
  assert.equal(releaseCalls, 0);

  // 4. Once loaded & Ready, changing a load_parameters select re-enables Reload Service and forwards the new value!
  currentJobs = [];
  currentRuntime = {
    ...currentRuntime,
    model: nb.model,
    loaded_at: "2026-12-17T12:05:00.000Z",
    state: "idle",
  };
  await h.$("runtime-live").click();
  // Also refresh jobs so jobsList clears the cancelled active job
  await h.$("detect").click();
  assert.match(h.$("service-status").textContent, /Ready · G4/);
  assert.equal(h.$("btn-start-service").disabled, true);
  assert.equal(h.$("btn-start-service").textContent, "Started");

  const mrrSel = h.$("dyn-max_running_requests");
  assert.ok(mrrSel, "load_parameters select must be rendered");
  mrrSel.value = "1";
  await mrrSel.dispatchEvent({ type: "change" });
  assert.equal(h.$("btn-start-service").disabled, false, "Editing a load_parameters control must enable Reload Service");
  assert.equal(h.$("btn-start-service").textContent, "Reload Service");

  await h.$("btn-start-service").click();
  assert.equal(startBodies.length, 2);
  assert.deepEqual(startBodies[1].values, { max_running_requests: "1" });

  h.app.destroy();
});

test("Slice 50: ui_schema.hide_default_inputs hides fallback form fields when preview_html is set, and preview service proxy streams SSE chunks with AbortController cancellation and strict scoping", async () => {
  const g4Spec = { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" };
  const nb = {
    id: "nb-vllm-sse",
    title: "Qwen4 SSE Chat",
    kind: "custom",
    runner: "custom",
    model: "Qwen/Qwen4-35B-A3B-FP8",
    recommended_gpu: "G4",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "text",
      preview_html: "<div>SSE Chat App</div>",
      hide_default_output: true,
      hide_default_inputs: true,
    },
  };
  let warmRt = {
    endpoint: "gpu-g4-sse",
    spec: g4Spec,
    gpu: "G4",
    notebook_id: "nb-vllm-sse",
    model: nb.model,
    loaded_at: "2026-12-17T12:00:00.000Z",
    state: "idle",
    always_on: true,
    keep_alive_seconds: -1,
    service_port: 57807,
    service_proxy: true,
    service_model: "qwen4-35b-a3b-fp8",
  };
  let serviceCalls = 0;
  let aborted = false;

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/notebooks/nb-vllm-sse": { status: 200, data: { notebook: nb } },
      "GET /api/runtime": () => ({ status: 200, data: { warm: warmRt, runtimes: warmRt ? [warmRt] : [] } }),
      "GET /api/jobs": { status: 200, data: { jobs: [], active_id: null, warm_runtimes: [warmRt] } },
      "POST /api/notebooks/nb-vllm-sse/service/v1/chat/completions": ({ signal }) => {
        serviceCalls += 1;
        if (signal) {
          signal.addEventListener("abort", () => {
            aborted = true;
          });
        }
        const enc = new TextEncoder();
        const chunks = [
          enc.encode('data: {"choices":[{"delta":{"content":"你好"}}]}\n\n'),
          enc.encode('data: {"choices":[{"delta":{"content":"，世界"}}]}\n\n'),
          enc.encode("data: [DONE]\n\n"),
        ];
        let idx = 0;
        return {
          rawResponse: {
            ok: true,
            status: 200,
            headers: { "Content-Type": "text/event-stream; charset=utf-8" },
            body: {
              getReader() {
                return {
                  async read() {
                    if (idx >= chunks.length) return { done: true, value: undefined };
                    return { done: false, value: chunks[idx++] };
                  },
                  releaseLock() {},
                };
              },
            },
          },
        };
      },
    }),
  });

  await h.app.boot();

  // 1. hide_default_inputs: true hides #dynamic-inputs when preview_html is set and inputs is empty
  assert.equal(h.$("dynamic-inputs").hidden, true, "Fallback Prompt/Files inputs must be hidden when hide_default_inputs=true");
  assert.equal(h.$("dynamic-inputs").children.length, 0);

  // 2. Mount preview iframe and check api-status includes service_proxy + service_model
  const iframe = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.ok(iframe);
  const frameId = iframe.src.split("#")[1];
  const posted = [];
  iframe.contentWindow = { postMessage(m) { posted.push(m); } };
  await h.env.window.dispatchEvent({ type: "message", source: iframe.contentWindow, data: { type: "colab-preview:ready", frameId } });

  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: { type: "colab-preview:api-status", frameId, reqId: "st-1" },
  });
  await new Promise((r) => setTimeout(r, 10));
  const stRep = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "st-1");
  assert.ok(stRep && stRep.ok);
  assert.equal(stRep.data.service_ready, true);
  assert.equal(stRep.data.service_proxy, true);
  assert.equal(stRep.data.service_model, "qwen4-35b-a3b-fp8");

  // 3. Cross-notebook service call is strictly denied with 403 preview_scope_denied
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-service",
      frameId,
      reqId: "svc-bad",
      method: "POST",
      path: "/v1/chat/completions",
      requestedNotebookId: "nb-other",
      body: "{}",
    },
  });
  await new Promise((r) => setTimeout(r, 10));
  const badRep = posted.find((m) => m.type === "colab-preview:service-error" && m.reqId === "svc-bad");
  assert.ok(badRep && badRep.status === 403 && badRep.code === "preview_scope_denied");
  assert.equal(serviceCalls, 0);

  // 4. Scoped SSE stream delivers head, all 3 chunks, and end in order
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: {
      type: "colab-preview:api-service",
      frameId,
      reqId: "svc-ok",
      method: "POST",
      path: "/v1/chat/completions",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: "qwen4-35b-a3b-fp8", stream: true, messages: [{ role: "user", content: "你好" }] }),
    },
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(serviceCalls, 1);
  const headMsg = posted.find((m) => m.type === "colab-preview:service-head" && m.reqId === "svc-ok");
  const chunkMsgs = posted.filter((m) => m.type === "colab-preview:service-chunk" && m.reqId === "svc-ok");
  const endMsg = posted.find((m) => m.type === "colab-preview:service-end" && m.reqId === "svc-ok");
  assert.ok(headMsg && headMsg.status === 200);
  assert.equal(chunkMsgs.length, 3);
  assert.ok(endMsg);
  const decoded = new TextDecoder().decode(
    Uint8Array.from(chunkMsgs.flatMap((m) => Array.from(m.chunk)))
  );
  assert.ok(decoded.includes("你好"));
  assert.ok(decoded.includes("，世界"));
  assert.ok(decoded.includes("[DONE]"));

  h.app.destroy();
});

test("Slice 51: unassigned Colab console A100 (SHAPE_STANDARD) and lower-VRAM unassigned GPUs stay visible under Use Existing GPU for 80GB Notebook", async () => {
  const nb80 = {
    id: "nb-qwen4-80",
    title: "Qwen4 35B-A3B",
    kind: "inference",
    runner: "custom",
    model: "Qwen/Qwen4-35B-A3B-FP8",
    recommended_gpu: "A100",
    recommended_shape: "SHAPE_HIGHMEM",
    min_vram_gb: 80,
    load_code: "STATE['ok'] = True",
    run_code: "RESULT = {'ok': True}",
    ui_schema: { inputs: [{ name: "prompt", label: "Prompt", type: "textarea", target: "prompt" }], hud: [], output_type: "text" },
    chat_history: [],
  };
  const warmRuntimes = [
    {
      endpoint: "gpu-a100-console",
      notebook_id: null,
      gpu: "A100",
      spec: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" },
      state: "idle",
      keep_alive_seconds: -1,
      always_on: true,
      adopted: true,
      model: null,
    },
    {
      endpoint: "gpu-l4-console",
      notebook_id: null,
      gpu: "L4",
      spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
      state: "idle",
      keep_alive_seconds: -1,
      always_on: true,
      adopted: true,
      model: null,
    },
  ];
  const startBodies = [];
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/account": {
        status: 200,
        data: {
          connected: true,
          email: "friend@example.com",
          tier: "PRO",
          specs: [
            { key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 16 },
            { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 24 },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 40 },
            { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" }, eligible: true, vram_gb: 80 },
          ],
        },
      },
      "GET /api/runtime": { status: 200, data: { warm: warmRuntimes[0], runtimes: warmRuntimes } },
      "GET /api/jobs": { status: 200, data: { jobs: [], warm_runtimes: warmRuntimes, active_id: null } },
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb80] } },
      "POST /api/notebooks/nb-qwen4-80/start": (req) => {
        startBodies.push(req.body);
        return { status: 202, data: { id: "job-claim-a100", notebook_id: "nb-qwen4-80", status: "queued", load_only: true } };
      },
    }),
  });

  await h.app.boot();

  const specSel = h.$("spec");
  const opts = Array.from(specSel.options);
  const a100Opt = opts.find((o) => o.value === "REUSE:gpu-a100-console");
  const l4Opt = opts.find((o) => o.value === "REUSE:gpu-l4-console");
  assert.ok(a100Opt, `unassigned A100 SHAPE_STANDARD must appear in GPU dropdown: ${JSON.stringify(opts.map((o) => o.value))}`);
  assert.match(a100Opt.textContent, /40\/80GB/);
  assert.ok(!a100Opt.textContent.includes("below 80GB"), "unprobed A100 must not be labeled below 80GB");
  assert.ok(l4Opt, "unassigned L4 should still remain selectable with low-VRAM hint");
  assert.match(l4Opt.textContent, /below 80GB/);
  assert.ok(h.$("spec-label").textContent.includes("2 reusable"));

  specSel.value = "REUSE:gpu-a100-console";
  await specSel.dispatchEvent({ type: "change" });
  assert.equal(h.$("btn-start-service").textContent, "Use Existing GPU");

  await h.$("btn-start-service").click();
  assert.equal(startBodies.length, 1);
  assert.equal(startBodies[0].reuse_endpoint, "gpu-a100-console");
  assert.equal(startBodies[0].spec.accelerator, "A100");
  assert.equal(startBodies[0].spec.shape, "SHAPE_STANDARD");

  h.app.destroy();
});

test("Slice 52: Direct Service API drawer works for any arbitrary VM service (FastAPI/ComfyUI) and preview getStatus exposes real local URLs", async () => {
  const nbComfy = {
    id: "nb-comfy-1",
    title: "ComfyUI Flux Service",
    kind: "custom",
    runner: "custom",
    model: "black-forest-labs/FLUX.1-dev",
    recommended_gpu: "L4",
    min_vram_gb: 24,
    load_code: "STATE['service_url'] = 'http://127.0.0.1:8188'",
    run_code: "RESULT = {'ok': True}",
    api_example: "curl -sS 'http://127.0.0.1:8870/api/notebooks/nb-comfy-1/service/prompt' -H 'Authorization: Bearer ${KEY}' -d '{}'",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "image",
      preview_html: "<div>Comfy Preview</div>",
      hide_default_inputs: true,
      hide_default_output: true,
    },
    chat_history: [],
  };
  const warmRt = {
    endpoint: "gpu-l4-comfy",
    notebook_id: "nb-comfy-1",
    gpu: "NVIDIA L4",
    spec: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" },
    state: "idle",
    keep_alive_seconds: -1,
    always_on: true,
    loaded_at: "2026-12-17T12:00:00+00:00",
    service_port: 8188,
    service_url: "http://127.0.0.1:8188",
    service_proxy: true,
  };
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/runtime": { status: 200, data: { warm: warmRt, runtimes: [warmRt] } },
      "GET /api/jobs": { status: 200, data: { jobs: [], warm_runtimes: [warmRt], active_id: null } },
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbComfy] } },
    }),
  });

  await h.app.boot();

  // Direct Service API card is visible with the exact 127.0.0.1 service base URL (non-LLM service -> no OpenAI URL row)
  const svcEl = h.$("nb-service-api");
  assert.ok(svcEl && !svcEl.hidden, "nb-service-api must be shown for any VM HTTP service");
  assert.match(svcEl.textContent, /http:\/\/127\.0\.0\.1:8870\/api\/notebooks\/nb-comfy-1\/service/);
  assert.match(svcEl.textContent, /VM :8188/);
  assert.doesNotMatch(svcEl.textContent, /OpenAI Base URL/);
  assert.match(h.$("snippet-curl-label").textContent, /\/run/);

  // Preview bridge getStatus() returns real studio_origin, service_base_url, openai_base_url, key_file
  const iframe = h.$("job-output-slot").querySelector("iframe.preview-frame");
  assert.ok(iframe);
  const frameId = iframe.src.split("#")[1];
  const posted = [];
  iframe.contentWindow = { postMessage(msg) { posted.push(msg); } };
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: { type: "colab-preview:ready", frameId },
  });
  await h.env.window.dispatchEvent({
    type: "message",
    source: iframe.contentWindow,
    data: { type: "colab-preview:api-status", frameId, reqId: "st-1" },
  });
  await new Promise((r) => setTimeout(r, 10));
  const reply = posted.find((m) => m.type === "colab-preview:api-result" && m.reqId === "st-1");
  assert.ok(reply && reply.ok);
  assert.equal(reply.data.studio_origin, "http://127.0.0.1:8870");
  assert.equal(reply.data.service_base_url, "http://127.0.0.1:8870/api/notebooks/nb-comfy-1/service");
  assert.equal(reply.data.openai_base_url, "http://127.0.0.1:8870/api/notebooks/nb-comfy-1/service/v1");
  assert.equal(reply.data.service_proxy, true);

  h.app.destroy();
});

test("Slice 53: colab_api_not_enabled shows clickable Cloud Console notice without OAuth disconnect, and queuing shows Colab Web UI auto-adopt link", async () => {
  const nbQueue = {
    id: "nb-queue-hint",
    title: "Queue Hint NB",
    kind: "inference",
    runner: "custom",
    model_repo: "Qwen/Qwen4-35B-A3B-FP8",
    default_spec: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" },
    ui_schema: { inputs: [], output_type: "text" },
    chat_history: [],
  };
  const queuingJob = {
    id: "job-queue-1",
    notebook_id: "nb-queue-hint",
    status: "running",
    phase: "allocate",
    load_only: true,
    spec: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" },
    hud: { stage: "排队申请 G4 (#2/6)" },
    logs: ["Colab G4 算力池暂无空闲（HTTP 503）"],
    created_at: "2026-12-18T01:00:00Z",
  };
  const h1 = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/account/status": {
        status: 200,
        data: {
          previous: { identity_verified: true, email: "me@example.com", connected: false },
          attempt: null,
        },
      },
      "GET /api/account": {
        status: 200,
        data: {
          connected: false,
          identity_verified: true,
          email: "me@example.com",
          specs: [],
          active_assignments: [],
          warnings: {},
          errors: {},
          blocker: {
            status: 403,
            code: "colab_api_not_enabled",
            error: "请在 Google Cloud 项目 proj-1 中启用免费的 Colab API",
            detail: {
              project_id: "proj-1",
              enable_url: "https://console.developers.google.com/apis/api/colaboratory.googleapis.com/overview?project=proj-1",
            },
          },
        },
      },
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbQueue] } },
      "GET /api/jobs": { status: 200, data: { jobs: [queuingJob], warm_runtimes: [], active_id: "job-queue-1" } },
      "GET /api/jobs/job-queue-1": { status: 200, data: queuingJob },
    }),
  });

  await h1.app.boot();

  // 1. colab_api_not_enabled keeps OAuth banner hidden and renders clickable Google Cloud Console enable link
  assert.equal(h1.$("google-first-banner").hidden, true, "colab_api_not_enabled must not misreport OAuth as disconnected");
  assert.match(h1.$("account-pill").textContent, /Colab API/);
  const noticeLink = h1.$("notice").querySelector("a.auth-link");
  assert.ok(noticeLink, "must render clickable Google Cloud Console link in #notice");
  assert.match(noticeLink.href, /colaboratory\.googleapis\.com\/overview\?project=proj-1/);

  // 2. Active capacity queuing job renders the Colab Web UI auto-adopt shortcut banner in #drive-auth-slot
  const webUiLink = h1.$("drive-auth-slot").querySelector("a.auth-link");
  assert.ok(webUiLink, "must render Open Colab Web UI shortcut while queuing");
  assert.equal(webUiLink.href, "https://colab.research.google.com/#create=true");

  h1.app.destroy();
});

test("Slice 54: per-Notebook Pi concurrency — switching away from running H3 enables Send, hides Stop, supports parallel chat, and Stop only aborts active session", async () => {
  const nbH3 = {
    id: "nb-h3",
    title: "H3 turbo短片台",
    kind: "inference",
    runner: "custom",
    model_repo: "org/h3",
    default_spec: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" },
    ui_schema: { inputs: [], output_type: "video" },
    chat_history: [],
  };
  const nbOther = {
    id: "nb-other",
    title: "Qwen4 多会话台",
    kind: "inference",
    runner: "custom",
    model_repo: "org/qwen4",
    default_spec: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" },
    ui_schema: { inputs: [], output_type: "text" },
    chat_history: [],
  };

  let resolveH3Chat = null;
  let resolveOtherChat = null;
  const abortCalls = [];
  const chatCalls = [];
  const runningSessions = new Set();

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nbH3, nbOther] } },
      "GET /api/pi/activity": () => {
        const sessions = {};
        for (const id of runningSessions) {
          sessions[id] = {
            running: true,
            can_steer: true,
            notebook_id: id,
            target_id: id,
            label: `Working on ${id}`,
            events: [{ kind: "status", text: `Running ${id}`, time: "02:45:00" }],
            partial_text: `partial ${id}`,
            error: null,
          };
        }
        const firstRunning = Array.from(runningSessions)[0] || null;
        return {
          status: 200,
          data: {
            running: runningSessions.size > 0,
            can_steer: runningSessions.size > 0,
            notebook_id: firstRunning,
            target_id: firstRunning,
            events: firstRunning ? sessions[firstRunning].events : [],
            partial_text: firstRunning ? sessions[firstRunning].partial_text : "",
            error: null,
            sessions,
            running_sessions: Array.from(runningSessions),
            any_running: runningSessions.size > 0,
          },
        };
      },
      "POST /api/notebooks/nb-h3/chat": (req) => {
        chatCalls.push({ id: "nb-h3", message: req.body.message });
        runningSessions.add("nb-h3");
        return new Promise((resolve) => {
          resolveH3Chat = () => {
            runningSessions.delete("nb-h3");
            resolve({
              status: 200,
              data: {
                assistant_message: "H3 done",
                notebook: { ...nbH3, chat_history: [{ role: "user", content: req.body.message }, { role: "assistant", content: "H3 done" }] },
                notebooks: [nbH3, nbOther],
                chat_history: [{ role: "user", content: req.body.message }, { role: "assistant", content: "H3 done" }],
              },
            });
          };
        });
      },
      "POST /api/notebooks/nb-other/chat": (req) => {
        chatCalls.push({ id: "nb-other", message: req.body.message });
        runningSessions.add("nb-other");
        return new Promise((resolve) => {
          resolveOtherChat = () => {
            runningSessions.delete("nb-other");
            resolve({
              status: 200,
              data: {
                assistant_message: "Other stopped",
                notebook: { ...nbOther, chat_history: [{ role: "user", content: req.body.message }, { role: "assistant", content: "Other stopped" }] },
                notebooks: [nbH3, nbOther],
                chat_history: [{ role: "user", content: req.body.message }, { role: "assistant", content: "Other stopped" }],
              },
            });
          };
        });
      },
      "POST /api/pi/abort": (req) => {
        abortCalls.push(req.body);
        if (req.body.notebook_id === "nb-other" && resolveOtherChat) {
          resolveOtherChat();
          resolveOtherChat = null;
        }
        return { status: 200, data: { ok: true, aborted: true, notebook_id: req.body.notebook_id } };
      },
    }),
  });

  await h.app.boot();

  // 1. Start Pi Agent on nb-h3 (selected by default)
  h.$("chat-input").value = "Fix H3 shader";
  const h3SubmitPromise = h.$("chat-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(h.$("btn-chat-send").textContent, "Steer");
  assert.equal(h.$("btn-chat-stop").hidden, false);

  // 2. Switch to nb-other while nb-h3 is STILL running -> Send must be ENABLED and Stop must be HIDDEN
  const otherItem = Array.from(h.$("nb-list").querySelectorAll("button")).find((el) => el.textContent.includes("Qwen4 多会话台"));
  assert.ok(otherItem);
  await otherItem.click();
  assert.equal(h.$("btn-chat-send").textContent, "Send", "Idle notebook must show Send while another notebook runs Pi");
  assert.equal(h.$("btn-chat-send").disabled, false, "Idle notebook Send button must stay enabled");
  assert.equal(h.$("btn-chat-stop").hidden, true, "Idle notebook must NOT display Stop button for another notebook's Pi run");
  assert.equal(h.$("chat-loading").hidden, true);

  // 3. Send a concurrent message in nb-other while nb-h3 is still running
  h.$("chat-input").value = "Adjust Qwen prompt";
  const otherSubmitPromise = h.$("chat-form").dispatchEvent({ type: "submit", preventDefault() {} });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(chatCalls.length, 2, "Must allow concurrent Pi chat in another notebook");
  assert.equal(h.$("btn-chat-stop").hidden, false);

  // 4. Click Stop in nb-other -> must abort ONLY nb-other, NEVER nb-h3
  await h.$("btn-chat-stop").click();
  await otherSubmitPromise;
  assert.equal(abortCalls.length, 1);
  assert.equal(abortCalls[0].notebook_id, "nb-other", "Stop in nb-other must only abort nb-other");
  assert.ok(runningSessions.has("nb-h3"), "nb-h3 must remain running after stopping nb-other");

  // 5. Switch back to nb-h3 -> still live with Steer & Stop, then complete cleanly
  const h3Item = Array.from(h.$("nb-list").querySelectorAll("button")).find((el) => el.textContent.includes("H3 turbo短片台"));
  assert.ok(h3Item);
  await h3Item.click();
  assert.equal(h.$("btn-chat-send").textContent, "Steer");
  assert.equal(h.$("btn-chat-stop").hidden, false);
  resolveH3Chat();
  await h3SubmitPromise;
  assert.equal(h.$("btn-chat-send").textContent, "Send");
  assert.equal(h.$("btn-chat-stop").hidden, true);

  h.app.destroy();
});

test("Slice 55: Reload Service pins reuse_endpoint to own live GPU, syncs dropdown to own live GPU on boot, and Switch GPU requires explicit confirm", async () => {
  const nb = {
    id: "nb-voice",
    title: "语音助手三模型服务",
    kind: "inference",
    runner: "custom",
    model: "org/voice-trio",
    recommended_gpu: "G4",
    min_vram_gb: 32,
    updated_at: "2026-12-22T09:08:00.000+00:00",
    ui_schema: { inputs: [{ name: "prompt", label: "提示词", type: "textarea" }], hud: [], output_type: "text" },
    chat_history: [],
  };
  const a100Spec = { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" };
  const g4Spec = { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" };
  const warmA100 = {
    endpoint: "gpu-a100-live-1",
    notebook_id: "nb-voice",
    model: "org/voice-trio",
    gpu: "A100",
    spec: a100Spec,
    state: "idle",
    always_on: true,
    keep_alive_seconds: -1,
    loaded_at: "2026-12-22T08:57:00.000+00:00",
    needs_kernel_restart: false,
  };
  const startCalls = [];
  const confirmPrompts = [];
  let confirmReply = false;

  const h = createStudioHarness({
    confirmAnswer: (msg) => {
      confirmPrompts.push(String(msg));
      return confirmReply;
    },
    routes: baseStudioRoutes({
      "GET /api/account": {
        status: 200,
        data: {
          connected: true,
          identity_verified: true,
          email: "test@example.com",
          specs: [
            { key: a100Spec, eligible: true, vram_gb: 80 },
            { key: g4Spec, eligible: true, vram_gb: 96 },
          ],
          usage: { paid_compute_units_balance: 500, consumption_rate_hourly: 0 },
          active_assignments: [],
        },
      },
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/notebooks/nb-voice": { status: 200, data: { notebook: nb } },
      "GET /api/runtime": { status: 200, data: { warm: warmA100, runtimes: [warmA100] } },
      "POST /api/notebooks/nb-voice/start": (req) => {
        startCalls.push(req.body);
        return {
          status: 202,
          data: {
            id: "11112222333344445555666677778888",
            notebook_id: "nb-voice",
            load_only: true,
            status: "succeeded",
            endpoint: warmA100.endpoint,
            spec: req.body.spec || a100Spec,
          },
        };
      },
    }),
  });

  await h.app.boot();

  // 1. Booting a G4-recommended notebook that is live on A100 syncs dropdown to A100 -> Reload Service pins reuse_endpoint
  assert.equal(h.$("btn-start-service").textContent, "Reload Service");
  await h.$("btn-start-service").click();
  assert.equal(confirmPrompts.length, 0, "Reload Service on same GPU must not prompt confirm");
  assert.equal(startCalls.length, 1);
  assert.equal(startCalls[0].reuse_endpoint, "gpu-a100-live-1", "Reload Service must pin reuse_endpoint");
  assert.equal(startCalls[0].spec.accelerator, "A100");

  // 2. Switching dropdown to G4 shows Switch GPU; cancelling confirm must abort without calling /start
  const g4Opt = h.$("spec").options.find((o) => o.value && o.value.includes('"G4"'));
  assert.ok(g4Opt);
  h.$("spec").value = g4Opt.value;
  await h.$("spec").dispatchEvent({ type: "change" });
  assert.equal(h.$("btn-start-service").textContent, "Switch GPU");

  confirmReply = false;
  await h.$("btn-start-service").click();
  assert.equal(confirmPrompts.length, 1, "Switch GPU must ask confirmation before releasing live GPU");
  assert.match(confirmPrompts[0], /A100.*G4|release/i);
  assert.equal(startCalls.length, 1, "Declining Switch GPU confirm must NOT call /start");

  // 3. Confirming Switch GPU proceeds with G4 and without reuse_endpoint
  confirmReply = true;
  await h.$("btn-start-service").click();
  assert.equal(confirmPrompts.length, 2);
  assert.equal(startCalls.length, 2);
  assert.equal(startCalls[1].spec.accelerator, "G4");
  assert.equal(startCalls[1].reuse_endpoint, undefined);

  h.app.destroy();
});

test("Slice 56: Preview sandbox bridges full-duplex WebSocket (text+binary) and binary fetch bodies with strict Notebook scoping", async () => {
  const nb = {
    id: "nb-voice-ws",
    title: "Voice WS Studio",
    kind: "inference",
    runner: "custom",
    model: "org/voice-ws",
    recommended_gpu: "A100",
    ui_schema: {
      inputs: [],
      hud: [],
      output_type: "text",
      hide_default_inputs: true,
      preview_html: "<div>Voice UI</div>",
    },
    chat_history: [],
  };
  const a100Spec = { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" };
  let warmList = [
    {
      endpoint: "gpu-a100-ws",
      notebook_id: "nb-voice-ws",
      model: "org/voice-ws",
      gpu: "A100",
      spec: a100Spec,
      state: "idle",
      always_on: true,
      keep_alive_seconds: -1,
      loaded_at: "2026-12-22T09:00:00.000+00:00",
      service_port: 8011,
      service_url: "http://127.0.0.1:8011",
    },
  ];
  const createdSockets = [];
  const fetchBinaryBodies = [];

  class FakeHostWebSocket {
    constructor(url, protocols) {
      this.url = url;
      this.protocols = protocols;
      this.readyState = 0;
      this.protocol = Array.isArray(protocols) && protocols[0] ? protocols[0] : "";
      this.binaryType = "blob";
      this.sent = [];
      this.closedWith = null;
      createdSockets.push(this);
    }
    send(data) {
      this.sent.push(data);
    }
    close(code = 1000, reason = "") {
      this.readyState = 3;
      this.closedWith = { code, reason };
      if (typeof this.onclose === "function") {
        this.onclose({ code, reason, wasClean: true });
      }
    }
  }

  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /api/notebooks": { status: 200, data: { notebooks: [nb] } },
      "GET /api/notebooks/nb-voice-ws": { status: 200, data: { notebook: nb } },
      "GET /api/runtime": () => ({ status: 200, data: { warm: warmList[0] || null, runtimes: warmList } }),
      "POST /api/notebooks/nb-voice-ws/service/v1/voice/audio": (req) => {
        fetchBinaryBodies.push(req.rawBody);
        return { status: 200, data: { ok: true } };
      },
    }),
  });
  const origGlobalWs = globalThis.WebSocket;
  globalThis.WebSocket = FakeHostWebSocket;
  try {
    await h.app.boot();
    const iframe = h.$("job-output-slot").querySelector("iframe.preview-frame");
    assert.ok(iframe, "preview iframe must be mounted");
    const frameId = iframe.src.split("#")[1];
    assert.ok(frameId);
    const postedToPreview = [];
    iframe.contentWindow = { postMessage(m) { postedToPreview.push(m); } };
    await h.env.window.dispatchEvent({ type: "message", source: iframe.contentWindow, data: { type: "colab-preview:ready", frameId } });

    // 1. Cross-notebook WebSocket attempt must be rejected by host without opening a real socket
    await h.env.window.dispatchEvent({
      type: "message",
      source: iframe.contentWindow,
      data: {
        type: "colab-preview:api-ws-open",
        frameId,
        wsId: "ws-bad",
        path: "/ws/voice",
        requestedNotebookId: "nb-other",
      },
    });
    assert.equal(createdSockets.length, 0);
    assert.ok(postedToPreview.some((m) => m.type === "colab-preview:ws-close" && m.wsId === "ws-bad" && m.code === 1008));

    // 2. Scoped WebSocket open creates real ws://127.0.0.1:<port>/api/notebooks/nb-voice-ws/service/ws/voice?session=abc
    await h.env.window.dispatchEvent({
      type: "message",
      source: iframe.contentWindow,
      data: {
        type: "colab-preview:api-ws-open",
        frameId,
        wsId: "ws-1",
        path: "/ws/voice?session=abc",
        protocols: ["voice.v1"],
        requestedNotebookId: "nb-voice-ws",
      },
    });
    assert.equal(createdSockets.length, 1);
    const hostWs = createdSockets[0];
    assert.match(hostWs.url, /^ws:\/\/127\.0\.0\.1:\d+\/api\/notebooks\/nb-voice-ws\/service\/ws\/voice\?session=abc$/);
    assert.equal(hostWs.binaryType, "arraybuffer");

    // Simulate open -> preview receives ws-open
    hostWs.readyState = 1;
    hostWs.onopen();
    assert.ok(postedToPreview.some((m) => m.type === "colab-preview:ws-open" && m.wsId === "ws-1" && m.protocol === "voice.v1"));

    // Preview sends text + binary PCM -> hostWs.send receives exact string and Uint8Array
    const pcmOut = new Uint8Array([10, 20, 30, 40]);
    await h.env.window.dispatchEvent({
      type: "message",
      source: iframe.contentWindow,
      data: { type: "colab-preview:api-ws-send", frameId, wsId: "ws-1", kind: "text", data: '{"type":"text","text":"hi"}' },
    });
    await h.env.window.dispatchEvent({
      type: "message",
      source: iframe.contentWindow,
      data: { type: "colab-preview:api-ws-send", frameId, wsId: "ws-1", kind: "bin", bytes: pcmOut },
    });
    assert.equal(hostWs.sent[0], '{"type":"text","text":"hi"}');
    assert.ok(hostWs.sent[1] instanceof Uint8Array);
    assert.deepEqual(Array.from(hostWs.sent[1]), [10, 20, 30, 40]);

    // Host receives text + binary ArrayBuffer from VM -> preview receives ws-message
    hostWs.onmessage({ data: '{"type":"ready"}' });
    hostWs.onmessage({ data: new Uint8Array([99, 100]).buffer });
    const txtMsg = postedToPreview.find((m) => m.type === "colab-preview:ws-message" && m.kind === "text");
    const binMsg = postedToPreview.find((m) => m.type === "colab-preview:ws-message" && m.kind === "bin");
    assert.equal(txtMsg?.data, '{"type":"ready"}');
    assert.deepEqual(Array.from(binMsg?.bytes || []), [99, 100]);

    // Preview sends close -> hostWs closes cleanly
    await h.env.window.dispatchEvent({
      type: "message",
      source: iframe.contentWindow,
      data: { type: "colab-preview:api-ws-close", frameId, wsId: "ws-1", code: 1000, reason: "done" },
    });
    assert.equal(hostWs.closedWith?.code, 1000);

    // 3. Binary bodyBytes in api-service fetch passes raw Uint8Array (never JSON-stringified object)
    const rawBin = new Uint8Array([1, 2, 3, 255]);
    await h.env.window.dispatchEvent({
      type: "message",
      source: iframe.contentWindow,
      data: {
        type: "colab-preview:api-service",
        frameId,
        reqId: "svc-bin-1",
        method: "POST",
        path: "/v1/voice/audio",
        headers: { "Content-Type": "application/octet-stream" },
        body: "",
        bodyBytes: rawBin,
        requestedNotebookId: "nb-voice-ws",
      },
    });
    await new Promise((r) => setTimeout(r, 20));
    assert.equal(fetchBinaryBodies.length, 1);
    assert.ok(fetchBinaryBodies[0] instanceof Uint8Array, "binary bodyBytes must stay Uint8Array, not JSON object");
    assert.deepEqual(Array.from(fetchBinaryBodies[0]), [1, 2, 3, 255]);

    h.app.destroy();
  } finally {
    globalThis.WebSocket = origGlobalWs;
  }
});

test("Slice 57: LAN browser requires API key unlock via #key-form, skips auto-unlock, and hides desktop open", async () => {
  const h = createStudioHarness({
    routes: baseStudioRoutes({
      "GET /health": {
        status: 200,
        data: {
          build: "studio-v12-lan",
          key_file: "/tmp/.local-inference-key",
          bind_host: "0.0.0.0",
          lan_address: "http://192.168.1.25:8870",
          requires_key: true,
        },
      },
      "POST /api/browser-ticket": ({ headers }) => {
        assert.equal(headers.Authorization, "Bearer lan-secret-key-12345678901234567890");
        return { status: 200, data: { ticket: "tk-lan-1" } };
      },
      "POST /api/browser-claim": ({ headers }) => {
        assert.equal(headers.Authorization, "Bearer tk-lan-1");
        return { status: 200, data: { session: "sess-lan-ok" } };
      },
    }),
  });

  await h.app.boot();
  // Must NOT call /api/ui-session when requires_key is true; shows unlock form & hides desktop open
  assert.equal(h.requests.filter((r) => r.url === "/api/ui-session").length, 0);
  assert.equal(h.$("unlock").hidden, false);
  assert.equal(h.$("controls").hidden, true);
  assert.equal(h.$("desktop").hidden, true);
  assert.equal(h.$("retry-unlock").hidden, true);

  // Paste key and submit #key-form -> unlocks cleanly!
  h.$("key-input").value = "lan-secret-key-12345678901234567890";
  await h.$("key-form").dispatchEvent({ type: "submit", preventDefault() {} });
  assert.equal(h.sessionStorage.getItem("panelSession"), "sess-lan-ok");
  assert.equal(h.$("unlock").hidden, true);
  assert.equal(h.$("controls").hidden, false);
  assert.equal(h.$("key-input").value, "");

  h.app.destroy();
});

test("Slice 58: preview-sandbox trusts private LAN host origins and configured public tunnel origins under sandbox='allow-scripts'", async () => {
  const sandboxHtml = fs.readFileSync(path.join(ROOT, "web", "preview-sandbox.html"), "utf8");
  const m = sandboxHtml.match(/function isPrivateLanHostname[\s\S]*?function isTrustedStudioOrigin[\s\S]*?\n      \}/);
  assert.ok(m, "expected isTrustedStudioOrigin helper in preview-sandbox.html");
  const makeChecker = (expectedStudioHost = "", allowOpenHost = false) =>
    new Function(
      "location",
      "expectedStudioHost",
      "allowOpenHost",
      `${m[0]}\nreturn { isTrustedStudioOrigin };`
    )({ origin: "null", hostname: "" }, expectedStudioHost, allowOpenHost);

  const lanChecker = makeChecker("", false);
  assert.equal(lanChecker.isTrustedStudioOrigin("http://127.0.0.1:8870"), true);
  assert.equal(lanChecker.isTrustedStudioOrigin("http://172.20.10.3:8870"), true);
  assert.equal(lanChecker.isTrustedStudioOrigin("http://192.168.3.120:8870"), true);
  assert.equal(lanChecker.isTrustedStudioOrigin("http://10.0.0.5:8870"), true);
  assert.equal(lanChecker.isTrustedStudioOrigin("http://100.88.1.2:8870"), true);
  assert.equal(lanChecker.isTrustedStudioOrigin("https://macbook.local:8870"), true);
  assert.equal(lanChecker.isTrustedStudioOrigin("https://evil.example.com"), false);
  assert.equal(lanChecker.isTrustedStudioOrigin("http://8.8.8.8:8870"), false);

  const tunnelChecker = makeChecker("my-studio.trycloudflare.com", false);
  assert.equal(tunnelChecker.isTrustedStudioOrigin("https://my-studio.trycloudflare.com"), true);
  assert.equal(tunnelChecker.isTrustedStudioOrigin("https://evil.example.com"), false);

  const openChecker = makeChecker("my-studio.trycloudflare.com", true);
  assert.equal(openChecker.isTrustedStudioOrigin("https://any-tunnel.example.com"), true);
  assert.equal(openChecker.isTrustedStudioOrigin("javascript:alert(1)"), false);
});

test("Slice 59: preview-sandbox injects mobile viewport meta into stage documents lacking one", async () => {
  const sandboxHtml = fs.readFileSync(path.join(ROOT, "web", "preview-sandbox.html"), "utf8");
  assert.ok(
    sandboxHtml.includes('<meta name=\\"viewport\\" content=\\"width=device-width, initial-scale=1\\">'),
    "buildStageDocument should inject mobile viewport meta when preview HTML omits it"
  );
});









