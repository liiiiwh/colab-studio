import fs from "node:fs";
import path from "node:path";
import {
  VERSION,
  ModelRuntime,
  SettingsManager,
  SessionManager,
  DefaultResourceLoader,
  createAgentSession,
} from "@earendil-works/pi-coding-agent";

const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh"];
const SUPPORTED_APIS = [
  "openai-completions",
  "openai-responses",
  "anthropic-messages",
  "google-generative-ai",
];
const SAFE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const DEFAULT_CUSTOM_CONTEXT_WINDOW = 128000;
const DEFAULT_CUSTOM_MAX_TOKENS = 16384;
const MIN_CONTEXT_WINDOW = 1024;
const MAX_CONTEXT_WINDOW = 10000000;
const MIN_MAX_TOKENS = 256;
const MAX_MAX_TOKENS = 2000000;

function parseTokenLimit(raw, fieldLabel, minVal, maxVal) {
  if (raw === undefined) return { provided: false, value: undefined };
  if (raw === null || raw === "") return { provided: true, value: null };
  if (typeof raw === "boolean") {
    return { ok: false, error: `${fieldLabel} must be an integer between ${minVal} and ${maxVal}.` };
  }
  const num = Number(raw);
  if (!Number.isFinite(num) || num < minVal || num > maxVal) {
    return { ok: false, error: `${fieldLabel} must be between ${minVal} and ${maxVal}.` };
  }
  return { provided: true, value: Math.round(num) };
}

function isEmptyProviderEntry(entry) {
  if (!entry || typeof entry !== "object") return true;
  const hasModels = Array.isArray(entry.models) && entry.models.length > 0;
  const hasOverrides =
    entry.modelOverrides && typeof entry.modelOverrides === "object" && Object.keys(entry.modelOverrides).length > 0;
  const hasHeaders = entry.headers && typeof entry.headers === "object" && Object.keys(entry.headers).length > 0;
  const hasCompat = entry.compat && typeof entry.compat === "object" && Object.keys(entry.compat).length > 0;
  return (
    !hasModels &&
    !hasOverrides &&
    !hasHeaders &&
    !hasCompat &&
    !entry.baseUrl &&
    !entry.apiKey &&
    !entry.oauth &&
    entry.authHeader === undefined
  );
}

function readJsonFile(filePath, fallback) {
  try {
    if (!fs.existsSync(filePath)) return fallback;
    const parsed = JSON.parse(fs.readFileSync(filePath, "utf8"));
    return parsed && typeof parsed === "object" ? parsed : fallback;
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(filePath, obj, mode = 0o600) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmp = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(tmp, JSON.stringify(obj, null, 2) + "\n", { encoding: "utf8", mode });
  fs.renameSync(tmp, filePath);
}

function ensureAgentDir(agentDir) {
  if (typeof agentDir !== "string" || !agentDir.trim()) {
    throw new Error("Missing agent_dir");
  }
  const resolved = path.resolve(agentDir);
  fs.mkdirSync(resolved, { recursive: true });
  return resolved;
}

function sanitizeCustomProviderForView(id, cfg) {
  if (!cfg || typeof cfg !== "object") return null;
  const models = Array.isArray(cfg.models)
    ? cfg.models
        .filter((m) => m && typeof m === "object" && typeof m.id === "string")
        .map((m) => ({
          id: m.id,
          name: m.name || m.id,
          api: m.api || null,
          baseUrl: m.baseUrl || null,
          reasoning: Boolean(m.reasoning),
          contextWindow: typeof m.contextWindow === "number" ? m.contextWindow : 128000,
          maxTokens: typeof m.maxTokens === "number" ? m.maxTokens : 16384,
        }))
    : [];
  return {
    id,
    name: cfg.name || id,
    baseUrl: cfg.baseUrl || "",
    api: cfg.api || "openai-completions",
    authHeader: Boolean(cfg.authHeader),
    hasApiKey: Boolean(cfg.apiKey),
    models,
  };
}

async function buildCatalog(agentDir) {
  const authPath = path.join(agentDir, "auth.json");
  const modelsPath = path.join(agentDir, "models.json");
  const settingsManager = SettingsManager.create(agentDir, agentDir);
  const modelRuntime = await ModelRuntime.create({
    authPath,
    modelsPath,
    allowModelNetwork: false,
  });

  const rawAuth = readJsonFile(authPath, {});
  const rawModels = readJsonFile(modelsPath, {});
  const rawProviders =
    rawModels && typeof rawModels.providers === "object" && rawModels.providers
      ? rawModels.providers
      : {};
  const hasAnyModelOverrides = Object.values(rawProviders).some(
    (cfg) => cfg && typeof cfg === "object" && cfg.modelOverrides && Object.keys(cfg.modelOverrides).length > 0
  );
  const baseRuntime = hasAnyModelOverrides
    ? await ModelRuntime.create({ allowModelNetwork: false })
    : null;

  const providers = [];
  const configuredProviders = [];

  for (const prov of modelRuntime.getProviders()) {
    const pid = prov.id;
    const status = modelRuntime.getProviderAuthStatus(pid) || {};
    const hasStoredKey = Boolean(rawAuth[pid] && rawAuth[pid].key);
    const customCfg = rawProviders[pid] || null;
    const isCustom = Boolean(customCfg && customCfg.baseUrl && customCfg.models);
    const configured = Boolean(
      modelRuntime.hasConfiguredAuth(pid) ||
        status.configured ||
        hasStoredKey ||
        (customCfg && customCfg.apiKey)
    );
    if (configured) {
      configuredProviders.push(pid);
    }
    const models = modelRuntime.getModels(pid).map((m) => {
      const overrideObj =
        customCfg && customCfg.modelOverrides && typeof customCfg.modelOverrides === "object"
          ? customCfg.modelOverrides[m.id] || null
          : null;
      const baseModel = !isCustom && overrideObj && baseRuntime ? baseRuntime.getModel(pid, m.id) : null;
      const ctxWin = typeof m.contextWindow === "number" ? m.contextWindow : null;
      const maxTok = typeof m.maxTokens === "number" ? m.maxTokens : null;
      const defaultCtxWin = isCustom
        ? DEFAULT_CUSTOM_CONTEXT_WINDOW
        : typeof baseModel?.contextWindow === "number"
          ? baseModel.contextWindow
          : ctxWin;
      const defaultMaxTok = isCustom
        ? DEFAULT_CUSTOM_MAX_TOKENS
        : typeof baseModel?.maxTokens === "number"
          ? baseModel.maxTokens
          : maxTok;
      const hasOverride = isCustom
        ? (ctxWin !== null && ctxWin !== DEFAULT_CUSTOM_CONTEXT_WINDOW) ||
          (maxTok !== null && maxTok !== DEFAULT_CUSTOM_MAX_TOKENS)
        : Boolean(
            overrideObj &&
              (typeof overrideObj.contextWindow === "number" || typeof overrideObj.maxTokens === "number")
          );
      return {
        id: m.id,
        name: m.name || m.id,
        api: m.api || null,
        reasoning: Boolean(m.reasoning),
        context_window: ctxWin,
        max_tokens: maxTok,
        default_context_window: defaultCtxWin,
        default_max_tokens: defaultMaxTok,
        has_override: hasOverride,
      };
    });

    providers.push({
      id: pid,
      name: prov.name || (customCfg && customCfg.name) || pid,
      configured,
      has_stored_key: hasStoredKey || Boolean(customCfg && customCfg.apiKey),
      is_custom: isCustom,
      base_url: (customCfg && customCfg.baseUrl) || "",
      api: (customCfg && customCfg.api) || (models[0] && models[0].api) || "",
      models,
    });
  }

  // Sort configured providers first, then alphabetical
  providers.sort((a, b) => {
    if (a.configured !== b.configured) return a.configured ? -1 : 1;
    return a.id.localeCompare(b.id);
  });

  const customProvidersView = {};
  for (const [pid, cfg] of Object.entries(rawProviders)) {
    if (!cfg || typeof cfg !== "object" || (!cfg.baseUrl && !(Array.isArray(cfg.models) && cfg.models.length > 0))) {
      continue;
    }
    const clean = sanitizeCustomProviderForView(pid, cfg);
    if (clean) customProvidersView[pid] = clean;
  }

  const rawSettings = readJsonFile(path.join(agentDir, "settings.json"), {});
  const rawTimeout = Number(rawSettings.chatTimeoutSeconds);
  const chatTimeoutSeconds =
    Number.isFinite(rawTimeout) && rawTimeout >= 0 && rawTimeout <= 86400 ? Math.round(rawTimeout) : 0;

  return {
    ok: true,
    sdk_version: VERSION,
    settings: {
      defaultProvider: settingsManager.getDefaultProvider() || null,
      defaultModel: settingsManager.getDefaultModel() || null,
      defaultThinkingLevel: settingsManager.getDefaultThinkingLevel() || "medium",
      chatTimeoutSeconds,
    },
    thinking_levels: THINKING_LEVELS,
    apis: SUPPORTED_APIS,
    configured_providers: configuredProviders.sort(),
    providers,
    custom_providers: customProvidersView,
    models_error: modelRuntime.getError() || null,
  };
}

async function handleStatus(req) {
  const agentDir = ensureAgentDir(req.agent_dir);
  const cat = await buildCatalog(agentDir);
  return {
    ok: true,
    available: true,
    sdk_version: cat.sdk_version,
    agent_dir: agentDir,
    default_provider: cat.settings.defaultProvider,
    default_model: cat.settings.defaultModel,
    thinking_level: cat.settings.defaultThinkingLevel,
    chat_timeout_seconds: cat.settings.chatTimeoutSeconds,
    configured_providers: cat.configured_providers,
    providers_count: cat.providers.length,
    models_error: cat.models_error,
  };
}

async function handleConfigure(req) {
  const agentDir = ensureAgentDir(req.agent_dir);
  const authPath = path.join(agentDir, "auth.json");
  const modelsPath = path.join(agentDir, "models.json");

  // 1. Update auth.json if provider_auth provided
  if (req.provider_auth && typeof req.provider_auth === "object") {
    const pid = String(req.provider_auth.provider || "").trim();
    if (!pid || !SAFE_ID_RE.test(pid)) {
      return { ok: false, code: "invalid_provider", error: "无效的模型提供商 ID。" };
    }
    const rawAuth = readJsonFile(authPath, {});
    const apiKey = req.provider_auth.api_key;
    if (apiKey === null || apiKey === "") {
      delete rawAuth[pid];
    } else if (typeof apiKey === "string") {
      rawAuth[pid] = { type: "api_key", key: apiKey.trim() };
    }
    writeJsonAtomic(authPath, rawAuth, 0o600);
  }

  // 2. Update models.json if custom_provider or delete_custom_provider provided
  if (typeof req.delete_custom_provider === "string" && req.delete_custom_provider.trim()) {
    const delId = req.delete_custom_provider.trim();
    const rawModels = readJsonFile(modelsPath, { providers: {} });
    if (rawModels.providers && typeof rawModels.providers === "object") {
      delete rawModels.providers[delId];
    }
    writeJsonAtomic(modelsPath, rawModels, 0o600);
  }

  if (req.custom_provider && typeof req.custom_provider === "object") {
    const cp = req.custom_provider;
    const pid = String(cp.id || "").trim();
    if (!pid || !SAFE_ID_RE.test(pid)) {
      return { ok: false, code: "invalid_provider", error: "自定义提供商 ID 仅支持字母、数字、点、连字符和下划线。" };
    }
    const baseUrl = String(cp.baseUrl || "").trim();
    if (baseUrl && !/^https?:\/\//i.test(baseUrl)) {
      return { ok: false, code: "invalid_base_url", error: "Base URL 须以 http:// 或 https:// 开头。" };
    }
    const rawModels = readJsonFile(modelsPath, {});
    if (!rawModels.providers || typeof rawModels.providers !== "object") {
      rawModels.providers = {};
    }
    const prev = rawModels.providers[pid] || {};
    const entry = { ...prev };
    if (cp.name) entry.name = String(cp.name).trim();
    if (baseUrl) entry.baseUrl = baseUrl;
    if (cp.api && SUPPORTED_APIS.includes(cp.api)) {
      entry.api = cp.api;
    } else if (!entry.api) {
      entry.api = "openai-completions";
    }
    if (typeof cp.authHeader === "boolean") {
      entry.authHeader = cp.authHeader;
    }
    if (typeof cp.apiKey === "string") {
      if (cp.apiKey.trim()) {
        entry.apiKey = cp.apiKey.trim();
      } else if (cp.clearApiKey) {
        delete entry.apiKey;
      }
    }
    if (Array.isArray(cp.models)) {
      const cleanedModels = [];
      for (const item of cp.models) {
        if (!item || typeof item !== "object") continue;
        const mid = String(item.id || "").trim();
        if (!mid) continue;
        cleanedModels.push({
          id: mid,
          name: String(item.name || mid).trim(),
          reasoning: Boolean(item.reasoning),
          input: ["text", "image"],
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
          contextWindow:
            Number(item.contextWindow) >= MIN_CONTEXT_WINDOW && Number(item.contextWindow) <= MAX_CONTEXT_WINDOW
              ? Math.round(Number(item.contextWindow))
              : DEFAULT_CUSTOM_CONTEXT_WINDOW,
          maxTokens:
            Number(item.maxTokens) >= MIN_MAX_TOKENS && Number(item.maxTokens) <= MAX_MAX_TOKENS
              ? Math.round(Number(item.maxTokens))
              : DEFAULT_CUSTOM_MAX_TOKENS,
        });
      }
      if (cleanedModels.length > 0) {
        entry.models = cleanedModels;
      }
    }
    rawModels.providers[pid] = entry;
    writeJsonAtomic(modelsPath, rawModels, 0o600);
  }

  // 2b. Update per-model contextWindow / maxTokens limits (custom model or built-in modelOverrides)
  const cwParsed = parseTokenLimit(req.context_window, "Context window", MIN_CONTEXT_WINDOW, MAX_CONTEXT_WINDOW);
  if (cwParsed.ok === false) {
    return { ok: false, code: "invalid_pi_config", error: cwParsed.error };
  }
  const mtParsed = parseTokenLimit(req.max_tokens, "Max output tokens", MIN_MAX_TOKENS, MAX_MAX_TOKENS);
  if (mtParsed.ok === false) {
    return { ok: false, code: "invalid_pi_config", error: mtParsed.error };
  }
  if (
    cwParsed.provided &&
    mtParsed.provided &&
    cwParsed.value !== null &&
    mtParsed.value !== null &&
    mtParsed.value > cwParsed.value
  ) {
    return {
      ok: false,
      code: "invalid_pi_config",
      error: "Max output tokens cannot exceed context window.",
    };
  }

  const settingsPath = path.join(agentDir, "settings.json");
  const prevSettings = readJsonFile(settingsPath, {});

  if (cwParsed.provided || mtParsed.provided) {
    const targetProvider =
      (typeof req.default_provider === "string" && req.default_provider.trim()) ||
      (typeof prevSettings.defaultProvider === "string" && prevSettings.defaultProvider.trim()) ||
      "";
    const targetModel =
      (typeof req.default_model === "string" && req.default_model.trim()) ||
      (typeof prevSettings.defaultModel === "string" && prevSettings.defaultModel.trim()) ||
      "";
    if (!targetProvider || !targetModel) {
      return {
        ok: false,
        code: "invalid_pi_config",
        error: "Select a provider and model before configuring context window or max output tokens.",
      };
    }

    const rawModels = readJsonFile(modelsPath, {});
    if (!rawModels.providers || typeof rawModels.providers !== "object") {
      rawModels.providers = {};
    }
    const existingProv =
      rawModels.providers[targetProvider] && typeof rawModels.providers[targetProvider] === "object"
        ? { ...rawModels.providers[targetProvider] }
        : {};
    const customList = Array.isArray(existingProv.models) ? existingProv.models : null;
    const customIdx = customList
      ? customList.findIndex((m) => m && typeof m === "object" && m.id === targetModel)
      : -1;

    if (customIdx >= 0) {
      const updatedModels = customList.map((m, idx) => {
        if (idx !== customIdx) return m;
        const nextModel = { ...m };
        if (cwParsed.provided) {
          nextModel.contextWindow = cwParsed.value === null ? DEFAULT_CUSTOM_CONTEXT_WINDOW : cwParsed.value;
        }
        if (mtParsed.provided) {
          nextModel.maxTokens = mtParsed.value === null ? DEFAULT_CUSTOM_MAX_TOKENS : mtParsed.value;
        }
        return nextModel;
      });
      const nextCtx = updatedModels[customIdx].contextWindow;
      const nextMax = updatedModels[customIdx].maxTokens;
      if (typeof nextCtx === "number" && typeof nextMax === "number" && nextMax > nextCtx) {
        return {
          ok: false,
          code: "invalid_pi_config",
          error: `Max output tokens (${nextMax}) cannot exceed context window (${nextCtx}).`,
        };
      }
      existingProv.models = updatedModels;
      if (existingProv.modelOverrides && typeof existingProv.modelOverrides === "object") {
        const nextOverrides = { ...existingProv.modelOverrides };
        delete nextOverrides[targetModel];
        if (Object.keys(nextOverrides).length > 0) {
          existingProv.modelOverrides = nextOverrides;
        } else {
          delete existingProv.modelOverrides;
        }
      }
      rawModels.providers[targetProvider] = existingProv;
      writeJsonAtomic(modelsPath, rawModels, 0o600);
    } else {
      const baseRuntime = await ModelRuntime.create({ allowModelNetwork: false });
      const baseModel = baseRuntime.getModel(targetProvider, targetModel);
      const prevOverrides =
        existingProv.modelOverrides && typeof existingProv.modelOverrides === "object"
          ? { ...existingProv.modelOverrides }
          : {};
      const prevModelOverride =
        prevOverrides[targetModel] && typeof prevOverrides[targetModel] === "object"
          ? { ...prevOverrides[targetModel] }
          : {};

      const nextCtxEffective = cwParsed.provided
        ? cwParsed.value === null
          ? baseModel?.contextWindow ?? null
          : cwParsed.value
        : prevModelOverride.contextWindow ?? baseModel?.contextWindow ?? null;
      const nextMaxEffective = mtParsed.provided
        ? mtParsed.value === null
          ? baseModel?.maxTokens ?? null
          : mtParsed.value
        : prevModelOverride.maxTokens ?? baseModel?.maxTokens ?? null;

      if (
        typeof nextCtxEffective === "number" &&
        typeof nextMaxEffective === "number" &&
        nextMaxEffective > nextCtxEffective
      ) {
        return {
          ok: false,
          code: "invalid_pi_config",
          error: `Max output tokens (${nextMaxEffective}) cannot exceed context window (${nextCtxEffective}).`,
        };
      }

      if (cwParsed.provided) {
        if (cwParsed.value === null || (baseModel && cwParsed.value === baseModel.contextWindow)) {
          delete prevModelOverride.contextWindow;
        } else {
          prevModelOverride.contextWindow = cwParsed.value;
        }
      }
      if (mtParsed.provided) {
        if (mtParsed.value === null || (baseModel && mtParsed.value === baseModel.maxTokens)) {
          delete prevModelOverride.maxTokens;
        } else {
          prevModelOverride.maxTokens = mtParsed.value;
        }
      }

      if (Object.keys(prevModelOverride).length > 0) {
        prevOverrides[targetModel] = prevModelOverride;
      } else {
        delete prevOverrides[targetModel];
      }
      if (Object.keys(prevOverrides).length > 0) {
        existingProv.modelOverrides = prevOverrides;
      } else {
        delete existingProv.modelOverrides;
      }
      if (isEmptyProviderEntry(existingProv)) {
        delete rawModels.providers[targetProvider];
      } else {
        rawModels.providers[targetProvider] = existingProv;
      }
      writeJsonAtomic(modelsPath, rawModels, 0o600);
    }
  }

  // 3. Update settings.json via SettingsManager (preserving/updating chatTimeoutSeconds)
  const prevTimeout = prevSettings.chatTimeoutSeconds;
  let nextTimeout = prevTimeout;
  if (req.chat_timeout_seconds !== undefined && req.chat_timeout_seconds !== null) {
    const parsedTimeout = Number(req.chat_timeout_seconds);
    if (!Number.isFinite(parsedTimeout) || parsedTimeout < 0 || parsedTimeout > 86400) {
      return { ok: false, code: "invalid_pi_config", error: "Timeout must be between 0 and 86400 seconds (0 = unlimited)." };
    }
    nextTimeout = Math.round(parsedTimeout);
  }
  const settingsManager = SettingsManager.create(agentDir, agentDir);
  if (
    typeof req.default_provider === "string" &&
    req.default_provider.trim() &&
    typeof req.default_model === "string" &&
    req.default_model.trim()
  ) {
    settingsManager.setDefaultModelAndProvider(req.default_provider.trim(), req.default_model.trim());
  }
  if (typeof req.default_thinking_level === "string" && THINKING_LEVELS.includes(req.default_thinking_level)) {
    settingsManager.setDefaultThinkingLevel(req.default_thinking_level);
  }
  await settingsManager.flush();
  if (nextTimeout !== undefined) {
    const flushedSettings = readJsonFile(settingsPath, {});
    if (flushedSettings.chatTimeoutSeconds !== nextTimeout) {
      flushedSettings.chatTimeoutSeconds = nextTimeout;
      writeJsonAtomic(settingsPath, flushedSettings, 0o600);
    }
  }

  return await buildCatalog(agentDir);
}

async function callStudioApi(studioApi, method, apiPath, body = null) {
  const url = `${studioApi.base_url.replace(/\/+$/, "")}${apiPath}`;
  const headers = { Authorization: `Bearer ${studioApi.token}` };
  let payload;
  if (body !== null && body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  const resp = await fetch(url, { method, headers, body: payload });
  const raw = await resp.text();
  let data = null;
  try {
    data = raw ? JSON.parse(raw) : {};
  } catch {
    data = { raw: raw.slice(0, 1500) };
  }
  if (!resp.ok) {
    const msg = (data && (data.error || data.detail)) || `HTTP ${resp.status}`;
    const rawDetail = data && data.detail !== undefined && data.detail !== null ? data.detail : undefined;
    const detail =
      rawDetail === undefined
        ? undefined
        : typeof rawDetail === "string"
          ? rawDetail
          : JSON.stringify(rawDetail);
    return {
      ok: false,
      status: resp.status,
      code: data && data.code ? String(data.code) : undefined,
      error: String(msg),
      detail,
    };
  }
  return { ok: true, status: resp.status, data };
}

function toolResult(obj) {
  const text = JSON.stringify(obj, null, 2);
  const capped = text.length > 24000 ? text.slice(0, 24000) + "\n...[truncated]" : text;
  return { content: [{ type: "text", text: capped }], details: {} };
}

function emitEvent(obj) {
  try {
    process.stderr.write("PI_EVENT " + JSON.stringify(obj) + "\n");
  } catch {
    // Ignore closed stderr pipe
  }
}

function buildStudioTools(studioApi, tracker, { allowGpuTest = true } = {}) {
  const run = async (name, fn, detail = "") => {
    emitEvent({ type: "tool_start", tool: name, detail: String(detail || "").slice(0, 120) });
    try {
      const out = await fn();
      const ok = out.ok !== false;
      tracker.tool_calls.push({ tool: name, ok });
      emitEvent({
        type: "tool_end",
        tool: name,
        ok,
        error: ok ? undefined : String(out.error || "").slice(0, 200),
      });
      return toolResult(out);
    } catch (err) {
      const msg = err && err.message ? String(err.message) : String(err);
      tracker.tool_calls.push({ tool: name, ok: false, error: msg.slice(0, 200) });
      emitEvent({ type: "tool_end", tool: name, ok: false, error: msg.slice(0, 200) });
      return toolResult({ ok: false, error: msg });
    }
  };

  return [
    {
      name: "search_huggingface_models",
      label: "Search Hugging Face Models",
      description: "Search Hugging Face Hub models ranked by downloads, likes, or trendingScore.",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "Search keywords (e.g. 'Minimax H3', 'Wan2.1 video', 'Qwen3')" },
          pipeline_tag: { type: "string", description: "Optional HF pipeline_tag (e.g. 'text-to-video', 'image-to-video', 'text-generation', 'text-to-image')" },
          sort: { type: "string", enum: ["downloads", "likes", "trendingScore", "lastModified"] },
          limit: { type: "number", description: "Max results (1-20, default 8)" },
        },
        required: ["query"],
      },
      async execute(_id, params) {
        return run("search_huggingface_models", () =>
          callStudioApi(studioApi, "POST", "/api/models/search", {
            query: params.query,
            pipeline_tag: params.pipeline_tag || null,
            sort: params.sort || "downloads",
            limit: params.limit || 8,
          }),
          params.query
        );
      },
    },
    {
      name: "fetch_model_docs",
      label: "Fetch Model Docs",
      description: "Fetch Hugging Face model metadata (including gated/private flags), README.md, config/model_index excerpt, prioritized siblings, and linked GitHub README.",
      parameters: {
        type: "object",
        properties: {
          repo: { type: "string", description: "Hugging Face repo ID or URL (e.g. 'org/model')" },
        },
        required: ["repo"],
      },
      async execute(_id, params) {
        return run("fetch_model_docs", () =>
          callStudioApi(studioApi, "POST", "/api/models/docs", { repo: params.repo }),
          params.repo
        );
      },
    },
    {
      name: "inspect_hf_file",
      label: "Inspect HF File",
      description: "Inspect a specific file inside a Hugging Face repo without downloading weights: reads .safetensors headers via HTTP Range (tensor count, dtypes, prefixes, block-0 keys, shapes, scale suffixes), parses *.safetensors.index.json weight maps, or reads text/JSON/YAML/Python files (e.g. model_index.json, transformer/config.json, workflow JSONs).",
      parameters: {
        type: "object",
        properties: {
          repo: { type: "string", description: "Hugging Face repo ID or URL (e.g. 'org/model')" },
          path: { type: "string", description: "File path inside the repo (e.g. 'model_index.json', 'transformer/config.json', 'split/diffusion_models/model.safetensors')" },
          revision: { type: "string", description: "Optional git ref/commit SHA (default main)" },
          key_prefix: { type: "string", description: "Optional tensor key prefix/substring filter for .safetensors or .index.json" },
          limit: { type: "number", description: "Max sample keys to return (default 80, max 200)" },
        },
        required: ["repo", "path"],
      },
      async execute(_id, params) {
        return run(
          "inspect_hf_file",
          () =>
            callStudioApi(studioApi, "POST", "/api/models/file", {
              repo: params.repo,
              path: params.path,
              revision: params.revision || null,
              key_prefix: params.key_prefix || null,
              limit: params.limit || 80,
            }),
          `${params.repo}:${params.path}`
        );
      },
    },
    {
      name: "compare_hf_weights",
      label: "Compare HF Weights",
      description: "Dry-run tensor key mapping between a source checkpoint (.safetensors or .safetensors.index.json) and a target Diffusers/Transformers weight index or .safetensors file via HTTP Range reads. Returns exact matched/missing/unused counts, scale counts, and shape mismatches so you can verify 100% key coverage before touching any GPU.",
      parameters: {
        type: "object",
        properties: {
          source_repo: { type: "string", description: "Source HF repo ID" },
          source_path: { type: "string", description: "Source .safetensors or .safetensors.index.json path" },
          target_repo: { type: "string", description: "Target HF repo ID (e.g. Diffusers base repo)" },
          target_path: { type: "string", description: "Target .safetensors.index.json or .safetensors path (e.g. 'transformer/diffusion_pytorch_model.safetensors.index.json')" },
          rename_rules: {
            type: "array",
            description: "Sequential key rename rules applied to source keys after strip_prefixes",
            items: {
              type: "object",
              properties: {
                from: { type: "string" },
                to: { type: "string" },
                mode: { type: "string", enum: ["prefix", "replace", "suffix", "regex"] },
              },
              required: ["from", "to"],
            },
          },
          strip_prefixes: { type: "array", items: { type: "string" }, description: "Optional leading prefixes to strip from source keys" },
          scale_suffixes: { type: "array", items: { type: "string" }, description: "Optional scale tensor suffixes (e.g. ['.weight_scale'])" },
          limit: { type: "number", description: "Max missing/unused sample keys (default 30)" },
        },
        required: ["source_repo", "source_path", "target_repo", "target_path"],
      },
      async execute(_id, params) {
        return run(
          "compare_hf_weights",
          () =>
            callStudioApi(studioApi, "POST", "/api/models/compare-weights", {
              source_repo: params.source_repo,
              source_path: params.source_path,
              target_repo: params.target_repo,
              target_path: params.target_path,
              rename_rules: params.rename_rules || null,
              strip_prefixes: params.strip_prefixes || null,
              scale_suffixes: params.scale_suffixes || null,
              limit: params.limit || 30,
            }),
          `${params.source_repo} -> ${params.target_repo}`
        );
      },
    },
    {
      name: "inspect_github_file",
      label: "Inspect GitHub File",
      description: "Browse a public GitHub repo directory or read/search a source file (e.g. huggingface/diffusers, huggingface/transformers, sgl-project/sglang, ultralytics/ultralytics, or a model's official GitHub repo) to verify exact class names, pipeline modules, __call__ signatures, and official inference code before writing scripts.",
      parameters: {
        type: "object",
        properties: {
          repo: { type: "string", description: "GitHub owner/repo or URL (e.g. 'huggingface/diffusers')" },
          path: { type: "string", description: "Directory or file path inside the repo (empty for repo root)" },
          ref: { type: "string", description: "Optional git branch, tag, or commit SHA (default 'HEAD', e.g. 'v0.43.0')" },
          search: { type: "string", description: "Optional case-insensitive substring to filter directory entries or search inside the file (returns matching lines with ±3 lines context)" },
          start_line: { type: "number", description: "Optional 1-indexed start line for file slicing" },
          end_line: { type: "number", description: "Optional 1-indexed end line for file slicing" },
        },
        required: ["repo"],
      },
      async execute(_id, params) {
        return run(
          "inspect_github_file",
          () =>
            callStudioApi(studioApi, "POST", "/api/github/inspect", {
              repo: params.repo,
              path: params.path || "",
              ref: params.ref || null,
              search: params.search || null,
              start_line: params.start_line ?? null,
              end_line: params.end_line ?? null,
            }),
          `${params.repo}${params.path ? `:${params.path}` : ""}`
        );
      },
    },
    {
      name: "probe_warm_runtime",
      label: "Probe Warm Runtime",
      description: "Run a fast (<= 30s) read-only Python diagnostic snippet directly inside an ALREADY-WARM, idle Colab GPU kernel for a Notebook (never allocates or releases a GPU). Exposes live `STATE` dict so you can inspect installed library versions, exact class/module paths (`dir(...)`), `inspect.signature(...)`, GPU memory, or staged files in 1 second instead of guessing.",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string", description: "Target Notebook ID that already has a warm GPU runtime" },
          code: { type: "string", description: "Short diagnostic Python code (<= 8 KiB) that prints the facts you need" },
          timeout: { type: "number", description: "Timeout in seconds (default 30, max 45)" },
        },
        required: ["notebook_id", "code"],
      },
      async execute(_id, params) {
        return run(
          "probe_warm_runtime",
          () =>
            callStudioApi(studioApi, "POST", "/api/runtime/probe", {
              notebook_id: params.notebook_id,
              code: params.code,
              timeout: params.timeout || 30,
            }),
          params.notebook_id
        );
      },
    },
    {
      name: "get_runtime_status",
      label: "Get Runtime Status",
      description: "Inspect warm Colab GPU runtime, active Google Colab assignments, keep-alive state, and recovery errors.",
      parameters: {
        type: "object",
        properties: {
          live: { type: "boolean", description: "Query Google Colab live assignments (default true)" },
        },
      },
      async execute(_id, params) {
        const live = params.live === false ? "0" : "1";
        return run("get_runtime_status", () => callStudioApi(studioApi, "GET", `/api/runtime?live=${live}`));
      },
    },
    {
      name: "list_jobs",
      label: "List Jobs",
      description: "List recent Colab jobs with status, runner, model, notebook_id, error, and HUD metrics.",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string", description: "Optional Notebook ID filter" },
          limit: { type: "number", description: "Max jobs to return (default 15)" },
        },
      },
      async execute(_id, params) {
        return run("list_jobs", async () => {
          const res = await callStudioApi(studioApi, "GET", "/api/jobs");
          if (!res.ok) return res;
          let rows = Array.isArray(res.data.jobs) ? res.data.jobs : [];
          if (params.notebook_id) {
            rows = rows.filter((j) => j.notebook_id === params.notebook_id);
          }
          const lim = Math.max(1, Math.min(Number(params.limit) || 15, 30));
          return {
            ok: true,
            active_id: res.data.active_id,
            warm_runtime: res.data.warm_runtime,
            jobs: rows.slice(0, lim).map((j) => ({
              id: j.id,
              notebook_id: j.notebook_id,
              status: j.status,
              phase: j.phase,
              model: j.model_label || j.model,
              runner: j.runner,
              gpu: j.gpu,
              error: j.error,
              error_code: j.error_code,
              hud: j.hud,
              drive_output_dir: j.drive_output_dir,
              created_at: j.created_at,
              finished_at: j.finished_at,
            })),
          };
        });
      },
    },
    {
      name: "get_job_logs",
      label: "Get Job Logs",
      description: "Read full redacted runtime logs, stages, HUD metrics, and error traceback for a specific Colab job.",
      parameters: {
        type: "object",
        properties: {
          job_id: { type: "string", description: "32-char hex job ID from list_jobs" },
        },
        required: ["job_id"],
      },
      async execute(_id, params) {
        return run("get_job_logs", async () => {
          const jid = String(params?.job_id || "").trim();
          if (!/^[0-9a-f]{32}$/.test(jid)) {
            return {
              ok: false,
              code: "invalid_job_id",
              error: `Invalid job_id "${jid}". Use a 32-character hex job ID returned by list_jobs (ephemeral interact-* IDs are not job logs).`,
            };
          }
          const res = await callStudioApi(studioApi, "GET", `/api/jobs/${encodeURIComponent(jid)}`);
          if (!res.ok) return res;
          const j = res.data;
          const rawArts = (j.result && Array.isArray(j.result.artifacts) ? j.result.artifacts : null) || (Array.isArray(j.artifacts) ? j.artifacts : []);
          const artifacts = rawArts.map((a) => ({
            name: a.name,
            mime: a.mime,
            kind: a.kind,
            size: a.size,
          }));
          const rawResultText = j.result && typeof j.result.text === "string" ? j.result.text : "";
          return {
            ok: true,
            id: j.id,
            notebook_id: j.notebook_id,
            status: j.status,
            runner: j.runner,
            model: j.model_label || j.model,
            spec: j.spec,
            gpu: j.gpu,
            stages: j.stages,
            hud: j.hud,
            error: j.error,
            error_code: j.error_code,
            error_detail: j.error_detail,
            drive_output_dir: j.drive_output_dir,
            artifacts,
            result_text_preview: rawResultText ? rawResultText.slice(0, 2000) : "",
            logs: Array.isArray(j.logs) ? j.logs.slice(-120) : [],
          };
        });
      },
    },
    {
      name: "list_notebooks",
      label: "List Notebooks",
      description: "List all saved Notebooks (id, title, kind, model, runner, recommended_gpu, recommended_shape, min_vram_gb, updated_at).",
      parameters: { type: "object", properties: {} },
      async execute() {
        return run("list_notebooks", async () => {
          const res = await callStudioApi(studioApi, "GET", "/api/notebooks");
          if (!res.ok) return res;
          const nbs = Array.isArray(res.data.notebooks) ? res.data.notebooks : [];
          return {
            ok: true,
            notebooks: nbs.map((n) => ({
              id: n.id,
              title: n.title,
              kind: n.kind,
              model: n.model,
              runner: n.runner,
              recommended_gpu: n.recommended_gpu,
              recommended_shape: n.recommended_shape,
              min_vram_gb: n.min_vram_gb,
              description: n.description,
              updated_at: n.updated_at,
            })),
          };
        });
      },
    },
    {
      name: "get_notebook",
      label: "Get Notebook",
      description: "Read a Notebook's full configuration including load_code, run_code, extra_packages, ui_schema, parameters, and api_example.",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string", description: "Target Notebook ID" },
        },
        required: ["notebook_id"],
      },
      async execute(_id, params) {
        return run("get_notebook", async () => {
          const res = await callStudioApi(studioApi, "GET", `/api/notebooks/${encodeURIComponent(params.notebook_id)}`);
          if (!res.ok) return res;
          const nb = res.data && res.data.notebook ? { ...res.data.notebook } : res.data;
          if (nb && typeof nb === "object") {
            delete nb.chat_history;
          }
          return {
            ok: true,
            notebook: nb,
            studio_origin: res.data?.studio_origin || studioApi?.base_url || "",
            key_file: res.data?.key_file || "",
            service_base_url: res.data?.service_base_url || "",
            openai_base_url: res.data?.openai_base_url || "",
          };
        }, params.notebook_id);
      },
    },
    {
      name: "create_notebook",
      label: "Create Notebook",
      description: "Create a new Notebook (validated and synced to Drive). Platform handles Drive/GPU/keep-alive/tokens: never write drive.mount, /content/drive paths, or platform UI/API fields.",
      parameters: {
        type: "object",
        properties: {
          title: { type: "string" },
          description: { type: "string" },
          kind: { type: "string", enum: ["inference", "training", "finetune", "custom"] },
          model: { type: "string" },
          revision: { type: "string" },
          runner: { type: "string", enum: ["transformers", "sglang", "ultralytics", "diffusers", "custom"] },
          recommended_gpu: { type: "string", description: "AUTO or any available Colab GPU accelerator (e.g. T4, L4, A100, H100, G4, or newly added Colab GPUs)" },
          recommended_shape: { type: "string", enum: ["SHAPE_STANDARD", "SHAPE_HIGHMEM"] },
          min_vram_gb: { type: "integer", description: "Minimum GPU VRAM required in GB (e.g., 16, 24, 40, 80)" },
          extra_packages: { type: "array", items: { type: "string" } },
          trust_remote_code: { type: "boolean" },
          load_parameters: { type: "object" },
          default_parameters: { type: "object" },
          load_code: { type: "string" },
          run_code: { type: "string" },
          ui_schema: {
            type: "object",
            description: "UI form inputs, HUD metrics, output_type, optional notes, and optional preview_html (sandboxed interactive HTML/JS/3D/Canvas/SVG renderer receiving colab-studio:render events with blob: artifact URLs).",
          },
          api_example: {
            type: "string",
            description:
              "Ready-to-run external local 127.0.0.1 API examples. For ANY Notebook running an HTTP service in the VM (STATE['service_url'] — FastAPI, ComfyUI, Gradio, Whisper, TTS, vLLM, SGLang, Ollama, custom server, etc.), document the REAL non-blocking service proxy URLs (<service_base_url>/<route> from get_notebook) with curl/Python examples and Authorization: Bearer ${KEY} (never hardcode secrets). For pure batch scripts without an HTTP server, document POST <studio_origin>/api/notebooks/<id>/run.",
          },
        },
        required: ["title", "runner"],
      },
      async execute(_id, params) {
        return run("create_notebook", async () => {
          const body = { ...params, auto_adapt: false };
          const res = await callStudioApi(studioApi, "POST", "/api/notebooks", body);
          if (res.ok && res.data && res.data.notebook && res.data.notebook.id) {
            tracker.created_notebook_ids.push(res.data.notebook.id);
            const slim = { ...res.data.notebook };
            delete slim.chat_history;
            res.data = { ...res.data, notebook: slim };
          }
          return res;
        });
      },
    },
    {
      name: "update_notebook",
      label: "Update Notebook",
      description: "Update an existing Notebook's scripts, dependencies, parameters, min_vram_gb, ui_schema, HUD, or pure-business api_example (validated, preflight-checked, and synced to Drive; no drive.mount or /content/drive paths).",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string", description: "Target Notebook ID to update" },
          title: { type: "string" },
          description: { type: "string" },
          kind: { type: "string", enum: ["inference", "training", "finetune", "custom"] },
          model: { type: "string" },
          revision: { type: "string" },
          runner: { type: "string", enum: ["transformers", "sglang", "ultralytics", "diffusers", "custom"] },
          recommended_gpu: { type: "string", description: "AUTO or any available Colab GPU accelerator (e.g. T4, L4, A100, H100, G4, or newly added Colab GPUs)" },
          recommended_shape: { type: "string", enum: ["SHAPE_STANDARD", "SHAPE_HIGHMEM"] },
          min_vram_gb: { type: "integer", description: "Minimum GPU VRAM required in GB (e.g., 16, 24, 40, 80)" },
          extra_packages: { type: "array", items: { type: "string" } },
          trust_remote_code: { type: "boolean" },
          load_parameters: { type: "object" },
          default_parameters: { type: "object" },
          load_code: { type: "string" },
          run_code: { type: "string" },
          ui_schema: {
            type: "object",
            description: "UI form inputs, HUD metrics, output_type, optional notes, and optional preview_html (sandboxed interactive HTML/JS/3D/Canvas/SVG renderer receiving colab-studio:render events with blob: artifact URLs).",
          },
          api_example: {
            type: "string",
            description:
              "Ready-to-run external local 127.0.0.1 API examples. For ANY Notebook running an HTTP service in the VM (STATE['service_url'] — FastAPI, ComfyUI, Gradio, Whisper, TTS, vLLM, SGLang, Ollama, custom server, etc.), document the REAL non-blocking service proxy URLs (<service_base_url>/<route> from get_notebook) with curl/Python examples and Authorization: Bearer ${KEY} (never hardcode secrets). For pure batch scripts without an HTTP server, document POST <studio_origin>/api/notebooks/<id>/run.",
          },
        },
        required: ["notebook_id"],
      },
      async execute(_id, params) {
        return run("update_notebook", async () => {
          const { notebook_id, ...patch } = params;
          const res = await callStudioApi(studioApi, "PUT", `/api/notebooks/${encodeURIComponent(notebook_id)}`, patch);
          if (res.ok && res.data && res.data.notebook && res.data.notebook.id) {
            if (!tracker.updated_notebook_ids.includes(res.data.notebook.id)) {
              tracker.updated_notebook_ids.push(res.data.notebook.id);
            }
            const slim = { ...res.data.notebook };
            delete slim.chat_history;
            res.data = { ...res.data, notebook: slim };
          }
          return res;
        });
      },
    },
    {
      name: "verify_notebook",
      label: "Verify Notebook",
      description: "Run automated zero-CU preflight self-checks on a Notebook: Python AST & embedded-code syntax/boundary/undefined-global checks, STATE/RESULT contract checks, meta-model FP32 OOM & HF cache mutation detectors, live PyPI package/version checks, live HF repo reachability/gated/weight-file existence checks, and Diffusers model_index component/transformers version checks. ALWAYS call after creating or updating a Notebook.",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string", description: "Target Notebook ID to verify" },
          check_network: { type: "boolean", description: "Run live PyPI and Hugging Face checks (default true)" },
        },
        required: ["notebook_id"],
      },
      async execute(_id, params) {
        return run(
          "verify_notebook",
          () =>
            callStudioApi(studioApi, "POST", `/api/notebooks/${encodeURIComponent(params.notebook_id)}/verify`, {
              check_network: params.check_network !== false,
            }),
          params.notebook_id
        );
      },
    },
    {
      name: "test_notebook",
      label: "Test Notebook",
      description: "Run a live service reload ('start') or smoke inference ('run') on an ALREADY-WARM Colab GPU runtime for this Notebook and wait for completion. NEVER allocates a new Colab GPU — if no warm runtime exists yet, complete zero-CU verify_notebook checks and let the user click Start Service.",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string", description: "Target Notebook ID" },
          mode: { type: "string", enum: ["run", "start"], description: "'run' executes a smoke test on the loaded service; 'start' reloads the service on its existing warm GPU (default 'run')" },
          prompt: { type: "string", description: "Optional smoke-test prompt (for mode='run')" },
          values: { type: "object", description: "Optional UI form values for the test run" },
          max_wait_seconds: { type: "number", description: "Max seconds to wait for job completion (default 480, max 900)" },
        },
        required: ["notebook_id"],
      },
      async execute(_id, params) {
        const mode = params.mode === "start" ? "start" : "run";
        return run(
          "test_notebook",
          async () => {
            const rt = await callStudioApi(studioApi, "GET", "/api/runtime?live=0");
            const rts = (rt.ok && rt.data && Array.isArray(rt.data.runtimes) ? rt.data.runtimes : []) || [];
            const matchedWarm = rts.find((r) => r && r.notebook_id === params.notebook_id);
            if (!matchedWarm) {
              return {
                ok: false,
                code: "no_warm_runtime",
                error:
                  "No warm Colab GPU runtime exists for this Notebook. Pi Agent never allocates new GPUs automatically — complete zero-CU verification via verify_notebook and let the user start or reuse a GPU via Start Service.",
              };
            }
            if (matchedWarm.state && matchedWarm.state !== "idle") {
              return {
                ok: false,
                code: "runtime_busy",
                error:
                  "The warm GPU runtime for this Notebook is currently busy executing a task. Wait until it is idle before calling test_notebook.",
              };
            }
            if (mode === "run" && (matchedWarm.needs_kernel_restart || (!matchedWarm.loaded_at && !matchedWarm.model))) {
              return {
                ok: false,
                code: "service_not_ready",
                error:
                  "The warm GPU runtime for this Notebook has not finished Start Service yet. Do not call test_notebook(mode='run') before the service is loaded and ready.",
              };
            }
            // Pin strictly to this Notebook's existing warm GPU endpoint & spec so Pi Agent
            // NEVER triggers a spec switch or releases a live GPU (e.g. A100 when recommended_gpu is G4).
            const body = { async: true };
            if (matchedWarm.endpoint) body.reuse_endpoint = matchedWarm.endpoint;
            if (matchedWarm.spec && typeof matchedWarm.spec === "object") body.spec = matchedWarm.spec;
            if (params.prompt !== undefined) body.prompt = params.prompt;
            if (params.values && typeof params.values === "object") body.values = params.values;
            const sub = await callStudioApi(
              studioApi,
              "POST",
              `/api/notebooks/${encodeURIComponent(params.notebook_id)}/${mode}`,
              body
            );
            if (!sub.ok) return sub;
            const jobId = sub.data && (sub.data.id || (sub.data.job && sub.data.job.id));
            if (!jobId) {
              return { ok: true, data: sub.data };
            }
            const deadline = Date.now() + Math.max(30, Math.min(Number(params.max_wait_seconds) || 480, 900)) * 1000;
            let lastStage = "";
            while (Date.now() < deadline) {
              await new Promise((r) => setTimeout(r, 3000));
              const poll = await callStudioApi(studioApi, "GET", `/api/jobs/${encodeURIComponent(jobId)}`);
              if (!poll.ok) return poll;
              const j = poll.data || {};
              const stage = `${j.phase || ""}${j.hud && j.hud.stage ? ` · ${j.hud.stage}` : ""}`;
              if (stage && stage !== lastStage) {
                lastStage = stage;
                emitEvent({ type: "status", text: `test_notebook (${jobId.slice(0, 8)}): ${stage}` });
              }
              if (j.status === "succeeded" || j.status === "failed" || j.status === "cancelled") {
                const rawArts =
                  (j.result && Array.isArray(j.result.artifacts) ? j.result.artifacts : null) ||
                  (Array.isArray(j.artifacts) ? j.artifacts : []);
                return {
                  ok: j.status === "succeeded",
                  job_id: jobId,
                  status: j.status,
                  phase: j.phase,
                  gpu: j.gpu,
                  error: j.error,
                  error_code: j.error_code,
                  error_detail: j.error_detail,
                  hud: j.hud,
                  artifacts: rawArts.map((a) => ({ name: a.name, mime: a.mime, kind: a.kind, size: a.size })),
                  result_text_preview: j.result && typeof j.result.text === "string" ? j.result.text.slice(0, 1500) : "",
                  logs_tail: Array.isArray(j.logs) ? j.logs.slice(-80) : [],
                };
              }
            }
            return {
              ok: false,
              code: "test_wait_timeout",
              job_id: jobId,
              error: `Timed out waiting for job ${jobId} to finish; check get_job_logs.`,
            };
          },
          `${params.notebook_id} (${mode})`
        );
      },
    },
    {
      name: "delete_notebook",
      label: "Delete Notebook",
      description: "Delete a Notebook by ID (also removes its Drive copy).",
      parameters: {
        type: "object",
        properties: {
          notebook_id: { type: "string" },
        },
        required: ["notebook_id"],
      },
      async execute(_id, params) {
        return run("delete_notebook", async () => {
          const res = await callStudioApi(studioApi, "DELETE", `/api/notebooks/${encodeURIComponent(params.notebook_id)}`);
          if (res.ok) {
            tracker.deleted_notebook_ids.push(params.notebook_id);
          }
          return res;
        });
      },
    },
  ];
}

function normalizeBridgeImages(rawImages) {
  if (!Array.isArray(rawImages)) return [];
  return rawImages
    .filter(
      (img) =>
        img &&
        typeof img === "object" &&
        typeof img.data === "string" &&
        img.data.length > 0 &&
        typeof img.mimeType === "string" &&
        img.mimeType.startsWith("image/")
    )
    .map((img) => ({ type: "image", data: img.data, mimeType: img.mimeType }));
}

function createStdinControlChannel() {
  let buf = "";
  let firstResolved = false;
  let resolveFirst;
  let rejectFirst;
  const firstPromise = new Promise((res, rej) => {
    resolveFirst = res;
    rejectFirst = rej;
  });
  const pendingControls = [];
  let controlHandler = null;

  const dispatchControl = (obj) => {
    if (!obj || typeof obj !== "object") return;
    if (controlHandler) {
      Promise.resolve(controlHandler(obj)).catch(() => {});
    } else {
      pendingControls.push(obj);
    }
  };

  const tryConsumeLines = () => {
    while (true) {
      const nl = buf.indexOf("\n");
      if (nl === -1) break;
      if (!firstResolved) {
        const candidate = buf.slice(0, nl).trim();
        if (!candidate) {
          buf = buf.slice(nl + 1);
          continue;
        }
        try {
          const parsed = JSON.parse(candidate);
          buf = buf.slice(nl + 1);
          firstResolved = true;
          resolveFirst(parsed);
        } catch {
          // Might be multi-line pretty JSON; wait for more data or EOF
          break;
        }
      } else {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        try {
          dispatchControl(JSON.parse(line));
        } catch {
          // Ignore malformed mid-run control line
        }
      }
    }
  };

  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => {
    buf += chunk;
    tryConsumeLines();
  });
  process.stdin.on("end", () => {
    tryConsumeLines();
    const rest = buf.trim();
    buf = "";
    if (!firstResolved) {
      firstResolved = true;
      if (!rest) {
        resolveFirst(null);
      } else {
        try {
          resolveFirst(JSON.parse(rest));
        } catch (err) {
          rejectFirst(err);
        }
      }
    } else if (rest) {
      try {
        dispatchControl(JSON.parse(rest));
      } catch {
        // Ignore trailing fragment
      }
    }
  });
  process.stdin.on("error", (err) => {
    if (!firstResolved) {
      firstResolved = true;
      rejectFirst(err);
    }
  });

  return {
    firstRequest: () => firstPromise,
    onControl: (fn) => {
      controlHandler = fn;
      while (pendingControls.length > 0) {
        const next = pendingControls.shift();
        Promise.resolve(fn(next)).catch(() => {});
      }
    },
    close: () => {
      controlHandler = null;
      try {
        process.stdin.pause();
        if (typeof process.stdin.unref === "function") process.stdin.unref();
      } catch {
        // Ignore teardown errors
      }
    },
  };
}

function repairSessionFileIfNeeded(sessionFile) {
  if (!sessionFile || !fs.existsSync(sessionFile)) return false;
  let raw;
  try {
    raw = fs.readFileSync(sessionFile, "utf8");
  } catch {
    return false;
  }
  const lines = raw.split(/\r?\n/);
  const parsed = [];
  let changed = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const obj = JSON.parse(trimmed);
      if (obj && typeof obj === "object") {
        parsed.push(obj);
      } else {
        changed = true;
      }
    } catch {
      changed = true;
    }
  }
  if (parsed.length === 0) return false;

  // 1. Repair broken parentId seams (e.g. if an external sync truncated mid-turn)
  //    so toolCall/toolResult pairing and branch continuity are preserved.
  const out = [];
  const seenIds = new Set();
  let repSeq = 0;

  for (let i = 0; i < parsed.length; i++) {
    let entry = parsed[i];
    const pid = entry.parentId;
    if (i > 0 && typeof pid === "string" && pid && !seenIds.has(pid)) {
      changed = true;
      let prev = null;
      for (let j = out.length - 1; j >= 0; j--) {
        if (out[j] && typeof out[j].id === "string" && out[j].id) {
          prev = out[j];
          break;
        }
      }
      let anchorId = prev ? prev.id : null;
      const tsStr = entry.timestamp || (prev && prev.timestamp) || new Date().toISOString();
      const tsMs = Number(entry?.message?.timestamp || Date.now());

      if (prev && prev.type === "message" && prev.message?.role === "assistant" && Array.isArray(prev.message.content)) {
        const tcs = prev.message.content.filter((c) => c && typeof c === "object" && c.type === "toolCall");
        for (const tc of tcs) {
          repSeq += 1;
          let rid = `reptr${String(repSeq).padStart(3, "0")}`;
          while (seenIds.has(rid)) {
            repSeq += 1;
            rid = `reptr${String(repSeq).padStart(3, "0")}`;
          }
          const trEntry = {
            type: "message",
            id: rid,
            parentId: anchorId,
            timestamp: tsStr,
            message: {
              role: "toolResult",
              toolCallId: tc.id || `call_repaired_${repSeq}`,
              toolName: tc.name || "tool",
              content: [{ type: "text", text: '{"ok":true,"repaired":true}' }],
              isError: false,
              timestamp: Math.max(0, tsMs - 2000),
            },
          };
          out.push(trEntry);
          seenIds.add(rid);
          anchorId = rid;
        }
      }

      if (entry.type === "message" && entry.message?.role === "toolResult") {
        const pmsg = prev && prev.message && typeof prev.message === "object" ? prev.message : {};
        const asstEntry = {
          type: "message",
          id: pid,
          parentId: anchorId,
          timestamp: tsStr,
          message: {
            role: "assistant",
            content: [
              {
                type: "toolCall",
                id: entry.message.toolCallId || `call_repaired_parent_${++repSeq}`,
                name: entry.message.toolName || "tool",
                arguments: {},
              },
            ],
            api: pmsg.api || "openai-completions",
            provider: pmsg.provider || "unknown",
            model: pmsg.model || "unknown",
            usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
            stopReason: "toolUse",
            timestamp: Math.max(0, tsMs - 1000),
          },
        };
        out.push(asstEntry);
        seenIds.add(pid);
      } else {
        entry = { ...entry, parentId: anchorId };
      }
    }
    out.push(entry);
    if (typeof entry.id === "string" && entry.id) {
      seenIds.add(entry.id);
    }
  }

  // 2. Ensure active branch doesn't start on an orphaned toolResult after a compaction boundary
  const byId = new Map();
  for (const e of out) {
    if (e && typeof e.id === "string" && e.id) byId.set(e.id, e);
  }
  const chain = [];
  let cur = out[out.length - 1];
  const visited = new Set();
  while (cur && typeof cur.id === "string" && !visited.has(cur.id)) {
    visited.add(cur.id);
    chain.push(cur);
    cur = cur.parentId ? byId.get(cur.parentId) || null : null;
  }
  chain.reverse();
  let lastCompIdx = -1;
  for (let i = 0; i < chain.length; i++) {
    if (chain[i].type === "compaction") lastCompIdx = i;
  }
  let startIdx = 0;
  if (lastCompIdx >= 0) {
    const fk = chain[lastCompIdx].firstKeptEntryId;
    const found = chain.findIndex((e) => e.id === fk);
    if (found >= 0) startIdx = found;
  }
  const pendingTc = new Set();
  const orphanIndices = [];
  for (let i = startIdx; i < chain.length; i++) {
    const e = chain[i];
    if (e.type !== "message" || !e.message) continue;
    const role = e.message.role;
    if (role === "assistant") {
      pendingTc.clear();
      if (Array.isArray(e.message.content)) {
        for (const c of e.message.content) {
          if (c && typeof c === "object" && c.type === "toolCall" && c.id) pendingTc.add(c.id);
        }
      }
    } else if (role === "toolResult") {
      const tid = e.message.toolCallId;
      if (!tid || !pendingTc.has(tid)) {
        orphanIndices.push(i);
      } else {
        pendingTc.delete(tid);
      }
    } else if (role === "user") {
      pendingTc.clear();
    }
  }

  if (orphanIndices.length > 0 && lastCompIdx >= 0) {
    let firstValid = startIdx;
    while (firstValid < chain.length && orphanIndices.includes(firstValid)) {
      firstValid += 1;
    }
    if (firstValid > startIdx && firstValid < chain.length) {
      chain[lastCompIdx].firstKeptEntryId = chain[firstValid].id;
      changed = true;
    }
  }

  if (!changed) return false;

  const tmp = `${sessionFile}.${process.pid}.repair.tmp`;
  const serialized = out.map((e) => JSON.stringify(e)).join("\n") + "\n";
  fs.writeFileSync(tmp, serialized, { encoding: "utf8", mode: 0o600 });
  fs.renameSync(tmp, sessionFile);
  return true;
}

async function handleChat(req, controlChannel = null) {
  const isZh = String(req.locale || "en").trim().toLowerCase().startsWith("zh");
  const agentDir = ensureAgentDir(req.agent_dir);
  const authPath = path.join(agentDir, "auth.json");
  const modelsPath = path.join(agentDir, "models.json");
  const sessionId = String(req.session_id || "").trim();
  if (!sessionId || !SAFE_ID_RE.test(sessionId)) {
    return { ok: false, code: "invalid_session_id", error: "无效的会话 ID。" };
  }
  const message = String(req.message || "").trim();
  if (!message) {
    return { ok: false, code: "empty_message", error: "消息内容不能为空。" };
  }
  const systemPrompt = String(req.system_prompt || "");

  const settingsManager = SettingsManager.create(agentDir, agentDir);
  const modelRuntime = await ModelRuntime.create({
    authPath,
    modelsPath,
    allowModelNetwork: false,
  });

  const reqProvider = typeof req.provider === "string" && req.provider.trim() ? req.provider.trim() : null;
  const reqModel = typeof req.model === "string" && req.model.trim() ? req.model.trim() : null;
  const defProvider = reqProvider || settingsManager.getDefaultProvider() || null;
  const defModel = reqModel || settingsManager.getDefaultModel() || null;

  let resolvedModel = null;
  if (defProvider && defModel) {
    const candidate = modelRuntime.getModel(defProvider, defModel);
    if (!candidate) {
      return {
        ok: false,
        code: "pi_model_not_found",
        error: isZh
          ? `未找到模型 ${defProvider}/${defModel}，请检查模型配置。`
          : `Model ${defProvider}/${defModel} not found; check Model Settings.`,
      };
    }
    const auth = await modelRuntime.getAuth(candidate);
    if (!auth) {
      return {
        ok: false,
        code: "pi_model_not_configured",
        error: isZh
          ? `提供商 ${defProvider} 未配置 API Key，请在模型配置中填写密钥。`
          : `Provider ${defProvider} has no API key configured; add one in Model Settings.`,
      };
    }
    resolvedModel = candidate;
  } else {
    const available = await modelRuntime.getAvailable();
    if (available.length > 0) {
      resolvedModel = available[0];
    }
  }

  if (!resolvedModel) {
    return {
      ok: false,
      code: "pi_model_not_configured",
      error: isZh
        ? "未配置可用模型，请先在设置中配置提供商与 API Key。"
        : "No available model configured; set a provider and API key in Model Settings.",
    };
  }

  const sessionsDir = path.join(agentDir, "sessions");
  fs.mkdirSync(sessionsDir, { recursive: true });
  const sessionFile = path.join(sessionsDir, `${sessionId}.jsonl`);
  repairSessionFileIfNeeded(sessionFile);
  const sessionManager = SessionManager.open(sessionFile, sessionsDir);

  const resourceLoader = new DefaultResourceLoader({
    cwd: agentDir,
    agentDir,
    settingsManager,
    noExtensions: true,
    noSkills: true,
    noPromptTemplates: true,
    noThemes: true,
    systemPromptOverride: () => systemPrompt,
  });
  await resourceLoader.reload();

  const thinkingLevel =
    typeof req.thinking_level === "string" && THINKING_LEVELS.includes(req.thinking_level)
      ? req.thinking_level
      : settingsManager.getDefaultThinkingLevel() || "medium";

  const tracker = {
    tool_calls: [],
    created_notebook_ids: [],
    updated_notebook_ids: [],
    deleted_notebook_ids: [],
  };
  const hasStudioApi =
    req.studio_api &&
    typeof req.studio_api === "object" &&
    typeof req.studio_api.base_url === "string" &&
    typeof req.studio_api.token === "string";
  const allowGpuTest = req.allow_gpu_test !== false;
  const customTools = hasStudioApi
    ? buildStudioTools(req.studio_api, tracker, { allowGpuTest }).filter(
        (t) => allowGpuTest || t.name !== "test_notebook"
      )
    : [];

  const { session } = await createAgentSession({
    cwd: agentDir,
    agentDir,
    modelRuntime,
    settingsManager,
    model: resolvedModel,
    thinkingLevel,
    noTools: customTools.length > 0 ? "builtin" : "all",
    customTools,
    resourceLoader,
    sessionManager,
  });

  const modelRef = `${resolvedModel.provider}/${resolvedModel.id}`;
  emitEvent({
    type: "status",
    code: "model_connected",
    model: modelRef,
    text: isZh ? `已连接模型 ${modelRef}` : `Connected to ${modelRef}`,
  });

  const unsubscribe = session.subscribe((ev) => {
    if (!ev || typeof ev !== "object") return;
    if (ev.type === "message_update" && ev.assistantMessageEvent?.type === "text_delta") {
      if (ev.assistantMessageEvent.delta) {
        emitEvent({ type: "delta", text: ev.assistantMessageEvent.delta });
      }
    } else if (ev.type === "auto_retry_start") {
      emitEvent({
        type: "status",
        code: "retry",
        attempt: ev.attempt,
        max_attempts: ev.maxAttempts,
        text: isZh ? `请求重试 ${ev.attempt}/${ev.maxAttempts}` : `Retrying request ${ev.attempt}/${ev.maxAttempts}`,
      });
    }
  });

  let abortedByUser = false;
  let promptStarted = false;
  const queuedBeforePrompt = [];

  const applyControl = async (ctrl) => {
    if (!ctrl || typeof ctrl !== "object") return;
    const c = String(ctrl.cmd || "").trim();
    if (c === "abort") {
      abortedByUser = true;
      emitEvent({
        type: "status",
        code: "aborted",
        text: isZh ? "收到停止指令，正在中止当前任务…" : "Stop requested; aborting current run…",
      });
      try {
        await session.abort();
      } catch {
        // Ignore abort race if already idle
      }
      return;
    }
    if (c === "steer" || c === "follow_up") {
      const steerText = typeof ctrl.message === "string" ? ctrl.message.trim() : "";
      const steerImages = normalizeBridgeImages(ctrl.images);
      if (!steerText && steerImages.length === 0) return;
      if (!promptStarted) {
        queuedBeforePrompt.push({ cmd: c, text: steerText, images: steerImages });
        return;
      }
      const imgArg = steerImages.length > 0 ? steerImages : undefined;
      try {
        if (c === "follow_up") {
          await session.followUp(steerText || "Analyze the attached image(s).", imgArg);
          emitEvent({
            type: "status",
            code: "follow_up",
            text: isZh
              ? `已排队后续消息：${steerText.slice(0, 80) || "[附件]"}`
              : `Queued follow-up: ${steerText.slice(0, 80) || "[attachment]"}`,
          });
        } else {
          await session.steer(steerText || "Analyze the attached image(s).", imgArg);
          emitEvent({
            type: "status",
            code: "steered",
            text: isZh
              ? `已中途插话：${steerText.slice(0, 80) || "[附件]"}`
              : `Injected mid-run message: ${steerText.slice(0, 80) || "[attachment]"}`,
          });
        }
      } catch (err) {
        emitEvent({
          type: "status",
          text: isZh
            ? `插话失败：${String(err?.message || err).slice(0, 120)}`
            : `Failed to inject message: ${String(err?.message || err).slice(0, 120)}`,
        });
      }
    }
  };

  if (controlChannel && typeof controlChannel.onControl === "function") {
    controlChannel.onControl(applyControl);
  }

  try {
    if (abortedByUser) {
      return {
        ok: true,
        aborted: true,
        text: isZh ? "已停止当前执行。" : "Stopped current run.",
        provider: resolvedModel.provider,
        model: resolvedModel.id,
        session_file: sessionFile,
        tool_calls: tracker.tool_calls,
        created_notebook_ids: tracker.created_notebook_ids,
        updated_notebook_ids: tracker.updated_notebook_ids,
        deleted_notebook_ids: tracker.deleted_notebook_ids,
      };
    }
    const validImages = normalizeBridgeImages(req.images);
    promptStarted = true;
    const promptPromise = session.prompt(
      message,
      validImages.length > 0 ? { images: validImages } : undefined
    );
    while (queuedBeforePrompt.length > 0) {
      const next = queuedBeforePrompt.shift();
      await applyControl({ cmd: next.cmd, message: next.text, images: next.images });
    }
    await promptPromise;
    const msgs = session.messages || [];
    const lastAssistant = [...msgs].reverse().find((m) => m && m.role === "assistant");
    const wasAborted = abortedByUser || (lastAssistant && lastAssistant.stopReason === "aborted");
    if (!wasAborted && lastAssistant && lastAssistant.stopReason === "error") {
      return {
        ok: false,
        code: "pi_failed",
        error: lastAssistant.errorMessage || (isZh ? "模型调用返回错误。" : "Model returned an error."),
      };
    }
    const text = (session.getLastAssistantText() || "").trim();
    if (!text) {
      if (wasAborted) {
        return {
          ok: true,
          aborted: true,
          text: isZh ? "已停止当前执行。" : "Stopped current run.",
          provider: resolvedModel.provider,
          model: resolvedModel.id,
          session_file: sessionFile,
          tool_calls: tracker.tool_calls,
          created_notebook_ids: tracker.created_notebook_ids,
          updated_notebook_ids: tracker.updated_notebook_ids,
          deleted_notebook_ids: tracker.deleted_notebook_ids,
        };
      }
      return {
        ok: false,
        code: "pi_empty_response",
        error: isZh ? "模型未返回文本内容。" : "Model returned an empty response.",
      };
    }
    return {
      ok: true,
      aborted: Boolean(wasAborted),
      text,
      provider: resolvedModel.provider,
      model: resolvedModel.id,
      session_file: sessionFile,
      tool_calls: tracker.tool_calls,
      created_notebook_ids: tracker.created_notebook_ids,
      updated_notebook_ids: tracker.updated_notebook_ids,
      deleted_notebook_ids: tracker.deleted_notebook_ids,
    };
  } finally {
    if (controlChannel && typeof controlChannel.close === "function") {
      controlChannel.close();
    }
    try {
      unsubscribe();
    } catch {
      // Ignore unsubscribe errors
    }
    session.dispose();
  }
}

async function handleResetSession(req) {
  const agentDir = ensureAgentDir(req.agent_dir);
  const sessionId = String(req.session_id || "").trim();
  if (!sessionId || !SAFE_ID_RE.test(sessionId)) {
    return { ok: false, code: "invalid_session_id", error: "无效的会话 ID。" };
  }
  const sessionFile = path.join(agentDir, "sessions", `${sessionId}.jsonl`);
  if (fs.existsSync(sessionFile)) {
    fs.unlinkSync(sessionFile);
  }
  return { ok: true, reset: true };
}

async function main() {
  const channel = createStdinControlChannel();
  const req = await channel.firstRequest();
  if (!req || typeof req !== "object") {
    channel.close();
    process.stdout.write(JSON.stringify({ ok: false, code: "empty_request", error: "Missing JSON input." }) + "\n");
    return;
  }
  let out;
  switch (req.cmd) {
    case "status":
      channel.close();
      out = await handleStatus(req);
      break;
    case "catalog":
      channel.close();
      out = await buildCatalog(ensureAgentDir(req.agent_dir));
      break;
    case "configure":
      channel.close();
      out = await handleConfigure(req);
      break;
    case "chat":
      out = await handleChat(req, channel);
      break;
    case "reset-session":
      channel.close();
      out = await handleResetSession(req);
      break;
    default:
      channel.close();
      out = { ok: false, code: "unknown_cmd", error: `Unknown command: ${req.cmd}` };
  }
  channel.close();
  process.stdout.write(JSON.stringify(out) + "\n");
}

main().catch((err) => {
  process.stdout.write(
    JSON.stringify({
      ok: false,
      code: "pi_bridge_error",
      error: err && err.message ? String(err.message) : String(err),
    }) + "\n"
  );
  process.exit(0);
});
