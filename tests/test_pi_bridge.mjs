import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const BRIDGE = path.resolve(__dirname, "..", "pi-runtime", "pi-bridge.mjs");

function runBridge(payload) {
  const res = spawnSync(process.execPath, [BRIDGE], {
    input: JSON.stringify(payload),
    encoding: "utf8",
    timeout: 20000,
    env: { ...process.env, OPENAI_API_KEY: "", ANTHROPIC_API_KEY: "", GEMINI_API_KEY: "" },
  });
  assert.equal(res.status, 0, `bridge exited ${res.status}: stderr=${res.stderr} stdout=${res.stdout}`);
  return JSON.parse(res.stdout.trim());
}

test("pi-bridge status & catalog expose native pi-coding-agent providers without leaking secrets", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-bridge-test-"));
  try {
    const st = runBridge({ cmd: "status", agent_dir: tmp });
    assert.equal(st.ok, true);
    assert.equal(st.available, true);
    assert.ok(st.sdk_version);

    const cat = runBridge({ cmd: "catalog", agent_dir: tmp });
    assert.equal(cat.ok, true);
    assert.ok(Array.isArray(cat.providers));
    assert.ok(cat.providers.length >= 10);
    assert.ok(cat.providers.some((p) => p.id === "openai"));
    assert.ok(cat.providers.some((p) => p.id === "anthropic"));
    assert.ok(cat.providers.some((p) => p.id === "google"));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("pi-bridge configure persists native auth.json, settings.json, and custom models.json", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-bridge-cfg-"));
  try {
    const res1 = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      provider_auth: { provider: "openai", api_key: "sk-secret-key-987654" },
      default_provider: "openai",
      default_model: "gpt-4o-mini",
      default_thinking_level: "low",
      chat_timeout_seconds: 900,
    });
    assert.equal(res1.ok, true);
    assert.equal(res1.settings.defaultProvider, "openai");
    assert.equal(res1.settings.defaultModel, "gpt-4o-mini");
    assert.equal(res1.settings.defaultThinkingLevel, "low");
    assert.equal(res1.settings.chatTimeoutSeconds, 900);
    assert.ok(res1.configured_providers.includes("openai"));
    // Secret key must NEVER be echoed back in catalog JSON
    assert.ok(!JSON.stringify(res1).includes("sk-secret-key-987654"));

    // Custom OpenAI-compatible provider persisted in native models.json (and preserves chatTimeoutSeconds)
    const res2 = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      custom_provider: {
        id: "my-proxy",
        name: "My Proxy",
        baseUrl: "https://proxy.example.com/v1",
        api: "openai-completions",
        apiKey: "sk-proxy-secret-111",
        models: [{ id: "deepseek-r1", name: "DeepSeek R1", reasoning: true, contextWindow: 64000, maxTokens: 8192 }],
      },
      default_provider: "my-proxy",
      default_model: "deepseek-r1",
    });
    assert.equal(res2.ok, true);
    assert.equal(res2.settings.chatTimeoutSeconds, 900);

    // Reset timeout to 0 (unlimited)
    const resResetTo = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      chat_timeout_seconds: 0,
    });
    assert.equal(resResetTo.ok, true);
    assert.equal(resResetTo.settings.chatTimeoutSeconds, 0);
    assert.ok(!JSON.stringify(res2).includes("sk-proxy-secret-111"));
    const customProv = res2.providers.find((p) => p.id === "my-proxy");
    assert.ok(customProv);
    assert.equal(customProv.configured, true);
    assert.equal(customProv.is_custom, true);
    assert.equal(customProv.models[0].id, "deepseek-r1");
    assert.ok(fs.existsSync(path.join(tmp, "auth.json")));
    assert.ok(fs.existsSync(path.join(tmp, "settings.json")));
    assert.ok(fs.existsSync(path.join(tmp, "models.json")));

    // Delete custom provider cleanly
    const res3 = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      delete_custom_provider: "my-proxy",
    });
    assert.equal(res3.ok, true);
    assert.equal(res3.providers.find((p) => p.id === "my-proxy"), undefined);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("pi-bridge configure supports per-model context_window and max_tokens overrides and clean reset", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-bridge-limits-"));
  try {
    const cat0 = runBridge({ cmd: "catalog", agent_dir: tmp });
    assert.equal(cat0.ok, true);
    const deepseek0 = cat0.providers.find((p) => p.id === "deepseek");
    assert.ok(deepseek0, "deepseek provider should exist in catalog");
    const flash0 = deepseek0.models.find((m) => m.id === "deepseek-flash");
    assert.ok(flash0, "deepseek-flash should exist in catalog");
    const origCtx = flash0.context_window;
    const origMax = flash0.max_tokens;
    assert.ok(origCtx > 0 && origMax > 0);
    assert.equal(flash0.default_context_window, origCtx);
    assert.equal(flash0.default_max_tokens, origMax);
    assert.equal(flash0.has_override, false);

    // Override context_window & max_tokens on built-in model via native modelOverrides
    const res1 = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      default_provider: "deepseek",
      default_model: "deepseek-flash",
      context_window: 256000,
      max_tokens: 65536,
    });
    assert.equal(res1.ok, true);
    assert.equal(res1.models_error, null);
    const deepseek1 = res1.providers.find((p) => p.id === "deepseek");
    assert.equal(deepseek1.is_custom, false, "override-only built-in provider must not be marked custom");
    assert.equal(res1.custom_providers.deepseek, undefined, "override-only built-in provider must not appear in custom_providers");
    const flash1 = deepseek1.models.find((m) => m.id === "deepseek-flash");
    assert.equal(flash1.context_window, 256000);
    assert.equal(flash1.max_tokens, 65536);
    assert.equal(flash1.default_context_window, origCtx);
    assert.equal(flash1.default_max_tokens, origMax);
    assert.equal(flash1.has_override, true);

    // Reject max_tokens > context_window
    const bad = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      default_provider: "deepseek",
      default_model: "deepseek-flash",
      context_window: 32768,
      max_tokens: 65536,
    });
    assert.equal(bad.ok, false);
    assert.equal(bad.code, "invalid_pi_config");

    // Reset back to built-in defaults via null removes empty modelOverrides cleanly
    const resReset = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      default_provider: "deepseek",
      default_model: "deepseek-flash",
      context_window: null,
      max_tokens: null,
    });
    assert.equal(resReset.ok, true);
    assert.equal(resReset.models_error, null);
    const flashReset = resReset.providers.find((p) => p.id === "deepseek").models.find((m) => m.id === "deepseek-flash");
    assert.equal(flashReset.context_window, origCtx);
    assert.equal(flashReset.max_tokens, origMax);
    assert.equal(flashReset.has_override, false);
    const rawModelsAfter = JSON.parse(fs.readFileSync(path.join(tmp, "models.json"), "utf8"));
    assert.equal(rawModelsAfter.providers.deepseek, undefined);

    // Custom provider model limits update directly in models[]
    const resCustom = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      custom_provider: {
        id: "local-vllm",
        name: "Local vLLM",
        baseUrl: "http://127.0.0.1:8000/v1",
        api: "openai-completions",
        apiKey: "sk-local-123",
        models: [{ id: "qwen3-coder", name: "Qwen3 Coder", contextWindow: 131072, maxTokens: 32768 }],
      },
      default_provider: "local-vllm",
      default_model: "qwen3-coder",
    });
    assert.equal(resCustom.ok, true);
    assert.equal(resCustom.models_error, null);
    let cm = resCustom.providers.find((p) => p.id === "local-vllm").models[0];
    assert.equal(cm.context_window, 131072);
    assert.equal(cm.max_tokens, 32768);

    const resCustomUpd = runBridge({
      cmd: "configure",
      agent_dir: tmp,
      default_provider: "local-vllm",
      default_model: "qwen3-coder",
      context_window: 262144,
      max_tokens: 65536,
    });
    assert.equal(resCustomUpd.ok, true);
    assert.equal(resCustomUpd.models_error, null);
    cm = resCustomUpd.providers.find((p) => p.id === "local-vllm").models[0];
    assert.equal(cm.context_window, 262144);
    assert.equal(cm.max_tokens, 65536);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("pi-bridge chat fails visibly with pi_model_not_configured when no credentials exist", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-bridge-chat-"));
  try {
    const res = runBridge({
      cmd: "chat",
      agent_dir: tmp,
      session_id: "nb-demo1",
      system_prompt: "test",
      message: "hello",
    });
    assert.equal(res.ok, false);
    assert.equal(res.code, "pi_model_not_configured");
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("pi-bridge repairSessionFileIfNeeded heals broken parentId seams before orphan toolResult", () => {
  const bridgeSrc = fs.readFileSync(BRIDGE, "utf8");
  const m = bridgeSrc.match(/function repairSessionFileIfNeeded[\s\S]*?\n\}\n\nasync function handleChat/);
  assert.ok(m, "expected repairSessionFileIfNeeded in pi-bridge.mjs");
  const fnSrc = m[0].replace(/\n\nasync function handleChat$/, "");
  const repairFn = new Function("fs", `${fnSrc}\nreturn repairSessionFileIfNeeded;`)(fs);

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "pi-bridge-repair-"));
  try {
    const sf = path.join(tmp, "nb-broken.jsonl");
    const brokenEntries = [
      { type: "session", version: 3, id: "sess-1", timestamp: "2026-12-23T10:00:00.000Z" },
      { type: "message", id: "u1", parentId: null, timestamp: "2026-12-23T10:00:01.000Z", message: { role: "user", content: "fix it", timestamp: 1000 } },
      {
        type: "message",
        id: "a1",
        parentId: "u1",
        timestamp: "2026-12-23T10:00:02.000Z",
        message: {
          role: "assistant",
          content: [{ type: "toolCall", id: "call_1", name: "update_notebook", arguments: {} }],
          stopReason: "toolUse",
          timestamp: 2000,
        },
      },
      // Missing parentId 'a2' (e.g. truncated by stale sync) -> next entry is a toolResult!
      {
        type: "message",
        id: "tr2",
        parentId: "a2_missing",
        timestamp: "2026-12-23T10:01:00.000Z",
        message: {
          role: "toolResult",
          toolCallId: "call_2",
          toolName: "test_notebook",
          content: [{ type: "text", text: '{"ok":true}' }],
          isError: false,
          timestamp: 60000,
        },
      },
      {
        type: "message",
        id: "a3",
        parentId: "tr2",
        timestamp: "2026-12-23T10:01:05.000Z",
        message: { role: "assistant", content: [{ type: "text", text: "Done!" }], stopReason: "stop", timestamp: 65000 },
      },
    ];
    fs.writeFileSync(sf, brokenEntries.map((e) => JSON.stringify(e)).join("\n") + "\n", "utf8");

    const repaired = repairFn(sf);
    assert.equal(repaired, true, "expected broken session file to be repaired");

    // Re-running must be a no-op
    assert.equal(repairFn(sf), false, "repaired session must be idempotent");

    const lines = fs.readFileSync(sf, "utf8").trim().split("\n").map((l) => JSON.parse(l));
    const byId = new Map(lines.filter((e) => e.id).map((e) => [e.id, e]));
    // Walk from leaf a3 to root u1 — must have zero broken links and valid tool pairing
    const chain = [];
    let cur = byId.get("a3");
    while (cur) {
      chain.push(cur);
      cur = cur.parentId ? byId.get(cur.parentId) : null;
    }
    chain.reverse();
    assert.equal(chain[0].id, "u1", "chain must reconnect all the way back to u1");
    const pending = new Set();
    for (const e of chain) {
      if (e.type !== "message") continue;
      if (e.message.role === "assistant") {
        assert.equal(pending.size, 0, "no unanswered toolCalls before next assistant");
        for (const c of e.message.content || []) {
          if (c.type === "toolCall") pending.add(c.id);
        }
      } else if (e.message.role === "toolResult") {
        assert.ok(pending.has(e.message.toolCallId), `toolResult ${e.message.toolCallId} must match pending toolCall`);
        pending.delete(e.message.toolCallId);
      }
    }
    assert.equal(pending.size, 0);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
