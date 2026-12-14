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
