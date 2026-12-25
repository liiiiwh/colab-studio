"use strict";

(function (root, factory) {
  const exportsObj = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exportsObj;
  }
  root.__COLAB_PANEL__ = exportsObj;
  if (
    typeof document !== "undefined" &&
    typeof window !== "undefined" &&
    !root.__PANEL_DISABLE_AUTOBOOT__
  ) {
    const app = exportsObj.createPanelApp({
      document,
      window,
      fetch: window.fetch.bind(window),
      sessionStorage: window.sessionStorage,
      localStorage: window.localStorage,
      location: window.location,
      history: window.history,
      crypto: window.crypto,
      navigator: window.navigator,
      setTimeout: window.setTimeout.bind(window),
      clearTimeout: window.clearTimeout.bind(window),
      Option: window.Option,
    });
    app.boot();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const DEFAULT_DRIVE_CACHE_DIR = "/content/drive/MyDrive/colab-inference-cache";
  const MAX_SINGLE_FILE_BYTES = 20 * 1024 * 1024;
  const MAX_TOTAL_FILES_BYTES = 25 * 1024 * 1024;
  const MAX_PI_ATTACHMENTS = 8;
  const MAX_PI_SINGLE_BYTES = 10 * 1024 * 1024;
  const MAX_PI_TOTAL_BYTES = 16 * 1024 * 1024;
  const PREVIEW_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024;
  const PREVIEW_MAX_TOTAL_BYTES = 96 * 1024 * 1024;
  const PREVIEW_TEXT_MAX_BYTES = 512 * 1024;
  const FILE_FIELD_TYPES = new Set(["image", "video", "audio", "file"]);
  const CODE_PREVIEW_EXT_RE = /\.(py|json|txt|log|md|csv|ya?ml|xml|js|mjs|ts|css|sh|toml|ini|cfg|sql)$/i;
  const HTML_ARTIFACT_EXT_RE = /\.html?$/i;
  const GLB_ARTIFACT_EXT_RE = /\.(glb|gltf)$/i;
  const HF_REPO_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/;
  const DIRECT_WEIGHT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.(pt|pth|onnx|safetensors|gguf|bin|engine)$/i;

  const BUILT_IN_GLB_PREVIEW_HTML = `<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: #0f1419; color: #e6edf3; font: 12px/1.4 -apple-system, BlinkMacSystemFont, sans-serif; overflow: hidden; }
  #wrap { position: relative; width: 100%; height: 100%; }
  #canvas { display: block; width: 100%; height: 100%; cursor: grab; }
  #canvas:active { cursor: grabbing; }
  .bar { position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; align-items: center; gap: 8px; pointer-events: none; }
  .grp { display: flex; gap: 6px; pointer-events: auto; align-items: center; flex-wrap: wrap; }
  .pill { background: rgba(20,26,33,0.82); border: 1px solid rgba(255,255,255,0.14); border-radius: 6px; padding: 4px 8px; color: #d0d7de; backdrop-filter: blur(6px); }
  button { background: rgba(24,31,40,0.88); color: #e6edf3; border: 1px solid rgba(255,255,255,0.18); border-radius: 6px; padding: 4px 9px; font: inherit; cursor: pointer; }
  button:hover { background: rgba(45,60,78,0.92); }
  button.on { border-color: #3fb950; color: #7ee787; }
  #msg { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: #8b949e; pointer-events: none; padding: 16px; text-align: center; }
</style>
</head>
<body>
<div id="wrap">
  <canvas id="canvas"></canvas>
  <div class="bar">
    <div class="grp">
      <span id="info" class="pill">3D Viewer</span>
    </div>
    <div class="grp">
      <button id="btn-wire" type="button">Wireframe</button>
      <button id="btn-spin" type="button" class="on">Auto-Rotate</button>
      <button id="btn-reset" type="button">Reset</button>
    </div>
  </div>
  <div id="msg">Loading 3D model…</div>
</div>
<script type="module">
  const canvas = document.getElementById("canvas");
  const infoEl = document.getElementById("info");
  const msgEl = document.getElementById("msg");
  const btnWire = document.getElementById("btn-wire");
  const btnSpin = document.getElementById("btn-spin");
  const btnReset = document.getElementById("btn-reset");
  let loadedUrl = "";
  let wireOn = false;
  let spinOn = true;
  let resetFn = () => {};
  let toggleWireFn = () => {};
  let toggleSpinFn = () => {};

  btnWire.onclick = () => { wireOn = !wireOn; btnWire.classList.toggle("on", wireOn); toggleWireFn(wireOn); };
  btnSpin.onclick = () => { spinOn = !spinOn; btnSpin.classList.toggle("on", spinOn); toggleSpinFn(spinOn); };
  btnReset.onclick = () => resetFn();

  async function renderSoftwareFallback(art) {
    const buf = art.bytes instanceof ArrayBuffer
      ? art.bytes
      : ArrayBuffer.isView(art.bytes)
        ? art.bytes.buffer.slice(art.bytes.byteOffset, art.bytes.byteOffset + art.bytes.byteLength)
        : await (await fetch(art.url)).arrayBuffer();
    const name = art.name || "model.glb";
    const dv = new DataView(buf);
    if (buf.byteLength < 20 || dv.getUint32(0, true) !== 0x46546C67) {
      msgEl.textContent = "Preview unavailable offline for non-GLB file.";
      return;
    }
    const jsonLen = dv.getUint32(12, true);
    const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
    let binOff = 20 + jsonLen;
    let binBytes = null;
    if (binOff + 8 <= buf.byteLength && dv.getUint32(binOff + 4, true) === 0x004E4942) {
      const binLen = dv.getUint32(binOff, true);
      binBytes = new Uint8Array(buf, binOff + 8, binLen);
    }
    const verts = [];
    const tris = [];
    if (binBytes && Array.isArray(gltf.meshes)) {
      for (const m of gltf.meshes) {
        for (const p of m.primitives || []) {
          const posIdx = p.attributes && p.attributes.POSITION;
          if (posIdx == null) continue;
          const acc = gltf.accessors[posIdx];
          const bv = gltf.bufferViews[acc.bufferView];
          const off = (bv.byteOffset || 0) + (acc.byteOffset || 0);
          const stride = bv.byteStride || 12;
          const baseV = verts.length;
          const view = new DataView(binBytes.buffer, binBytes.byteOffset, binBytes.byteLength);
          for (let i = 0; i < acc.count; i++) {
            const o = off + i * stride;
            verts.push([view.getFloat32(o, true), view.getFloat32(o + 4, true), view.getFloat32(o + 8, true)]);
          }
          if (p.indices != null) {
            const iacc = gltf.accessors[p.indices];
            const ibv = gltf.bufferViews[iacc.bufferView];
            const ioff = (ibv.byteOffset || 0) + (iacc.byteOffset || 0);
            const readIdx = (k) => iacc.componentType === 5125 ? view.getUint32(ioff + k * 4, true) : iacc.componentType === 5123 ? view.getUint16(ioff + k * 2, true) : view.getUint8(ioff + k);
            for (let k = 0; k + 2 < iacc.count; k += 3) {
              tris.push([baseV + readIdx(k), baseV + readIdx(k + 1), baseV + readIdx(k + 2)]);
            }
          }
        }
      }
    }
    if (!verts.length) { msgEl.textContent = "Empty 3D mesh."; return; }
    let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9,minZ=1e9,maxZ=-1e9;
    for (const v of verts) { if(v[0]<minX)minX=v[0]; if(v[0]>maxX)maxX=v[0]; if(v[1]<minY)minY=v[1]; if(v[1]>maxY)maxY=v[1]; if(v[2]<minZ)minZ=v[2]; if(v[2]>maxZ)maxZ=v[2]; }
    const cx=(minX+maxX)/2, cy=(minY+maxY)/2, cz=(minZ+maxZ)/2;
    const scale = 1.6 / Math.max(1e-5, maxX-minX, maxY-minY, maxZ-minZ);
    const norm = verts.map(([x,y,z]) => [(x-cx)*scale, (y-cy)*scale, (z-cz)*scale]);
    msgEl.textContent = "";
    infoEl.textContent = name + " · " + verts.length + " verts · " + tris.length + " tris (Canvas 3D)";
    const ctx = canvas.getContext("2d");
    let yaw = 0.6, pitch = 0.35, zoom = 1.0, dragging = false, lx = 0, ly = 0;
    resetFn = () => { yaw = 0.6; pitch = 0.35; zoom = 1.0; };
    canvas.onpointerdown = (e) => { dragging = true; lx = e.clientX; ly = e.clientY; };
    window.onpointerup = () => { dragging = false; };
    window.onpointermove = (e) => { if (!dragging) return; yaw += (e.clientX - lx) * 0.01; pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.01)); lx = e.clientX; ly = e.clientY; };
    canvas.onwheel = (e) => { e.preventDefault(); zoom = Math.max(0.3, Math.min(4, zoom * (e.deltaY > 0 ? 0.92 : 1.08))); };
    function draw() {
      const w = canvas.width = canvas.clientWidth * devicePixelRatio;
      const h = canvas.height = canvas.clientHeight * devicePixelRatio;
      ctx.fillStyle = "#0f1419"; ctx.fillRect(0, 0, w, h);
      if (spinOn && !dragging) yaw += 0.008;
      const cyw = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
      const s = Math.min(w, h) * 0.38 * zoom;
      const proj = norm.map(([x,y,z]) => {
        const x1 = x * cyw - z * syw, z1 = x * syw + z * cyw;
        const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
        const d = 3.2 / (3.2 - z2);
        return [w/2 + x1 * s * d, h/2 - y2 * s * d, z2];
      });
      const step = Math.max(1, Math.floor(tris.length / 4500));
      ctx.strokeStyle = wireOn ? "rgba(126,231,135,0.65)" : "rgba(130,180,255,0.45)";
      ctx.lineWidth = Math.max(1, devicePixelRatio * 0.7);
      ctx.beginPath();
      for (let i = 0; i < tris.length; i += step) {
        const [a,b,c] = tris[i];
        const pa = proj[a], pb = proj[b], pc = proj[c];
        if (!pa || !pb || !pc) continue;
        ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.lineTo(pc[0], pc[1]); ctx.lineTo(pa[0], pa[1]);
      }
      ctx.stroke();
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  async function loadModel(art) {
    const key = art ? (art.name + ":" + art.size) : "";
    if (!art || (!art.bytes && !art.url) || key === loadedUrl) return;
    loadedUrl = key;
    msgEl.textContent = "Loading " + (art.name || "3D model") + "…";
    try {
      const [THREE, { OrbitControls }, { GLTFLoader }] = await Promise.all([
        import("https://esm.sh/three@0.170.0"),
        import("https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js"),
        import("https://esm.sh/three@0.170.0/examples/jsm/loaders/GLTFLoader.js"),
      ]);
      const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(0x0f1419, 1);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(42, 1, 0.01, 200);
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.autoRotate = spinOn;
      controls.autoRotateSpeed = 1.6;
      scene.add(new THREE.HemisphereLight(0xffffff, 0x263240, 1.35));
      const key = new THREE.DirectionalLight(0xffffff, 1.4); key.position.set(3, 5, 4); scene.add(key);
      const rim = new THREE.DirectionalLight(0x88bbff, 0.7); rim.position.set(-4, 2, -3); scene.add(rim);
      const grid = new THREE.GridHelper(4, 12, 0x2b3645, 0x1c242e); grid.position.y = -0.85; scene.add(grid);

      const loader = new GLTFLoader();
      const gltf = art.bytes
        ? await new Promise((resolve, reject) => loader.parse(art.bytes, "", resolve, reject))
        : await loader.loadAsync(art.url);
      const root = gltf.scene;
      let verts = 0, tris = 0;
      const mats = [];
      root.traverse((o) => {
        if (o.isMesh && o.geometry) {
          const g = o.geometry;
          if (g.attributes && g.attributes.position) verts += g.attributes.position.count;
          tris += g.index ? g.index.count / 3 : (g.attributes && g.attributes.position ? g.attributes.position.count / 3 : 0);
          if (!o.material) o.material = new THREE.MeshStandardMaterial({ color: 0xb8c7d9, roughness: 0.45, metalness: 0.1 });
          const arr = Array.isArray(o.material) ? o.material : [o.material];
          for (const m of arr) { m.wireframe = wireOn; mats.push(m); }
        }
      });
      const box = new THREE.Box3().setFromObject(root);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z, 0.001);
      root.scale.setScalar(1.6 / maxDim);
      root.position.sub(center.multiplyScalar(1.6 / maxDim));
      grid.position.y = -(size.y * (1.6 / maxDim)) / 2 - 0.02;
      scene.add(root);

      const fitCam = () => { camera.position.set(1.9, 1.4, 2.2); controls.target.set(0, 0, 0); controls.update(); };
      fitCam();
      resetFn = fitCam;
      toggleWireFn = (on) => mats.forEach((m) => { m.wireframe = on; });
      toggleSpinFn = (on) => { controls.autoRotate = on; };
      infoEl.textContent = (art.name || "model.glb") + " · " + Math.round(verts) + " verts · " + Math.round(tris) + " tris";
      msgEl.textContent = "";

      const resize = () => {
        const w = canvas.clientWidth || 600, h = canvas.clientHeight || 420;
        renderer.setSize(w, h, false);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      };
      resize();
      window.addEventListener("resize", resize);
      const loop = () => { controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); };
      requestAnimationFrame(loop);
    } catch (err) {
      try { await renderSoftwareFallback(art); }
      catch (fbErr) { msgEl.textContent = "3D preview failed: " + (fbErr?.message || err?.message || err); }
    }
  }

  function handle(data) {
    const arts = Array.isArray(data?.artifacts) ? data.artifacts : [];
    const glb = arts.find((a) => /\\.(glb|gltf)$/i.test(a.name || "") || /gltf/i.test(a.mime || ""));
    if (glb) loadModel(glb);
    else msgEl.textContent = "No 3D GLB/GLTF artifact found.";
  }
  window.addEventListener("colab-studio:render", (e) => handle(e.detail));
  if (window.COLAB_STUDIO) handle(window.COLAB_STUDIO);
</script>
</body>
</html>`;

  let activeLocale = "en";

  function normalizeLocale(raw) {
    const val = String(raw || "en").trim().toLowerCase();
    return val.startsWith("zh") ? "zh" : "en";
  }

  function getLocale() {
    return activeLocale;
  }

  function setLocale(raw) {
    activeLocale = normalizeLocale(raw);
    return activeLocale;
  }

  function L(enText, zhText, localeOverride = null) {
    const loc = localeOverride ? normalizeLocale(localeOverride) : activeLocale;
    return loc === "zh" ? zhText : enText;
  }

  const STATIC_I18N = {
    "account.disconnected": ["Disconnected", "未连接"],
    "btn.connectGoogle": ["Connect Google", "关联 Google"],
    "btn.refresh": ["Refresh", "刷新"],
    "btn.network": ["Network", "网络"],
    "drive.autoSync": ["Drive Auto-Sync", "Drive 自动同步"],
    "btn.retrySync": ["Retry Sync", "重试同步"],
    "runtime.idle": ["Idle", "未运行"],
    "label.keepAlive": ["Keep-Alive", "保活"],
    "ka.forever": ["Always On", "一直保活"],
    "ka.30m": ["30 min", "30 分钟"],
    "ka.10m": ["10 min", "10 分钟"],
    "ka.2h": ["2 hours", "2 小时"],
    "ka.release": ["Release after run", "用完释放"],
    "btn.apply": ["Apply", "应用"],
    "btn.check": ["Check", "检查"],
    "btn.release": ["Release", "释放"],
    "btn.cleanup": ["Cleanup", "清理"],
    "btn.settings": ["Settings", "设置"],
    "banner.googleFirst": [
      "Connect your Google account to sync settings and Notebooks automatically",
      "先连接 Google 账号，自动同步设置与 Notebooks",
    ],
    "unlock.needed": ["Unlock Required", "需要解锁"],
    "unlock.keyPlaceholder": [
      "Paste Studio API key (.local-inference-key)",
      "粘贴本机 API 密钥（位于 .local-inference-key）",
    ],
    "btn.unlock": ["Unlock", "解锁"],
    "btn.retryUnlock": ["Retry Unlock", "重试解锁"],
    "btn.openBrowser": ["Open in Browser", "浏览器打开"],
    "unlock.importKey": ["Import Key File", "导入密钥文件"],
    "unlock.keyAria": ["Local API key file", "本机 API 密钥文件"],
    "oauth.codeLabel": ["Google Auth Code", "Google 授权码"],
    "oauth.codePlaceholder": ["Paste authorization code", "粘贴授权码"],
    "btn.finish": ["Finish", "完成"],
    "btn.cancel": ["Cancel", "取消"],
    "settings.defaultGpu": ["Default GPU", "默认 GPU"],
    "settings.shapeAria": ["Memory Shape", "内存规格"],
    "shape.standard": ["Standard RAM", "标准内存"],
    "shape.highmem": ["High RAM", "高内存"],
    "settings.defaultKeepAlive": ["Default Keep-Alive", "默认保活"],
    "settings.driveStorageGroup": [
      "Google Drive Storage (Settings & Notebooks always sync)",
      "Google Drive 存储（设置与 Notebooks 始终自动同步）",
    ],
    "settings.driveWeightCache": ["Drive Weight Cache", "Drive 模型权重缓存"],
    "settings.saveOutputsDrive": ["Sync Run History Outputs", "运行记录产物同步到 Drive"],
    "runtime.driveWeightCache": ["Drive Weight Cache", "Drive 权重缓存"],
    "settings.driveRoot": ["Drive Cache Root", "Drive 根目录"],
    "settings.hfToken": ["HF Token", "HF 令牌"],
    "btn.saveToken": ["Save Token", "保存令牌"],
    "btn.piModelConfig": ["Pi Model Settings", "Pi 模型配置"],
    "btn.saveSettings": ["Save Settings", "保存设置"],
    "quick.placeholder": ["Model URL, prompt, or paste image/file", "模型地址、需求或粘贴图片/文件"],
    "btn.autoAdapt": ["Auto Adapt", "自动适配"],
    "btn.attach": ["Attach", "附件"],
    "btn.new": ["New", "新建"],
    "search.placeholder": ["Search", "搜索"],
    "search.aria": ["Search Notebooks", "搜索 Notebook"],
    "empty.selectOrCreate": ["Select or create a Notebook", "选择或新建 Notebook"],
    "btn.exportIpynb": ["Export .ipynb", "导出 .ipynb"],
    "btn.importIpynb": ["Import .ipynb", "导入 .ipynb"],
    "btn.importIpynbTitle": [
      "Import a shared .ipynb (or .json) task into Colab Studio",
      "导入他人分享的 .ipynb（或 .json）任务到 Colab Studio",
    ],
    "btn.delete": ["Delete", "删除"],
    "service.stopped": ["Stopped", "未启动"],
    "btn.startService": ["Start Service", "启动服务"],
    "btn.stopService": ["Stop Service", "停止服务"],
    "btn.runTest": ["Run Test", "执行测试"],
    "btn.stop": ["Stop", "停止"],
    "section.liveMetrics": ["Live Metrics", "实时指标"],
    "section.runHistory": ["Run History", "运行记录"],
    "btn.clearHistory": ["Clear", "清空"],
    "drawer.scripts": ["Scripts & Config", "脚本与配置"],
    "edit.title": ["Title", "标题"],
    "edit.kind": ["Kind", "类型"],
    "kind.inference": ["Inference", "推理"],
    "kind.training": ["Training", "训练"],
    "kind.finetune": ["Fine-tune", "微调"],
    "kind.custom": ["Custom", "自定义"],
    "edit.model": ["Model", "模型"],
    "edit.runner": ["Runner", "引擎"],
    "edit.recommendedGpu": ["Recommended GPU", "推荐 GPU"],
    "gpu.autoRotate": ["Auto-rotate eligible GPUs", "自动轮询可用 GPU"],
    "edit.minVram": ["Min VRAM (GB)", "最低显存 (GB)"],
    "placeholder.auto": ["Auto", "自动"],
    "edit.extraPackages": ["Packages", "依赖包"],
    "edit.packagesPlaceholder": ["Space or comma separated", "空格或逗号分隔"],
    "edit.loadCode": ["Load Script", "加载脚本"],
    "edit.runCode": ["Run Script", "运行脚本"],
    "edit.previewHtml": ["Output Preview (HTML/JS)", "输出预览代码 (HTML/JS)"],
    "edit.previewHtmlPlaceholder": [
      "Optional custom interactive HTML/JS output preview",
      "可选：自定义交互输出预览 HTML/JS 代码",
    ],
    "btn.save": ["Save", "保存"],
    "btn.copy": ["Copy", "复制"],
    "pi.checking": ["Checking", "检测中"],
    "btn.modelConfig": ["Model", "模型配置"],
    "btn.clear": ["Clear", "清空"],
    "pi.globalSession": ["Global Session", "全局会话"],
    "pi.autoDiagnose": ["Auto Fix", "自动排错"],
    "pi.autoGpuTest": ["Auto GPU Test", "自动 GPU 实测"],
    "pi.provider": ["Provider", "提供商"],
    "pi.model": ["Model", "模型"],
    "pi.modelCustomPlaceholder": ["Or enter model ID", "或输入模型 ID"],
    "pi.thinking": ["Thinking", "思考强度"],
    "pi.timeout": ["Timeout (s, 0 = Unlimited)", "超时限制（秒，0 不限时）"],
    "pi.timeoutPlaceholder": ["0 (unlimited)", "0（不限时）"],
    "pi.contextWindow": ["Context Window", "上下文长度"],
    "pi.maxTokens": ["Max Output", "输出预算"],
    "pi.defaultAutoPlaceholder": ["Default", "默认"],
    "btn.resetDefault": ["Reset Default", "恢复默认"],
    "pi.apiKeyPlaceholder": ["Enter API Key", "输入 API Key"],
    "btn.saveConfig": ["Save Config", "保存配置"],
    "btn.clearKey": ["Clear Key", "清除密钥"],
    "pi.customEndpoint": ["Custom Provider", "自定义接口"],
    "pi.customId": ["Provider ID", "提供商 ID"],
    "pi.customName": ["Name", "名称"],
    "placeholder.optional": ["Optional", "可选"],
    "pi.protocol": ["API Protocol", "协议"],
    "pi.modelsList": ["Models", "模型列表"],
    "pi.modelsPlaceholder": ["Comma-separated model IDs", "逗号分隔模型 ID"],
    "btn.saveCustomProvider": ["Save Provider", "保存自定义提供商"],
    "chip.adapt": ["Adapt Model", "适配模型"],
    "chip.controls": ["Add Controls", "增加控件"],
    "chip.train": ["Switch to Train", "改为训练"],
    "chip.fix": ["Fix Error", "修复报错"],
    "pi.thinkingNow": ["Pi is working…", "Pi 处理中…"],
    "chat.placeholder": ["Ask Pi, or paste text/image/file…", "输入消息，或粘贴图片/文件…"],
    "btn.send": ["Send", "发送"],
    "popup.readyTitle": ["Service Ready", "服务启动完成"],
    "btn.goTest": ["Go to Test", "前往测试"],
    "btn.dismiss": ["Dismiss", "知道了"],
  };

  function formatBytes(bytes) {
    if (typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  }

  function getEffectiveInputFields(notebook) {
    const raw = notebook?.ui_schema?.inputs;
    if (Array.isArray(raw) && raw.length > 0) {
      return raw
        .filter((f) => f && typeof f === "object" && (typeof f.name === "string" || typeof f.key === "string"))
        .map((f) => {
          const fieldId = String(f.name || f.key || "").trim();
          return fieldId ? { ...f, key: fieldId, name: fieldId } : null;
        })
        .filter(Boolean);
    }
    const hasPreviewHtml =
      typeof notebook?.ui_schema?.preview_html === "string" &&
      Boolean(notebook.ui_schema.preview_html.trim());
    if (hasPreviewHtml && notebook?.ui_schema?.hide_default_inputs === true) {
      return [];
    }
    return [
      { key: "prompt", name: "prompt", label: L("Input", "输入"), type: "textarea", placeholder: L("Enter prompt or parameters", "输入提示词或参数") },
      { key: "files", name: "files", label: L("Files", "文件"), type: "file", multiple: true },
    ];
  }

  function validateAttachmentBounds(existingFiles, incomingFiles) {
    let total = 0;
    for (const item of Array.isArray(existingFiles) ? existingFiles : []) {
      total += Number(item?.size || 0);
    }
    for (const file of Array.isArray(incomingFiles) ? incomingFiles : []) {
      const size = Number(file?.size || 0);
      if (size > MAX_SINGLE_FILE_BYTES) {
        throw new Error(L(`File ${file?.name || ""} exceeds the 20 MiB limit`, `文件 ${file?.name || ""} 超过 20 MiB 上限`));
      }
      total += size;
      if (total > MAX_TOTAL_FILES_BYTES) {
        throw new Error(L("Total attachment size exceeds the 25 MiB limit", "附件总大小超过 25 MiB 上限"));
      }
    }
  }

  function buildNotebookRunPayload(notebook, formState = {}) {
    const fields = getEffectiveInputFields(notebook);
    const rawValues = formState.rawValues || {};
    const filesByField = formState.filesByField || {};
    const values = {};
    const files = [];

    for (const field of fields) {
      const key = field.key;
      const type = String(field.type || "text").toLowerCase();
      const label = field.label || key;

      if (FILE_FIELD_TYPES.has(type)) {
        const list = Array.isArray(filesByField[key]) ? filesByField[key] : [];
        if (field.required && list.length === 0) {
          throw new Error(L(`Please upload ${label}`, `请上传 ${label}`));
        }
        for (const item of list) {
          files.push({
            name: item.name || "file.bin",
            mime: item.mime || "application/octet-stream",
            base64: item.base64 || "",
          });
        }
        continue;
      }

      if (type === "checkbox" || type === "boolean") {
        values[key] = Boolean(
          Object.prototype.hasOwnProperty.call(rawValues, key) ? rawValues[key] : field.default
        );
        continue;
      }

      const rawVal = Object.prototype.hasOwnProperty.call(rawValues, key)
        ? rawValues[key]
        : field.default;

      if (type === "number" || type === "slider" || type === "range" || type === "seed") {
        const str = rawVal === undefined || rawVal === null ? "" : String(rawVal).trim();
        if (!str) {
          if (field.required) throw new Error(L(`Please enter ${label}`, `请填写 ${label}`));
          continue;
        }
        const num = Number(str);
        if (!Number.isFinite(num)) {
          throw new Error(L(`${label} must be a valid number`, `${label} 必须是有效数字`));
        }
        values[key] = num;
        continue;
      }

      const str = rawVal === undefined || rawVal === null ? "" : String(rawVal);
      if (field.required && !str.trim()) {
        throw new Error(L(`Please enter ${label}`, `请填写 ${label}`));
      }
      if (str !== "" || field.required) {
        values[key] = str;
      }
    }

    const keepAliveRaw = formState.keepAliveSeconds;
    const keepAliveSeconds =
      keepAliveRaw === "" || keepAliveRaw === undefined || keepAliveRaw === null
        ? 1800
        : Number(keepAliveRaw);
    const useDriveCache = formState.useDriveCache !== false;
    const driveCacheDir = String(formState.driveCacheDir || "").trim() || DEFAULT_DRIVE_CACHE_DIR;

    const payload = {
      values,
      files,
      keep_alive_seconds: keepAliveSeconds,
      use_drive_cache: useDriveCache,
      drive_cache_dir: driveCacheDir,
      async: formState.async !== false,
    };
    if (formState.spec) {
      payload.spec = formState.spec;
    }
    return payload;
  }

  function compactRunPayloadForSnippet(body) {
    const clone = JSON.parse(JSON.stringify(body || {}));
    // External business API snippets must NOT expose infrastructure settings
    // (GPU spec, keep-alive, Drive cache); Studio manages those internally.
    for (const infraKey of [
      "spec",
      "keep_alive_seconds",
      "use_drive_cache",
      "save_outputs_to_drive",
      "drive_cache_dir",
      "async",
      "confirm_cu",
      "confirmed_positive_balance",
      "allow_hf_runtime",
    ]) {
      delete clone[infraKey];
    }
    const trimBase64 = (val) =>
      typeof val === "string" && val.length > 120 ? `${val.slice(0, 24)}...<base64>` : val;
    if (Array.isArray(clone.files) && clone.files.length > 0) {
      clone.files = clone.files.map((f) => ({ ...f, base64: trimBase64(f.base64) }));
    } else {
      delete clone.files;
    }
    return clone;
  }

  function generateNotebookApiSnippets(
    notebook,
    runPayload,
    origin = "http://127.0.0.1:8870",
    keyFile = "../.local-inference-key",
    authEnabled = true
  ) {
    if (!notebook || !notebook.id) {
      return { curl: "", python: "" };
    }
    const baseOrigin = origin || "http://127.0.0.1:8870";
    const keyPath = keyFile || "../.local-inference-key";
    const endpoint = `/api/notebooks/${encodeURIComponent(notebook.id)}/run`;
    const fullUrl = `${baseOrigin}${endpoint}`;
    const displayBody = compactRunPayloadForSnippet(runPayload || { values: {} });
    if (notebook.kind === "training" || notebook.kind === "finetune") {
      displayBody.async = true;
    }
    const jsonPretty = JSON.stringify(displayBody, null, 2);
    const safeShellKeyPath = keyPath.replace(/'/g, "'\\''");
    const safeShellJson = jsonPretty.replace(/'/g, "'\\''");

    const curl = authEnabled
      ? [
          `KEY="$(tr -d '\\n' < '${safeShellKeyPath}')"`,
          `curl -sS -X POST '${fullUrl}' \\`,
          `  -H "Authorization: Bearer \${KEY}" \\`,
          `  -H "Content-Type: application/json" \\`,
          `  -d '${safeShellJson}'`,
        ].join("\n")
      : [
          `curl -sS -X POST '${fullUrl}' \\`,
          `  -H "Content-Type: application/json" \\`,
          `  -d '${safeShellJson}'`,
        ].join("\n");

    const openAiRelevant =
      notebook.kind === "inference" &&
      Boolean(notebook.model) &&
      (notebook.runner === "sglang" || notebook.runner === "transformers");
    const openAiKeyArg = authEnabled ? "KEY" : '"local"';
    const openAiHint = openAiRelevant
      ? L(
          `# OpenAI-compatible API: OpenAI(base_url="${baseOrigin}/v1", api_key=${openAiKeyArg}) -> POST /v1/chat/completions\n`,
          `# OpenAI 兼容接口: OpenAI(base_url="${baseOrigin}/v1", api_key=${openAiKeyArg}) -> POST /v1/chat/completions\n`
        )
      : "";
    const safePyJson = jsonPretty.replace(/\\/g, "\\\\").replace(/'''/g, "\\'\\'\\'");
    const python = authEnabled
      ? [
          "import json, pathlib, requests",
          "",
          `KEY = pathlib.Path(${JSON.stringify(keyPath)}).read_text().strip()`,
          openAiHint + `payload = json.loads('''\n${safePyJson}\n''')`,
          "resp = requests.post(",
          `    ${JSON.stringify(fullUrl)},`,
          '    headers={"Authorization": f"Bearer {KEY}"},',
          "    json=payload,",
          "    timeout=600,",
          ")",
          "resp.raise_for_status()",
          "print(json.dumps(resp.json(), ensure_ascii=False, indent=2))",
        ].join("\n")
      : [
          "import json, requests",
          "",
          openAiHint + `payload = json.loads('''\n${safePyJson}\n''')`,
          "resp = requests.post(",
          `    ${JSON.stringify(fullUrl)},`,
          "    json=payload,",
          "    timeout=600,",
          ")",
          "resp.raise_for_status()",
          "print(json.dumps(resp.json(), ensure_ascii=False, indent=2))",
        ].join("\n");

    return { curl, python };
  }

  function detectNotebookServiceInfo(
    notebook,
    warmRuntime = null,
    origin = "http://127.0.0.1:8870",
    keyFile = "../.local-inference-key",
    authEnabled = true
  ) {
    if (!notebook || !notebook.id) {
      return { declaresService: false, isOpenAi: false, live: false };
    }
    const baseOrigin = origin || "http://127.0.0.1:8870";
    const keyPath = keyFile || "../.local-inference-key";
    const safeShellKeyPath = keyPath.replace(/'/g, "'\\''");
    const serviceBaseUrl = `${baseOrigin}/api/notebooks/${encodeURIComponent(notebook.id)}/service`;
    const openaiBaseUrl = `${serviceBaseUrl}/v1`;
    const topOpenaiBaseUrl = `${baseOrigin}/v1`;
    const loadCode = String(notebook.load_code || "");
    const apiExample = String(notebook.api_example || "");
    const combined = `${loadCode}\n${apiExample}`;
    const hasLiveProxy = Boolean(warmRuntime && (warmRuntime.service_proxy || warmRuntime.service_port));
    const declaresService =
      hasLiveProxy ||
      notebook.runner === "sglang" ||
      /STATE\s*\[\s*['"]service_url['"]\s*\]|\buvicorn\b|\bfastapi\b|\bflask\b|\bgradio\b|vllm\s+serve|\bsglang\b|\bollama\b|\bcomfy|\bHTTPServer\b|\bThreadingHTTPServer\b|\baiohttp\b/i.test(
        loadCode
      ) ||
      /\/api\/notebooks\/[^/\s'"]+\/service\b/i.test(apiExample);
    const isOpenAi =
      Boolean(warmRuntime?.service_model) ||
      notebook.runner === "sglang" ||
      /vllm\s+serve|vllm\.entrypoints\.openai|\bsglang\b|\bollama\b|\/v1\/chat\/completions|STATE\s*\[\s*['"]service_model['"]\s*\]/i.test(
        combined
      );
    const serviceModel = String(warmRuntime?.service_model || notebook.model || "").trim();
    const servicePort = warmRuntime?.service_port ? Number(warmRuntime.service_port) : null;
    const directCurl = isOpenAi
      ? authEnabled
        ? [
            `KEY="$(tr -d '\\n' < '${safeShellKeyPath}')"`,
            `curl -N -sS -X POST '${openaiBaseUrl}/chat/completions' \\`,
            `  -H "Authorization: Bearer \${KEY}" \\`,
            `  -H "Content-Type: application/json" \\`,
            `  -d '${JSON.stringify(
              {
                model: serviceModel || "default",
                messages: [{ role: "user", content: "Hello" }],
                stream: true,
              },
              null,
              2
            ).replace(/'/g, "'\\''")}'`,
          ].join("\n")
        : [
            `curl -N -sS -X POST '${openaiBaseUrl}/chat/completions' \\`,
            `  -H "Content-Type: application/json" \\`,
            `  -d '${JSON.stringify(
              {
                model: serviceModel || "default",
                messages: [{ role: "user", content: "Hello" }],
                stream: true,
              },
              null,
              2
            ).replace(/'/g, "'\\''")}'`,
          ].join("\n")
      : authEnabled
        ? [
            `KEY="$(tr -d '\\n' < '${safeShellKeyPath}')"`,
            `# Append any HTTP route exposed by the VM service (GET/POST/PUT/PATCH/DELETE, SSE, multipart upload, binary):`,
            `curl -sS '${serviceBaseUrl}/health' \\`,
            `  -H "Authorization: Bearer \${KEY}"`,
          ].join("\n")
        : [
            `# Append any HTTP route exposed by the VM service (GET/POST/PUT/PATCH/DELETE, SSE, multipart upload, binary):`,
            `curl -sS '${serviceBaseUrl}/health'`,
          ].join("\n");
    return {
      declaresService,
      isOpenAi,
      live: hasLiveProxy,
      servicePort,
      serviceModel,
      serviceBaseUrl,
      openaiBaseUrl,
      topOpenaiBaseUrl,
      keyPath,
      directCurl,
    };
  }

  function extractHfRepo(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return null;

    if (/^https?:\/\//i.test(trimmed)) {
      let parsed;
      try {
        parsed = new URL(trimmed);
      } catch {
        return null;
      }
      const host = parsed.hostname.toLowerCase();
      if (host !== "huggingface.co" && host !== "www.huggingface.co" && host !== "hf.co") {
        return null;
      }
      const segments = parsed.pathname.split("/").filter(Boolean);
      if (segments.length >= 2 && !["datasets", "spaces", "docs", "models"].includes(segments[0])) {
        const candidate = `${segments[0]}/${segments[1]}`;
        return HF_REPO_RE.test(candidate) ? candidate : null;
      }
      if (segments.length >= 3 && segments[0] === "models") {
        const candidate = `${segments[1]}/${segments[2]}`;
        return HF_REPO_RE.test(candidate) ? candidate : null;
      }
      return null;
    }

    if (HF_REPO_RE.test(trimmed)) return trimmed;
    if (DIRECT_WEIGHT_RE.test(trimmed)) return trimmed;
    return null;
  }

  function classifyQuickInput(raw) {
    const trimmed = String(raw || "").trim();
    if (!trimmed) return null;

    const repo = extractHfRepo(trimmed);
    if (repo) {
      return {
        type: "model",
        model: repo,
        payload: { model: repo, auto_adapt: true },
      };
    }

    const title = trimmed.replace(/\s+/g, " ").slice(0, 40);
    return {
      type: "prompt",
      prompt: trimmed,
      payload: { prompt: trimmed, title, auto_adapt: true },
    };
  }

  function validateGoogleAuthUrl(rawUrl) {
    if (typeof rawUrl !== "string" || !rawUrl.trim()) return null;
    let parsed;
    try {
      parsed = new URL(rawUrl.trim());
    } catch {
      return null;
    }
    if (parsed.protocol !== "https:") return null;
    if (parsed.username || parsed.password) return null;
    const host = parsed.hostname.toLowerCase();
    const isGoogle =
      host === "accounts.google.com" ||
      (host.endsWith(".google.com") && host.length > ".google.com".length);
    return isGoogle ? parsed.href : null;
  }

  function isSafeArtifactUrl(rawUrl) {
    if (typeof rawUrl !== "string") return false;
    const trimmed = rawUrl.trim();
    if (!trimmed) return false;
    if (trimmed.startsWith("/api/jobs/") && !trimmed.startsWith("//")) return true;
    if (trimmed.startsWith("blob:")) return true;
    if (/^data:(image|audio|video)\/[a-z0-9.+-]+;base64,/i.test(trimmed)) return true;
    return false;
  }

  function formatHudValue(val) {
    if (val === undefined || val === null || val === "") return "—";
    if (typeof val === "number") {
      if (!Number.isFinite(val)) return String(val);
      if (Number.isInteger(val)) return String(val);
      return Number(val.toFixed(4)).toString();
    }
    if (typeof val === "boolean") return val ? "true" : "false";
    if (typeof val === "object") {
      try {
        return JSON.stringify(val);
      } catch {
        return String(val);
      }
    }
    return String(val);
  }

  function mergeHudMetrics(schemaHud, jobHud) {
    const schemaList = Array.isArray(schemaHud) ? schemaHud : [];
    const live = jobHud && typeof jobHud === "object" && !Array.isArray(jobHud) ? jobHud : {};
    const updatedAt = typeof live._updated_at === "string" ? live._updated_at : null;
    const seen = new Set();
    const metrics = [];

    for (const def of schemaList) {
      if (!def || typeof def !== "object" || typeof def.key !== "string" || !def.key || def.key.startsWith("_")) {
        continue;
      }
      seen.add(def.key);
      const rawVal = Object.prototype.hasOwnProperty.call(live, def.key) ? live[def.key] : undefined;
      const hasValue = rawVal !== undefined && rawVal !== null && rawVal !== "";
      metrics.push({
        key: def.key,
        label: def.label || def.key,
        value: rawVal,
        formattedValue: formatHudValue(rawVal),
        unit: def.unit || "",
        hasValue,
      });
    }

    for (const [key, rawVal] of Object.entries(live)) {
      if (!key || key.startsWith("_") || seen.has(key)) continue;
      const hasValue = rawVal !== undefined && rawVal !== null && rawVal !== "";
      metrics.push({
        key,
        label: key,
        value: rawVal,
        formattedValue: formatHudValue(rawVal),
        unit: "",
        hasValue,
      });
    }

    return { metrics, updatedAt };
  }

  function getWarmRuntime(state) {
    if (!state || typeof state !== "object") return null;
    if (state.warm && typeof state.warm === "object") return state.warm;
    if (state.warm_runtime && typeof state.warm_runtime === "object") return state.warm_runtime;
    if (state.runtime && typeof state.runtime === "object") return state.runtime;
    if (Array.isArray(state.runtimes) && state.runtimes.length > 0) return state.runtimes[0];
    if (Array.isArray(state.warm_runtimes) && state.warm_runtimes.length > 0) return state.warm_runtimes[0];
    if (state.endpoint) return state;
    return null;
  }

  function getWarmRuntimes(state) {
    if (!state || typeof state !== "object") return [];
    if (Array.isArray(state.runtimes)) {
      return state.runtimes.filter((r) => r && typeof r === "object" && (r.endpoint || r.spec || r.gpu || r.model));
    }
    if (Array.isArray(state.warm_runtimes)) {
      return state.warm_runtimes.filter((r) => r && typeof r === "object" && (r.endpoint || r.spec || r.gpu || r.model));
    }
    const single = getWarmRuntime(state);
    return single ? [single] : [];
  }

  function computeRemainingSeconds(warm) {
    if (!warm || warm.always_on || warm.keep_alive_seconds === -1) return null;
    const direct = warm.remaining_seconds ?? warm.ttl_remaining_seconds ?? warm.idle_remaining_seconds;
    if (typeof direct === "number" && Number.isFinite(direct)) {
      return Math.max(0, Math.round(direct));
    }
    if (warm.expires_idle_at) {
      const ts = Date.parse(warm.expires_idle_at);
      if (!Number.isNaN(ts)) {
        return Math.max(0, Math.round((ts - Date.now()) / 1000));
      }
    }
    return null;
  }

  function formatGpuLabel(gpu, spec) {
    if (gpu) return String(gpu).replace(/^NVIDIA\s+/i, "");
    if (spec) {
      const shape = (spec.shape || "").replace("SHAPE_", "");
      const acc = spec.accelerator || "GPU";
      return shape === "HIGHMEM" ? `${acc} Highmem` : acc;
    }
    return "GPU";
  }

  function formatGpuShortLabel(gpu, spec) {
    if (spec && spec.accelerator) {
      const shape = (spec.shape || "").replace("SHAPE_", "");
      const acc = String(spec.accelerator).trim();
      if (acc) return shape === "HIGHMEM" ? `${acc} Highmem` : acc;
    }
    return formatGpuLabel(gpu, spec);
  }

  function formatShortDuration(sec) {
    if (sec == null || !Number.isFinite(sec)) return "";
    if (sec < 60) return `${sec}s`;
    const mins = Math.floor(sec / 60);
    const rem = sec % 60;
    return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`;
  }

  function formatWarmRuntimeSummary(state) {
    const runtimes = getWarmRuntimes(state);
    const liveList = state?.live_assignments ?? state?.assignments;
    const activeAssignmentsCount = Array.isArray(liveList) ? liveList.length : null;

    if (runtimes.length === 0) {
      return {
        active: false,
        busy: false,
        alwaysOn: false,
        remainingSeconds: null,
        gpuLabel: "",
        model: "",
        count: 0,
        activeAssignmentsCount,
        text: activeAssignmentsCount > 0
          ? L(`Unmanaged · ${activeAssignmentsCount} active`, `未托管 · 活跃 ${activeAssignmentsCount}`)
          : L("Idle", "未运行"),
      };
    }

    if (runtimes.length > 1) {
      const anyBusy = runtimes.some((r) => Boolean(r.busy || r.state === "busy"));
      const allAlwaysOn = runtimes.every((r) => Boolean(r.always_on || r.keep_alive_seconds === -1));
      const gpuList = runtimes.map((r) => formatGpuLabel(r.gpu, r.spec)).join(" + ");
      return {
        active: true,
        busy: anyBusy,
        alwaysOn: allAlwaysOn,
        remainingSeconds: null,
        gpuLabel: gpuList,
        model: runtimes.map((r) => r.model || "").filter(Boolean).join(", "),
        count: runtimes.length,
        activeAssignmentsCount,
        text: anyBusy
          ? L(`Running · ${runtimes.length} GPUs (${gpuList})`, `运行中 · ${runtimes.length} 台 (${gpuList})`)
          : L(`${runtimes.length} online · ${gpuList}`, `${runtimes.length} 台在线 · ${gpuList}`),
      };
    }

    const warm = runtimes[0];
    const busy = Boolean(warm.busy || warm.state === "busy");
    const alwaysOn = Boolean(warm.always_on || warm.keep_alive_seconds === -1);
    const remainingSeconds = computeRemainingSeconds(warm);
    const gpuLabel = formatGpuLabel(warm.gpu, warm.spec);
    const modelShort = warm.model
      ? String(warm.model).split("/").pop()
      : warm.adopted && !warm.notebook_id
        ? L("Unassigned", "未绑定")
        : warm.recovered && warm.needs_kernel_restart
          ? L("Recovered", "已恢复")
          : "";
    const ttlLabel = alwaysOn
      ? L("Always On", "一直保活")
      : remainingSeconds != null
        ? L(`${formatShortDuration(remainingSeconds)} left`, `剩余 ${formatShortDuration(remainingSeconds)}`)
        : null;

    const parts = [
      busy ? L("Running", "运行中") : null,
      gpuLabel,
      modelShort || null,
      ttlLabel,
    ].filter(Boolean);

    return {
      active: true,
      busy,
      alwaysOn,
      remainingSeconds,
      gpuLabel,
      model: warm.model || "",
      count: 1,
      activeAssignmentsCount,
      text: parts.join(" · "),
    };
  }

  const GPU_VRAM_GB = {
    "T4:SHAPE_STANDARD": 16,
    "T4:SHAPE_HIGHMEM": 16,
    "V100:SHAPE_STANDARD": 16,
    "L4:SHAPE_STANDARD": 24,
    "A10G:SHAPE_STANDARD": 24,
    "A100:SHAPE_STANDARD": 40,
    "A100:SHAPE_HIGHMEM": 80,
    "L40S:SHAPE_STANDARD": 48,
    "H100:SHAPE_STANDARD": 80,
    "G4:SHAPE_STANDARD": 96,
    "H200:SHAPE_STANDARD": 141,
    "B200:SHAPE_STANDARD": 180,
  };

  const VRAM_HINT_RE = /(?:需(?:要)?|至少|最低|>=|≥|min(?:imum)?\s*vram|vram)[^\d\n]{0,12}(\d{1,3})\s*g(?:b)?/gi;

  function getSpecVramGb(spec) {
    if (!spec || typeof spec !== "object") return null;
    if (typeof spec.vram_gb === "number" && spec.vram_gb > 0) return spec.vram_gb;
    const key = spec.key && typeof spec.key === "object" ? spec.key : spec;
    const acc = String(key.accelerator || "").trim().toUpperCase();
    const shape = String(key.shape || "SHAPE_STANDARD").trim().toUpperCase();
    if (!acc) return null;
    return GPU_VRAM_GB[`${acc}:${shape}`] ?? GPU_VRAM_GB[`${acc}:SHAPE_STANDARD`] ?? null;
  }

  function getNotebookMinVramGb(nb) {
    if (!nb || typeof nb !== "object") return 0;
    const explicit = Number(nb.min_vram_gb);
    if (Number.isFinite(explicit) && explicit > 0) return Math.round(explicit);
    const texts = [String(nb.ui_schema?.notes || ""), String(nb.description || "")];
    let found = 0;
    for (const txt of texts) {
      VRAM_HINT_RE.lastIndex = 0;
      let m;
      while ((m = VRAM_HINT_RE.exec(txt)) !== null) {
        const val = Number(m[1]);
        if (val >= 4 && val <= 1024 && val > found) found = val;
      }
    }
    return found;
  }

  const DEFAULT_GPU_SPECS = [
    { key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 16 },
    { key: { variant: "VARIANT_GPU", accelerator: "T4", shape: "SHAPE_HIGHMEM" }, eligible: true, vram_gb: 16 },
    { key: { variant: "VARIANT_GPU", accelerator: "L4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 24 },
    { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 40 },
    { key: { variant: "VARIANT_GPU", accelerator: "A100", shape: "SHAPE_HIGHMEM" }, eligible: true, vram_gb: 80 },
    { key: { variant: "VARIANT_GPU", accelerator: "H100", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 80 },
    { key: { variant: "VARIANT_GPU", accelerator: "G4", shape: "SHAPE_STANDARD" }, eligible: true, vram_gb: 96 },
  ];
  function getKindLabel(kind) {
    const map = {
      inference: L("Inference", "推理"),
      training: L("Training", "训练"),
      finetune: L("Fine-tune", "微调"),
      custom: L("Custom", "自定义"),
    };
    return map[kind] || kind || L("Custom", "自定义");
  }
  const KIND_LABELS = {
    inference: "inference",
    training: "training",
    finetune: "finetune",
    custom: "custom",
  };
  const SAFE_SLUG_RE = /^[A-Za-z0-9_-]{1,128}$/;
  function getStageName(key) {
    const map = {
      allocate: L("Allocate", "分配"),
      mount_drive: L("Mount Drive", "挂载 Drive"),
      load: L("Load", "加载"),
      infer: L("Run", "执行"),
      return: L("Return", "返回"),
      release: L("Release", "释放"),
    };
    return map[key] || key;
  }
  function getStatusLabel(status) {
    const map = {
      queued: L("Queued", "排队中"),
      running: L("Running", "运行中"),
      cancelling: L("Stopping", "停止中"),
      succeeded: L("Done", "完成"),
      failed: L("Failed", "失败"),
      cancelled: L("Stopped", "已停止"),
      completed: L("Done", "完成"),
    };
    return map[status] || status;
  }
  const FILE_ACCEPT_MAP = {
    image: "image/*",
    video: "video/*",
    audio: "audio/*",
    file: "*/*",
  };

  function bytesToBase64(bytes) {
    const chunkSize = 8192;
    let binary = "";
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const slice = bytes.subarray(i, i + chunkSize);
      binary += String.fromCharCode.apply(null, slice);
    }
    return btoa(binary);
  }

  function parseExtraPackages(raw) {
    return String(raw || "")
      .split(/[\s,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  function parseCustomModelsInput(raw, { contextWindow = null, maxTokens = null } = {}) {
    const ids = String(raw || "")
      .split(/[\n,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    const seen = new Set();
    const models = [];
    for (const id of ids) {
      if (seen.has(id)) continue;
      seen.add(id);
      const item = { id, name: id, reasoning: false };
      if (Number.isFinite(contextWindow) && contextWindow > 0) {
        item.contextWindow = Math.round(contextWindow);
      }
      if (Number.isFinite(maxTokens) && maxTokens > 0) {
        item.maxTokens = Math.round(maxTokens);
      }
      models.push(item);
    }
    return models;
  }

  function formatDurationMs(ms) {
    if (ms == null || !Number.isFinite(ms)) return "—";
    return `${(ms / 1000).toFixed(1)}s`;
  }

  function formatErrorDetail(detail) {
    if (detail == null || detail === "") return "";
    if (typeof detail === "string") return detail;
    try {
      return JSON.stringify(detail);
    } catch {
      return String(detail);
    }
  }

  function formatError(err) {
    if (!err) return L("Unknown error", "未知错误");
    const base = err.message || String(err);
    const detail = formatErrorDetail(err.detail ?? err.data?.detail ?? err.data?.error_detail);
    if (detail && !base.includes(detail)) {
      return L(`${base} (${detail})`, `${base}（${detail}）`);
    }
    return base;
  }

  function formatTier(tier) {
    if (!tier) return "";
    const map = {
      SUBSCRIPTION_TIER_NONE: "Free",
      SUBSCRIPTION_TIER_PRO: "Pro",
      SUBSCRIPTION_TIER_PRO_PLUS: "Pro+",
    };
    return map[tier] || String(tier);
  }

  function formatCuBalance(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return "";
    return String(Number(Math.max(0, n).toFixed(2)));
  }

  function formatCuRemainingTime(usage, { elapsedSec = 0, activeAssignmentsCount = 0 } = {}) {
    if (!usage || typeof usage !== "object") return null;
    const balance = Number(usage.paid_compute_units_balance);
    const rate = Number(usage.consumption_rate_hourly);
    const hasReportedCount = usage.assignments_count != null && usage.assignments_count !== "";
    const reportedCount = hasReportedCount ? Number(usage.assignments_count) : null;
    const extraCount = Number(activeAssignmentsCount) || 0;

    if (!Number.isFinite(balance) || !Number.isFinite(rate) || rate <= 0) return null;
    if (hasReportedCount && Number.isFinite(reportedCount) && reportedCount <= 0 && extraCount <= 0) {
      return null;
    }

    const activeCount = Math.max(
      Number.isFinite(reportedCount) && reportedCount > 0 ? reportedCount : 0,
      extraCount > 0 ? extraCount : 0,
      1
    );
    const consumedSinceSnap = (rate * Math.max(0, Number(elapsedSec) || 0)) / 3600;
    const liveBalance = Math.max(0, balance - consumedSinceSnap);
    const totalMins = Math.max(0, Math.floor((liveBalance / rate) * 60));
    const hours = Math.floor(totalMins / 60);
    const mins = totalMins % 60;
    const text = L(`${hours}h ${mins}m`, `${hours}小时${mins}分钟`);
    const level = totalMins < 30 ? "err" : totalMins < 120 ? "warn" : "ok";
    return {
      text,
      hours,
      mins,
      totalMins,
      liveBalance,
      rate,
      count: activeCount,
      level,
    };
  }

  const AUTO_DIAGNOSE_SKIP_ERROR_CODES = new Set([
    "drive_auth_required",
    "insufficient_vram",
    "runtime_limit_reached",
    "too_many_assignments",
    "assign_failed",
    "no_runtimes",
    "assign_timeout",
    "account_denylisted",
    "insufficient_quota",
    "colab_api_not_enabled",
    "colab_api_project_required",
    "colab_unavailable",
    "no_warm_runtime",
    "cleanup_pending",
    "reuse_runtime_busy",
    "reuse_runtime_not_found",
    "reuse_runtime_reclaimed",
    "kernel_transport_error",
    "network_error",
    "drive_network_error",
    "drive_propagation_failed",
    "drive_scope_required",
    "missing_colab_scope",
    "auth_required",
    "auth_expired",
    "not_authenticated",
    "runtime_not_found",
    "list_runtimes_failed",
    "release_before_switch_failed",
    "cold_start_requires_spec",
    "runtime_busy",
    "interact_busy",
    "cancelled",
  ]);
  const MEDIA_OUTPUT_TYPES = new Set(["image", "video", "audio", "3d"]);
  const LOG_ANOMALY_RULES = [
    {
      re: /dropped unsupported pipeline args?:\s*(\[[^\]]+\])/i,
      describe: (m) => L(`pipeline dropped args ${m[1]}`, `Pipeline 丢弃了不支持的参数 ${m[1]}`),
    },
    {
      re: /audio written:\s*(?:0|1)\s*hz\b/i,
      describe: () => L("audio sample rate corrupted (0/1 Hz)", "音频采样率异常（0/1 Hz）"),
    },
    {
      re: /encode_video via [^\n]+ failed:/i,
      describe: () => L("video encoding helper failed", "视频编码失败"),
    },
    {
      re: /\bsilent video\b|mux(?:ing)? (?:audio )?failed/i,
      describe: () => L("audio muxing failed (silent video)", "音视频封装失败（无声视频）"),
    },
    {
      re: /traceback \(most recent call last\)/i,
      describe: () => L("Python traceback detected in logs", "运行日志中存在 Python Traceback"),
    },
    {
      re: /cuda out of memory/i,
      describe: () => L("CUDA out of memory", "显存不足 (CUDA OOM)"),
    },
    {
      re: /failed to (?:load|encode|decode|save|mux|export)\b[^\n]*/i,
      describe: (m) => m[0].slice(0, 120),
    },
  ];

  function detectJobRunIssues(job, nb = null) {
    if (!job || typeof job !== "object") return null;
    if (job.load_only) return null;
    if (!["failed", "succeeded"].includes(job.status)) return null;
    const errCode = String(job.error_code || "").trim();
    if (errCode && AUTO_DIAGNOSE_SKIP_ERROR_CODES.has(errCode)) return null;

    if (job.status === "failed") {
      // Allocation-phase failures happen before any Notebook script executes (e.g. Colab 503 pool busy)
      // and should never auto-trigger Pi Agent to rewrite the Notebook.
      if (job.phase === "allocate") return null;
      const errMsg = String(job.error || L("Run failed", "执行失败")).trim().slice(0, 180);
      return { kind: "failed", reasons: [errMsg], summary: errMsg };
    }

    const reasons = [];
    const outType = String(nb?.ui_schema?.output_type || "").trim().toLowerCase();
    const arts = Array.isArray(job.artifacts)
      ? job.artifacts
      : Array.isArray(job.result?.artifacts)
        ? job.result.artifacts
        : [];
    const resultVal = job.result && typeof job.result.value === "object" ? job.result.value : null;
    const isInteractiveSessionInit = Boolean(
      resultVal && (resultVal.session_ready === true || resultVal.interactive === true || resultVal.quiet === true)
    );
    if (MEDIA_OUTPUT_TYPES.has(outType) && arts.length === 0 && !isInteractiveSessionInit) {
      reasons.push(
        L(
          `expected ${outType} artifact, but 0 files were produced`,
          `预期生成 ${outType} 产物，但输出文件数为 0`
        )
      );
    }
    const logText = Array.isArray(job.logs) ? job.logs.join("\n") : "";
    if (logText) {
      for (const rule of LOG_ANOMALY_RULES) {
        const m = rule.re.exec(logText);
        if (m) {
          const desc = rule.describe(m);
          if (desc && !reasons.includes(desc)) reasons.push(desc);
        }
      }
    }
    if (reasons.length === 0) return null;
    return { kind: "anomaly", reasons, summary: reasons.join("; ") };
  }

  function isSeedField(field) {
    if (!field || typeof field !== "object") return false;
    const type = String(field.type || "").toLowerCase();
    const key = String(field.key || field.name || "").trim();
    if (type === "seed" || field.randomize === true) return true;
    return (type === "number" || type === "integer" || type === "text") && /(?:^|_)seed$/i.test(key);
  }

  function rollRandomSeed(cryptoObj = null) {
    const c = cryptoObj || (typeof globalThis !== "undefined" ? globalThis.crypto : null);
    if (c && typeof c.getRandomValues === "function") {
      const arr = new Uint32Array(1);
      c.getRandomValues(arr);
      return arr[0] % 2147483647;
    }
    return Math.floor(Math.random() * 2147483647);
  }

  function createPanelApp(env) {
    const {
      document,
      window,
      fetch,
      sessionStorage,
      localStorage: localStore,
      location,
      history,
      navigator,
      setTimeout: scheduleTimeout,
      clearTimeout: cancelTimeout,
      Option: OptionCtor,
      now: getNow = () => Date.now(),
    } = env;

    const $ = (id) => document.getElementById(id);

    let token = sessionStorage.getItem("panelSession") || "";
    let loginAttempt = sessionStorage.getItem("colabAttempt") || "";
    let destroyed = false;
    let bgPollTimer = null;
    let netPollTimer = null;
    let netCheckInFlight = false;
    let lastNetStatus = null;
    let lastNetCheckAt = 0;
    const NET_POLL_INTERVAL_MS = 60000;
    let jobPollTimer = null;
    let healthKeyFile = "../.local-inference-key";
    let healthRequiresKey = false;
    let healthAuthEnabled = true;
    let runtimeState = null;
    let accountInfo = null;
    let accountUsageAt = 0;
    let accountHadVerifiedIdentity = false;
    let accountLastEmail = "";
    let accountNetworkDegraded = false;
    let lastDriveSyncInfo = null;
    let localeUserToggled = false;
    setLocale(localStore?.getItem("panelLocale") || "en");

    function applyStaticI18n() {
      const idx = getLocale() === "zh" ? 1 : 0;
      if (document?.documentElement) {
        document.documentElement.lang = idx === 1 ? "zh-CN" : "en";
      }
      const locBtn = $("btn-locale");
      if (locBtn) {
        locBtn.textContent = idx === 1 ? "EN" : "中文";
        locBtn.title = idx === 1 ? "Switch to English" : "切换为中文";
      }
      if (typeof document.querySelectorAll === "function") {
        for (const el of document.querySelectorAll("[data-i18n]")) {
          const entry = STATIC_I18N[el.getAttribute("data-i18n")];
          if (entry) el.textContent = entry[idx];
        }
        for (const el of document.querySelectorAll("[data-i18n-placeholder]")) {
          const entry = STATIC_I18N[el.getAttribute("data-i18n-placeholder")];
          if (entry) el.placeholder = entry[idx];
        }
        for (const el of document.querySelectorAll("[data-i18n-aria-label]")) {
          const entry = STATIC_I18N[el.getAttribute("data-i18n-aria-label")];
          if (entry) el.setAttribute("aria-label", entry[idx]);
        }
        for (const el of document.querySelectorAll("[data-i18n-title]")) {
          const entry = STATIC_I18N[el.getAttribute("data-i18n-title")];
          if (entry) el.title = entry[idx];
        }
      }
      if (typeof syncPiAutoGpuTestTooltip === "function") {
        syncPiAutoGpuTestTooltip();
      }
      if (typeof syncChatComposerState === "function") {
        syncChatComposerState();
      }
    }

    function applyLocale(nextRaw, { persistLocal = true, persistRemote = false, rerender = true } = {}) {
      const next = setLocale(nextRaw);
      if (persistLocal && localStore) {
        try {
          localStore.setItem("panelLocale", next);
        } catch {
          // Ignore storage error
        }
      }
      applyStaticI18n();
      if (rerender) {
        if (lastDriveSyncInfo) renderDriveSyncStatus(lastDriveSyncInfo);
        if (lastNetStatus) renderLiveNetworkBar(lastNetStatus);
        if (piStatus) renderPiStatus(piStatus);
        if (piCatalog) renderPiCatalog(piCatalog);
        populateSpecOptions(null, {
          minVramGb: getNotebookMinVramGb(activeNotebook),
          keepSpec: getActiveSpecForNotebook(activeNotebook),
        });
        if (activeNotebook) applyNotebookSpecOptions(activeNotebook);
        if (runtimeState) renderRuntime(runtimeState, { showLive: false });
        if (accountInfo) renderAccountAndCuEta();
        renderNotebookList();
        renderActiveWorkbench({ preserveValues: true });
      }
      if (persistRemote) {
        persistStudioSettingsQuiet({ ui_locale: next });
      }
    }
    let accountQuietInFlight = false;
    let lastWarmEndpoint = "";
    let lastWarmReuseSig = "";
    let lastActiveNbWarmKey = "";
    let lastObservedJobPhase = "";
    let allAvailableSpecs = DEFAULT_GPU_SPECS;
    let currentCandidateSpecs = [];
    let piStatus = null;
    let notebooks = [];
    let activeNotebook = null;
    let jobsList = [];
    let selectedJobId = null;
    let renderedLogJobId = null;
    let renderedLogText = "";
    let logsAutoFollow = true;
    let logsUserToggledOpen = false;
    let logsDetailsEl = null;
    let logsSummaryEl = null;
    let logsPreEl = null;
    const startingNotebookIds = new Set();
    const dirtyLoadParamNotebookIds = new Set();
    const previewServiceAborts = new Map();
    const previewServiceSockets = new Map();

    function closePreviewFrameSockets(frameId) {
      const prefix = `${frameId}:`;
      for (const [k, ws] of previewServiceSockets.entries()) {
        if (!frameId || k.startsWith(prefix)) {
          previewServiceSockets.delete(k);
          try {
            ws.close(1000, "Preview closed");
          } catch {}
        }
      }
    }
    let driveAuthRefreshInFlight = false;
    let pageReturnInFlight = false;
    let lastPageReturnAt = 0;
    const knownJobStatuses = new Map();
    const notifiedReadyJobs = new Set();
    const notifiedDriveAuthJobs = new Set();
    const autoRefreshedDriveAuthJobIds = new Set();
    let globalPopupNotebookId = null;
    let fieldControls = new Map();
    let filesByField = {};
    let fileFieldsMeta = [];
    let lastActiveFileFieldKey = null;
    let fileSeq = 0;
    let onFixWithPi = null;
    let piCatalog = null;
    let globalChatHistory = [];
    const piActivityByNb = new Map();
    const piRunsByKey = new Map();
    let pendingAdaptSession = null;
    let viewingAdaptSession = false;
    let piActivityTimer = null;
    const chatErrorsByNb = new Map();
    let chatAttachments = [];
    let quickAttachments = [];
    let piAutoGpuTestUserToggled = false;
    let piAutoDiagnoseUserToggled = false;
    const userInitiatedRunJobIds = new Set();
    const autoDiagnosedJobIds = new Set();
    const autofixBannerByNb = new Map();
    let renderedOutputKey = "";
    let renderedCustomPreviewKey = "";
    let activeCustomPreviewFrameId = "";
    let renderedNbListKey = "";
    let previewSeq = 0;
    const previewFrames = new Map();
    const previewArtifactCache = new Map();

    const PREVIEW_DISALLOWED_RUN_KEYS = new Set([
      "notebook_id",
      "spec",
      "gpu",
      "accelerator",
      "shape",
      "auto_gpu",
      "candidate_specs",
      "keep_alive_seconds",
      "reuse_endpoint",
      "drive_cache_dir",
      "use_drive_cache",
      "save_outputs_to_drive",
      "load_only",
      "async",
      "hf_token",
      "token",
      "api_key",
      "extra_packages",
      "load_code",
      "run_code",
      "load_parameters",
      "mutate_job",
      "artifact_refs",
    ]);

    function sanitizePreviewRunPayload(rawPayload) {
      const src = rawPayload && typeof rawPayload === "object" && !Array.isArray(rawPayload) ? rawPayload : {};
      const out = { async: true };
      const mergedValues =
        src.values && typeof src.values === "object" && !Array.isArray(src.values) ? { ...src.values } : {};
      if (src.parameters && typeof src.parameters === "object" && !Array.isArray(src.parameters)) {
        out.parameters = { ...src.parameters };
      }
      if (typeof src.prompt === "string") {
        out.prompt = src.prompt;
      }
      if (Array.isArray(src.files) && src.files.length > 0) {
        let totalBytes = 0;
        const cleanFiles = [];
        for (const item of src.files) {
          if (!item || typeof item !== "object") continue;
          const b64 = typeof item.base64 === "string" ? item.base64 : typeof item.data_base64 === "string" ? item.data_base64 : "";
          const approxBytes = Math.floor((b64.length * 3) / 4);
          if (approxBytes > MAX_SINGLE_FILE_BYTES) {
            throw new Error(L(`File ${item.name || ""} exceeds the 20 MiB limit`, `文件 ${item.name || ""} 超过 20 MiB 上限`));
          }
          totalBytes += approxBytes;
          if (totalBytes > MAX_TOTAL_FILES_BYTES) {
            throw new Error(L("Total attachment size exceeds the 25 MiB limit", "附件总大小超过 25 MiB 上限"));
          }
          const cleanFile = {
            name: String(item.name || "file.bin").slice(0, 180),
            mime: String(item.mime || "application/octet-stream").slice(0, 120),
            base64: b64,
          };
          if (typeof item.field === "string" && item.field.trim()) {
            cleanFile.field = item.field.trim().slice(0, 80);
          }
          cleanFiles.push(cleanFile);
        }
        if (cleanFiles.length > 0) out.files = cleanFiles;
      }
      for (const [k, v] of Object.entries(src)) {
        if (k === "values" || k === "parameters" || k === "prompt" || k === "files") continue;
        if (PREVIEW_DISALLOWED_RUN_KEYS.has(k)) continue;
        if (!(k in mergedValues)) {
          mergedValues[k] = v;
        }
      }
      if (Object.keys(mergedValues).length > 0) {
        out.values = mergedValues;
      }
      return out;
    }

    function sendPreviewApiResult(targetWin, frameId, reqId, result) {
      if (!targetWin || !reqId) return;
      try {
        targetWin.postMessage(
          {
            type: "colab-preview:api-result",
            frameId,
            reqId,
            ok: Boolean(result.ok),
            status: result.status || null,
            code: result.code || null,
            data: result.data !== undefined ? result.data : null,
            error: result.error || null,
          },
          "*"
        );
      } catch {
        // Ignore closed tab or detached iframe
      }
    }

    async function waitForPreviewJobResult(jobId) {
      const deadline = getNow() + 30 * 60 * 1000;
      let latest = jobsList.find((j) => j.id === jobId) || null;
      while (!destroyed && getNow() < deadline) {
        if (latest && !["queued", "running", "cancelling"].includes(latest.status)) {
          return latest;
        }
        await new Promise((resolve) => setTimeout(resolve, 600));
        if (destroyed) break;
        try {
          latest = await api(`jobs/${encodeURIComponent(jobId)}`);
          upsertJob(latest);
          if (latest.notebook_id === activeNotebook?.id) {
            renderJobArea();
          }
        } catch {
          // Transient poll blip; keep waiting until terminal
        }
      }
      if (latest && !["queued", "running", "cancelling"].includes(latest.status)) {
        return latest;
      }
      throw new Error(L("Timed out waiting for job completion", "等待任务完成超时"));
    }

    async function handlePreviewApiMessage(entry, frameId, targetWin, msg) {
      const reqId = typeof msg.reqId === "string" ? msg.reqId : "";
      const nbId = entry?.notebookId || "";
      if (!nbId) {
        sendPreviewApiResult(targetWin, frameId, reqId, {
          ok: false,
          status: 403,
          code: "preview_unbound",
          error: "Preview frame is not bound to a Notebook.",
        });
        return;
      }
      const nb = notebooks.find((n) => n.id === nbId) || (activeNotebook?.id === nbId ? activeNotebook : null);

      if (msg.type === "colab-preview:api-status") {
        const nbRt = nb ? getWarmRuntimeForNotebook(runtimeState, nb) : null;
        const nbJob = jobsList.find(
          (j) => j.notebook_id === nbId && ["queued", "running", "cancelling"].includes(j.status)
        );
        const rtReady = Boolean(
          nbRt &&
            !nbRt.needs_kernel_restart &&
            (nbRt.loaded_at || nbRt.model || (nbRt.loaded_at === undefined && nbRt.model === undefined))
        );
        const svcBaseUrl = `${location.origin}/api/notebooks/${encodeURIComponent(nbId)}/service`;
        sendPreviewApiResult(targetWin, frameId, reqId, {
          ok: true,
          status: 200,
          data: {
            notebook_id: nbId,
            service_ready: rtReady,
            service_proxy: Boolean(nbRt && (nbRt.service_proxy || nbRt.service_port)),
            service_model: nbRt?.service_model || null,
            studio_origin: location.origin,
            service_base_url: svcBaseUrl,
            openai_base_url: `${svcBaseUrl}/v1`,
            key_file: healthKeyFile || "",
            gpu: nbRt ? formatGpuShortLabel(nbRt.gpu, nbRt.spec) : null,
            active_job_id: nbJob?.id || null,
            active_job_status: nbJob?.status || null,
          },
        });
        return;
      }

      if (msg.type === "colab-preview:api-service") {
        const requestedNbId = String(msg.requestedNotebookId || "").trim();
        if (requestedNbId && requestedNbId !== nbId) {
          try {
            targetWin.postMessage(
              {
                type: "colab-preview:service-error",
                frameId,
                reqId,
                status: 403,
                code: "preview_scope_denied",
                error: "Preview may only access its own Notebook service.",
              },
              "*"
            );
          } catch {}
          return;
        }
        const matchedWarm = nb ? getWarmRuntimeForNotebook(runtimeState, nb) : null;
        const warmReady = Boolean(
          matchedWarm &&
            !matchedWarm.needs_kernel_restart &&
            (matchedWarm.loaded_at ||
              matchedWarm.model ||
              (matchedWarm.loaded_at === undefined && matchedWarm.model === undefined))
        );
        if (!warmReady) {
          try {
            targetWin.postMessage(
              {
                type: "colab-preview:service-error",
                frameId,
                reqId,
                status: 409,
                code: "service_not_started",
                error: L(
                  "Service is not started yet. Click Start Service first — interactive previews never auto-start GPUs.",
                  "服务尚未启动就绪，请先点击「启动服务」启动 GPU；交互预览不会自动启动服务。"
                ),
              },
              "*"
            );
          } catch {}
          return;
        }
        const method = String(msg.method || "GET").trim().toUpperCase();
        let subpath = String(msg.path || "/").trim();
        if (!subpath.startsWith("/")) subpath = "/" + subpath;
        const url = `/api/notebooks/${encodeURIComponent(nbId)}/service${subpath}`;
        const rawHdrs = msg.headers && typeof msg.headers === "object" ? msg.headers : {};
        const reqHdrs = {};
        for (const [hk, hv] of Object.entries(rawHdrs)) {
          const lk = String(hk || "").trim().toLowerCase();
          if (lk === "content-type" || lk === "accept" || lk === "x-request-id") {
            reqHdrs[hk] = String(hv ?? "");
          }
        }
        const abortKey = `${frameId}:${reqId}`;
        const AbortCtor = window.AbortController || globalThis.AbortController;
        const ctrl = typeof AbortCtor === "function" ? new AbortCtor() : null;
        if (ctrl) previewServiceAborts.set(abortKey, ctrl);
        const doFetch = async () => {
          const hdrs = { ...reqHdrs };
          if (token) hdrs.Authorization = "Bearer " + token;
          const init = { method, headers: hdrs };
          if (ctrl) init.signal = ctrl.signal;
          if (method !== "GET" && method !== "HEAD") {
            if (msg.bodyBytes && (msg.bodyBytes instanceof ArrayBuffer || ArrayBuffer.isView(msg.bodyBytes))) {
              const u8 =
                msg.bodyBytes instanceof Uint8Array
                  ? msg.bodyBytes
                  : msg.bodyBytes instanceof ArrayBuffer
                    ? new Uint8Array(msg.bodyBytes)
                    : new Uint8Array(msg.bodyBytes.buffer, msg.bodyBytes.byteOffset, msg.bodyBytes.byteLength);
              init.body = u8;
              if (!hdrs["Content-Type"] && !hdrs["content-type"]) {
                hdrs["Content-Type"] = "application/octet-stream";
              }
            } else if (typeof msg.body === "string" && msg.body.length > 0) {
              init.body = msg.body;
              if (!hdrs["Content-Type"] && !hdrs["content-type"]) {
                hdrs["Content-Type"] = "application/json";
              }
            }
          }
          return await fetch(url, init);
        };
        try {
          let resp = await doFetch();
          if (resp.status === 401 && !$("controls").hidden) {
            await recoverUiSessionOnce();
            if (token) {
              resp = await doFetch();
            }
          }
          const respHdrs = {};
          if (resp.headers && typeof resp.headers.forEach === "function") {
            resp.headers.forEach((v, k) => {
              const lk = String(k || "").toLowerCase();
              if (lk === "content-type" || lk === "cache-control" || lk === "x-request-id") {
                respHdrs[k] = v;
              }
            });
          } else if (resp.headers && typeof resp.headers === "object") {
            for (const [k, v] of Object.entries(resp.headers)) {
              const lk = String(k || "").toLowerCase();
              if (lk === "content-type" || lk === "cache-control" || lk === "x-request-id") {
                respHdrs[k] = String(v);
              }
            }
          }
          try {
            targetWin.postMessage(
              { type: "colab-preview:service-head", frameId, reqId, status: resp.status, headers: respHdrs },
              "*"
            );
          } catch {}
          if (resp.body && typeof resp.body.getReader === "function") {
            const reader = resp.body.getReader();
            try {
              while (!destroyed) {
                const { done, value } = await reader.read();
                if (done) break;
                if (value && value.byteLength > 0) {
                  try {
                    targetWin.postMessage({ type: "colab-preview:service-chunk", frameId, reqId, chunk: value }, "*");
                  } catch {
                    if (ctrl) ctrl.abort();
                    break;
                  }
                }
              }
            } finally {
              try {
                reader.releaseLock();
              } catch {}
            }
          } else if (typeof resp.arrayBuffer === "function") {
            const ab = await resp.arrayBuffer();
            const u8 = new Uint8Array(ab);
            if (u8.byteLength > 0) {
              try {
                targetWin.postMessage({ type: "colab-preview:service-chunk", frameId, reqId, chunk: u8 }, "*");
              } catch {}
            }
          } else if (typeof resp.text === "function") {
            const txt = await resp.text();
            if (txt) {
              const EncCtor = window.TextEncoder || globalThis.TextEncoder;
              const u8 = typeof EncCtor === "function" ? new EncCtor().encode(txt) : Uint8Array.from(txt, (c) => c.charCodeAt(0) & 0xff);
              try {
                targetWin.postMessage({ type: "colab-preview:service-chunk", frameId, reqId, chunk: u8 }, "*");
              } catch {}
            }
          }
          try {
            targetWin.postMessage({ type: "colab-preview:service-end", frameId, reqId }, "*");
          } catch {}
        } catch (err) {
          if (err?.name !== "AbortError") {
            try {
              targetWin.postMessage(
                {
                  type: "colab-preview:service-error",
                  frameId,
                  reqId,
                  status: err?.status || 502,
                  code: err?.code || "service_proxy_error",
                  error: formatError(err),
                },
                "*"
              );
            } catch {}
          }
        } finally {
          previewServiceAborts.delete(abortKey);
        }
        return;
      }

      if (msg.type === "colab-preview:api-job") {
        const jobId = String(msg.jobId || "").trim();
        if (!jobId) {
          sendPreviewApiResult(targetWin, frameId, reqId, { ok: false, status: 400, error: "Missing jobId" });
          return;
        }
        try {
          const fresh = await api(`jobs/${encodeURIComponent(jobId)}`);
          if (fresh?.notebook_id && fresh.notebook_id !== nbId) {
            sendPreviewApiResult(targetWin, frameId, reqId, {
              ok: false,
              status: 403,
              code: "preview_scope_denied",
              error: "Preview may only inspect jobs belonging to its own Notebook.",
            });
            return;
          }
          upsertJob(fresh);
          sendPreviewApiResult(targetWin, frameId, reqId, { ok: true, status: 200, data: fresh });
        } catch (err) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: err?.status || 500,
            code: err?.code || null,
            error: formatError(err),
          });
        }
        return;
      }

      if (msg.type === "colab-preview:api-cancel") {
        const requestedId = String(msg.jobId || "").trim();
        let targetJob = requestedId
          ? jobsList.find((j) => j.id === requestedId) || null
          : jobsList.find((j) => j.notebook_id === nbId && ["queued", "running", "cancelling"].includes(j.status)) || null;
        if (targetJob && targetJob.notebook_id && targetJob.notebook_id !== nbId) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 403,
            code: "preview_scope_denied",
            error: "Preview may only cancel jobs belonging to its own Notebook.",
          });
          return;
        }
        const cancelId = targetJob?.id || requestedId;
        if (!cancelId) {
          sendPreviewApiResult(targetWin, frameId, reqId, { ok: true, status: 200, data: { cancelled: false } });
          return;
        }
        try {
          if (!targetJob) {
            const inspected = await api(`jobs/${encodeURIComponent(cancelId)}`);
            if (inspected?.notebook_id && inspected.notebook_id !== nbId) {
              sendPreviewApiResult(targetWin, frameId, reqId, {
                ok: false,
                status: 403,
                code: "preview_scope_denied",
                error: "Preview may only cancel jobs belonging to its own Notebook.",
              });
              return;
            }
          }
          const updated = await api(`jobs/${encodeURIComponent(cancelId)}/cancel`, "POST", {});
          upsertJob(updated);
          if (activeNotebook?.id === nbId) renderJobArea();
          sendPreviewApiResult(targetWin, frameId, reqId, { ok: true, status: 200, data: updated });
        } catch (err) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: err?.status || 500,
            code: err?.code || null,
            error: formatError(err),
          });
        }
        return;
      }

      if (msg.type === "colab-preview:api-interact") {
        let payload;
        try {
          payload = sanitizePreviewRunPayload(msg.payload);
        } catch (err) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 400,
            code: "invalid_payload",
            error: formatError(err),
          });
          return;
        }
        const mutateJob = msg.mutate_job !== false;
        const rawRefs = Array.isArray(msg.artifact_refs) ? msg.artifact_refs : null;
        const cleanRefs = rawRefs
          ? rawRefs
              .map((r) => String(r || "").trim())
              .filter((r) => r && /^[A-Za-z0-9._-]{1,128}$/.test(r))
              .slice(0, 8)
          : null;

        const requestedJobId = String(msg.jobId || "").trim();
        let targetJobId = requestedJobId || entry.jobId || "";
        let targetJobObj = targetJobId ? jobsList.find((j) => j.id === targetJobId) || null : null;
        if (targetJobObj && targetJobObj.notebook_id && targetJobObj.notebook_id !== nbId) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 403,
            code: "preview_scope_denied",
            error: "Preview may only interact with jobs belonging to its own Notebook.",
          });
          return;
        }
        if (targetJobObj && (targetJobObj.load_only || ["failed", "cancelled"].includes(targetJobObj.status))) {
          targetJobId = "";
          targetJobObj = null;
        } else if (targetJobObj && isJobActive(targetJobObj)) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 409,
            code: "interact_busy",
            error: L(
              "An interactive step or run is already in progress on this job session; wait for it to finish or stop it first.",
              "当前任务会话正在执行或排队中，请等待完成或先停止后再发起新的交互。"
            ),
          });
          return;
        }

        const matchedWarm = nb ? getWarmRuntimeForNotebook(runtimeState, nb) : null;
        if (!matchedWarm || matchedWarm.needs_kernel_restart) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 409,
            code: "service_not_started",
            error: L(
              "Service is not started yet. Click Start Service first — interactive previews never auto-start GPUs.",
              "服务尚未启动，请先点击「启动服务」启动 GPU；交互预览不会自动启动服务。"
            ),
          });
          return;
        }

        try {
          if (!targetJobId) {
            // Warm service is ready and no interactive session job exists yet: bootstrap on the warm GPU only.
            payload.async = true;
            const firstJob = await api(`notebooks/${encodeURIComponent(nbId)}/run`, "POST", payload);
            if (!firstJob?.id && firstJob?.job_id) firstJob.id = firstJob.job_id;
            if (!firstJob?.notebook_id) firstJob.notebook_id = nbId;
            if (firstJob?.id) userInitiatedRunJobIds.add(firstJob.id);
            upsertJob(firstJob);
            entry.jobId = firstJob.id;
            if (activeNotebook?.id === nbId) {
              selectedJobId = firstJob.id;
              renderJobArea();
            }
            renderNotebookList();
            const isRunning = ["queued", "running", "cancelling"].includes(firstJob.status);
            if (isRunning) scheduleJobPoll(firstJob.id);
            const finalJob = isRunning ? await waitForPreviewJobResult(firstJob.id) : firstJob;
            const finalArts =
              (finalJob?.result && Array.isArray(finalJob.result.artifacts) ? finalJob.result.artifacts : null) ||
              finalJob?.artifacts ||
              [];
            const hydrated = await hydratePreviewPayload(finalJob, finalArts);
            if (finalJob.status === "succeeded") {
              entry.jobId = finalJob.id;
              sendPreviewApiResult(targetWin, frameId, reqId, { ok: true, status: 200, data: hydrated });
            } else {
              if (entry.jobId === firstJob.id) {
                entry.jobId = "";
              }
              sendPreviewApiResult(targetWin, frameId, reqId, {
                ok: false,
                status: 500,
                code: finalJob.error_code || "job_failed",
                error: finalJob.error || `Job ${finalJob.status}`,
                data: hydrated,
              });
            }
            await refreshRuntime(false);
            return;
          }

          delete payload.async;
          payload.mutate_job = mutateJob;
          if (cleanRefs && cleanRefs.length > 0) {
            payload.artifact_refs = cleanRefs;
          }
          const optimisticTarget = jobsList.find((j) => j.id === targetJobId) || null;
          if (optimisticTarget) {
            optimisticTarget.interacting = true;
            if (activeNotebook?.id === nbId) renderJobArea();
            renderNotebookList();
          }
          let res;
          try {
            res = await api(`jobs/${encodeURIComponent(targetJobId)}/interact`, "POST", payload);
          } catch (interactErr) {
            const curTarget = jobsList.find((j) => j.id === targetJobId) || null;
            if (curTarget) {
              curTarget.interacting = false;
              if (activeNotebook?.id === nbId) renderJobArea();
              renderNotebookList();
            }
            throw interactErr;
          }
          const updatedJob = res?.job || null;
          if (updatedJob) {
            if (!updatedJob.notebook_id) updatedJob.notebook_id = nbId;
            upsertJob(updatedJob);
            entry.jobId = updatedJob.status === "succeeded" ? updatedJob.id : "";
            if (activeNotebook?.id === nbId) {
              renderJobArea();
            }
            renderNotebookList();
          } else if (optimisticTarget) {
            optimisticTarget.interacting = false;
            if (activeNotebook?.id === nbId) renderJobArea();
            renderNotebookList();
          }
          if (!mutateJob) {
            const step = res?.step_result || {};
            sendPreviewApiResult(targetWin, frameId, reqId, {
              ok: true,
              status: 200,
              data: {
                job_id: targetJobId,
                notebook_id: nbId,
                status: "succeeded",
                mutated: false,
                text: typeof step.text === "string" ? step.text : "",
                value: step.value !== undefined ? step.value : null,
                hud: updatedJob?.hud || {},
                artifacts: [],
              },
            });
          } else {
            const mergedArts =
              (updatedJob?.result && Array.isArray(updatedJob.result.artifacts) ? updatedJob.result.artifacts : null) ||
              updatedJob?.artifacts ||
              [];
            const hydrated = await hydratePreviewPayload(updatedJob, mergedArts);
            hydrated.mutated = true;
            hydrated.step_result = res?.step_result || null;
            sendPreviewApiResult(targetWin, frameId, reqId, {
              ok: true,
              status: 200,
              data: hydrated,
            });
          }
          await refreshRuntime(false);
        } catch (err) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: err?.status || 500,
            code: err?.code || null,
            error: formatError(err),
          });
        }
        return;
      }

      if (msg.type === "colab-preview:api-run") {
        const requestedNbId = String(msg.requestedNotebookId || "").trim();
        if (requestedNbId && requestedNbId !== nbId) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 403,
            code: "preview_scope_denied",
            error: "Preview may only call its own Notebook business API.",
          });
          return;
        }
        let payload;
        try {
          payload = sanitizePreviewRunPayload(msg.payload);
        } catch (err) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 400,
            code: "invalid_payload",
            error: formatError(err),
          });
          return;
        }

        const matchedWarm = nb ? getWarmRuntimeForNotebook(runtimeState, nb) : null;
        if (!matchedWarm || matchedWarm.needs_kernel_restart) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: 409,
            code: "service_not_started",
            error: L(
              "Service is not started yet. Click Start Service first — interactive previews never auto-start GPUs.",
              "服务尚未启动，请先点击「启动服务」启动 GPU；交互预览不会自动启动服务。"
            ),
          });
          return;
        }

        try {
          const job = await api(`notebooks/${encodeURIComponent(nbId)}/run`, "POST", payload);
          if (!job?.notebook_id) job.notebook_id = nbId;
          if (job?.id) userInitiatedRunJobIds.add(job.id);
          upsertJob(job);
          if (activeNotebook?.id === nbId) {
            selectedJobId = job.id;
            renderJobArea();
          }
          renderNotebookList();
          const isRunning = ["queued", "running", "cancelling"].includes(job.status);
          if (isRunning) {
            scheduleJobPoll(job.id);
          }

          if (msg.wait === false) {
            sendPreviewApiResult(targetWin, frameId, reqId, {
              ok: true,
              status: 202,
              data: job,
            });
            return;
          }

          const finalJob = isRunning ? await waitForPreviewJobResult(job.id) : job;
          const finalArts =
            (finalJob?.result && Array.isArray(finalJob.result.artifacts) ? finalJob.result.artifacts : null) ||
            finalJob?.artifacts ||
            [];
          const hydrated = await hydratePreviewPayload(finalJob, finalArts);
          if (finalJob.status === "succeeded") {
            sendPreviewApiResult(targetWin, frameId, reqId, {
              ok: true,
              status: 200,
              data: hydrated,
            });
          } else {
            sendPreviewApiResult(targetWin, frameId, reqId, {
              ok: false,
              status: 500,
              code: finalJob.error_code || "job_failed",
              error: finalJob.error || `Job ${finalJob.status}`,
              data: hydrated,
            });
          }
          await refreshRuntime(false);
        } catch (err) {
          sendPreviewApiResult(targetWin, frameId, reqId, {
            ok: false,
            status: err?.status || 500,
            code: err?.code || null,
            error: formatError(err),
          });
        }
      }
    }

    const onPreviewMessage = (ev) => {
      const msg = ev?.data;
      if (!msg || typeof msg !== "object" || !msg.frameId) return;
      const entry = previewFrames.get(msg.frameId);
      if (!entry) return;
      const targetWin = entry.iframe ? entry.iframe.contentWindow : entry.win;
      if (!targetWin) return;
      if (ev.source && ev.source !== targetWin) return;
      if (msg.type === "colab-preview:ready") {
        entry.ready = true;
        if (entry.pendingMessage) {
          try {
            targetWin.postMessage(entry.pendingMessage, "*");
          } catch {
            // Ignore detached iframe/window postMessage error
          }
        }
      } else if (msg.type === "colab-preview:height" && entry.iframe) {
        const h = Number(msg.height || 0);
        if (Number.isFinite(h) && h > 0 && !entry.expanded) {
          const minH = Math.max(260, Number(entry.defaultHeight || 440));
          const clamped = Math.max(minH, Math.min(720, Math.ceil(h + 12)));
          entry.iframe.style.height = `${clamped}px`;
        }
      } else if (msg.type === "colab-preview:api-service-abort") {
        const abortKey = `${msg.frameId}:${msg.reqId || ""}`;
        const ctrl = previewServiceAborts.get(abortKey);
        if (ctrl) {
          previewServiceAborts.delete(abortKey);
          try {
            ctrl.abort();
          } catch {}
        }
      } else if (msg.type === "colab-preview:api-ws-open") {
        const wsId = String(msg.wsId || "").trim();
        const wsKey = `${msg.frameId}:${wsId}`;
        const nbId = entry.notebookId;
        const requestedNb = String(msg.requestedNotebookId || "").trim();
        const nb = notebooks.find((n) => n.id === nbId) || (activeNotebook?.id === nbId ? activeNotebook : null);
        const failWs = (code, reason) => {
          try {
            targetWin.postMessage({ type: "colab-preview:ws-error", frameId: msg.frameId, wsId, message: reason }, "*");
            targetWin.postMessage(
              { type: "colab-preview:ws-close", frameId: msg.frameId, wsId, code, reason, wasClean: false },
              "*"
            );
          } catch {}
        };
        if (!nbId || !wsId || (requestedNb && requestedNb !== nbId)) {
          failWs(1008, "Preview may only access its own Notebook service.");
          return;
        }
        const matchedWarm = nb ? getWarmRuntimeForNotebook(runtimeState, nb) : null;
        const warmReady = Boolean(
          matchedWarm &&
            !matchedWarm.needs_kernel_restart &&
            (matchedWarm.loaded_at ||
              matchedWarm.model ||
              (matchedWarm.loaded_at === undefined && matchedWarm.model === undefined))
        );
        if (!warmReady) {
          failWs(
            1008,
            L(
              "Service is not started yet. Click Start Service first — interactive previews never auto-start GPUs.",
              "服务尚未启动就绪，请先点击「启动服务」启动 GPU；交互预览不会自动启动服务。"
            )
          );
          return;
        }
        const WsCtor = window.WebSocket || globalThis.WebSocket;
        if (typeof WsCtor !== "function") {
          failWs(1011, "WebSocket is unavailable in this host environment.");
          return;
        }
        let subpath = String(msg.path || "/").trim();
        if (!subpath.startsWith("/")) subpath = "/" + subpath;
        const wsOrigin = String(location.origin || "http://127.0.0.1:8870").replace(/^http/i, "ws");
        const wsUrl = `${wsOrigin}/api/notebooks/${encodeURIComponent(nbId)}/service${subpath}`;
        const protos = Array.isArray(msg.protocols) ? msg.protocols.filter((p) => typeof p === "string" && p.trim()) : [];
        let ws;
        try {
          ws = protos.length > 0 ? new WsCtor(wsUrl, protos) : new WsCtor(wsUrl);
          ws.binaryType = "arraybuffer";
        } catch (err) {
          failWs(1011, formatError(err));
          return;
        }
        previewServiceSockets.set(wsKey, ws);
        ws.onopen = () => {
          try {
            targetWin.postMessage(
              { type: "colab-preview:ws-open", frameId: msg.frameId, wsId, protocol: ws.protocol || "" },
              "*"
            );
          } catch {
            try {
              ws.close(1000, "Preview detached");
            } catch {}
          }
        };
        ws.onmessage = (wev) => {
          const data = wev?.data;
          try {
            if (typeof data === "string") {
              targetWin.postMessage(
                { type: "colab-preview:ws-message", frameId: msg.frameId, wsId, kind: "text", data },
                "*"
              );
            } else if (data instanceof ArrayBuffer) {
              targetWin.postMessage(
                { type: "colab-preview:ws-message", frameId: msg.frameId, wsId, kind: "bin", bytes: new Uint8Array(data) },
                "*",
                [data]
              );
            } else if (data && ArrayBuffer.isView(data)) {
              targetWin.postMessage(
                {
                  type: "colab-preview:ws-message",
                  frameId: msg.frameId,
                  wsId,
                  kind: "bin",
                  bytes: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
                },
                "*"
              );
            } else if (data && typeof data.arrayBuffer === "function") {
              data.arrayBuffer().then((ab) => {
                try {
                  targetWin.postMessage(
                    { type: "colab-preview:ws-message", frameId: msg.frameId, wsId, kind: "bin", bytes: new Uint8Array(ab) },
                    "*"
                  );
                } catch {}
              }).catch(() => {});
            }
          } catch {
            try {
              ws.close(1000, "Preview detached");
            } catch {}
          }
        };
        ws.onerror = () => {
          try {
            targetWin.postMessage(
              { type: "colab-preview:ws-error", frameId: msg.frameId, wsId, message: "WebSocket connection failed" },
              "*"
            );
          } catch {}
        };
        ws.onclose = (cev) => {
          previewServiceSockets.delete(wsKey);
          try {
            targetWin.postMessage(
              {
                type: "colab-preview:ws-close",
                frameId: msg.frameId,
                wsId,
                code: Number(cev?.code || 1000),
                reason: String(cev?.reason || ""),
                wasClean: Boolean(cev?.wasClean),
              },
              "*"
            );
          } catch {}
        };
      } else if (msg.type === "colab-preview:api-ws-send") {
        const wsKey = `${msg.frameId}:${msg.wsId || ""}`;
        const ws = previewServiceSockets.get(wsKey);
        if (ws && ws.readyState === 1) {
          try {
            if (msg.kind === "bin" && msg.bytes) {
              const u8 =
                msg.bytes instanceof Uint8Array
                  ? msg.bytes
                  : msg.bytes instanceof ArrayBuffer
                    ? new Uint8Array(msg.bytes)
                    : ArrayBuffer.isView(msg.bytes)
                      ? new Uint8Array(msg.bytes.buffer, msg.bytes.byteOffset, msg.bytes.byteLength)
                      : new Uint8Array(msg.bytes);
              ws.send(u8);
            } else {
              ws.send(String(msg.data ?? ""));
            }
          } catch {}
        }
      } else if (msg.type === "colab-preview:api-ws-close") {
        const wsKey = `${msg.frameId}:${msg.wsId || ""}`;
        const ws = previewServiceSockets.get(wsKey);
        previewServiceSockets.delete(wsKey);
        if (ws) {
          try {
            ws.close(Number(msg.code || 1000), String(msg.reason || ""));
          } catch {}
        }
      } else if (
        msg.type === "colab-preview:api-run" ||
        msg.type === "colab-preview:api-interact" ||
        msg.type === "colab-preview:api-cancel" ||
        msg.type === "colab-preview:api-job" ||
        msg.type === "colab-preview:api-status" ||
        msg.type === "colab-preview:api-service"
      ) {
        void handlePreviewApiMessage(entry, msg.frameId, targetWin, msg);
      }
    };
    if (typeof window.addEventListener === "function") {
      window.addEventListener("message", onPreviewMessage);
    }

    const EXT_MIME_MAP = {
      png: "image/png",
      jpg: "image/jpeg",
      jpeg: "image/jpeg",
      webp: "image/webp",
      gif: "image/gif",
      bmp: "image/bmp",
      svg: "image/svg+xml",
      avif: "image/avif",
      heic: "image/heic",
      mp4: "video/mp4",
      mov: "video/quicktime",
      webm: "video/webm",
      mkv: "video/x-matroska",
      avi: "video/x-msvideo",
      mp3: "audio/mpeg",
      wav: "audio/wav",
      flac: "audio/flac",
      ogg: "audio/ogg",
      m4a: "audio/mp4",
      aac: "audio/aac",
      json: "application/json",
      txt: "text/plain",
      csv: "text/csv",
      pdf: "application/pdf",
      glb: "model/gltf-binary",
      gltf: "model/gltf+json",
    };

    const MIME_EXT_MAP = {
      "image/png": "png",
      "image/jpeg": "jpg",
      "image/webp": "webp",
      "image/gif": "gif",
      "image/bmp": "bmp",
      "image/svg+xml": "svg",
      "image/avif": "avif",
      "image/heic": "heic",
      "video/mp4": "mp4",
      "video/quicktime": "mov",
      "video/webm": "webm",
      "audio/mpeg": "mp3",
      "audio/wav": "wav",
      "audio/x-wav": "wav",
      "audio/flac": "flac",
      "audio/ogg": "ogg",
      "audio/mp4": "m4a",
      "audio/aac": "aac",
      "text/plain": "txt",
      "application/json": "json",
      "application/pdf": "pdf",
      "model/gltf-binary": "glb",
      "model/gltf+json": "gltf",
    };

    function inferMimeFromName(name) {
      const m = String(name || "").toLowerCase().match(/\.([a-z0-9]+)$/);
      return m && EXT_MIME_MAP[m[1]] ? EXT_MIME_MAP[m[1]] : "";
    }

    function extFromMime(mime, fallback = "bin") {
      const clean = String(mime || "").split(";")[0].trim().toLowerCase();
      if (MIME_EXT_MAP[clean]) return MIME_EXT_MAP[clean];
      if (clean.includes("/")) {
        const sub = clean.split("/")[1].replace(/^x-/, "").replace(/\+.*$/, "").replace(/[^a-z0-9]/g, "");
        if (sub && sub !== "octetstream") return sub.slice(0, 8);
      }
      return fallback;
    }

    function fileMatchesAccept(file, accept, fieldType = "file") {
      const rawAccept = String(accept || FILE_ACCEPT_MAP[fieldType] || "*/*").trim();
      if (!rawAccept || rawAccept === "*/*") return true;
      const tokens = rawAccept
        .split(",")
        .map((t) => t.trim().toLowerCase())
        .filter(Boolean);
      if (tokens.length === 0 || tokens.includes("*/*")) return true;
      const fileName = String(file?.name || "").toLowerCase();
      const rawType = String(file?.type || "").split(";")[0].trim().toLowerCase();
      const mime = rawType && rawType !== "application/octet-stream" ? rawType : inferMimeFromName(fileName);
      for (const tok of tokens) {
        if (tok === "*/*") return true;
        if (tok.startsWith(".")) {
          if (fileName.endsWith(tok)) return true;
          const tokMime = EXT_MIME_MAP[tok.slice(1)];
          if (tokMime && mime === tokMime) return true;
        } else if (tok.endsWith("/*")) {
          const prefix = tok.slice(0, -1);
          if (mime && mime.startsWith(prefix)) return true;
        } else if (mime && mime === tok) {
          return true;
        }
      }
      return false;
    }

    function normalizeIncomingFileName(file, existingNames, fieldType = "file") {
      const rawName = String(file?.name || "").trim();
      const rawMime =
        String(file?.type || "").split(";")[0].trim() ||
        inferMimeFromName(rawName) ||
        "application/octet-stream";
      const isGenericName =
        !rawName ||
        rawName === "blob" ||
        rawName === "file.bin" ||
        /^(image|pasted|clipboard|screenshot)\.[a-z0-9]+$/i.test(rawName);
      let name = rawName;
      if (!name || name === "blob" || (isGenericName && existingNames.has(name))) {
        const prefix = rawMime.startsWith("image/")
          ? "image"
          : rawMime.startsWith("video/")
            ? "video"
            : rawMime.startsWith("audio/")
              ? "audio"
              : FILE_FIELD_TYPES.has(fieldType) && fieldType !== "file"
                ? fieldType
                : "file";
        const ext = extFromMime(rawMime, prefix === "image" ? "png" : "bin");
        name = `pasted-${prefix}-${++fileSeq}.${ext}`;
      } else if (existingNames.has(name)) {
        const dot = name.lastIndexOf(".");
        const stem = dot > 0 ? name.slice(0, dot) : name;
        const ext = dot > 0 ? name.slice(dot) : "";
        let idx = 2;
        while (existingNames.has(`${stem}-${idx}${ext}`)) idx += 1;
        name = `${stem}-${idx}${ext}`;
      }
      existingNames.add(name);
      return { name, mime: rawMime };
    }

    function extractFilesFromClipboard(clipboardData) {
      if (!clipboardData) return [];
      const found = [];
      if (clipboardData.files && clipboardData.files.length > 0) {
        for (const f of Array.from(clipboardData.files)) {
          if (f) found.push(f);
        }
      }
      if (found.length === 0 && clipboardData.items && clipboardData.items.length > 0) {
        for (const item of Array.from(clipboardData.items)) {
          if (item && item.kind === "file" && typeof item.getAsFile === "function") {
            const f = item.getAsFile();
            if (f) found.push(f);
          }
        }
      }
      return found;
    }

    async function readFilesFromClipboardApi() {
      const readFn = navigator?.clipboard?.read;
      if (typeof readFn !== "function") {
        return { supported: false, files: [] };
      }
      const items = await readFn.call(navigator.clipboard);
      const files = [];
      for (const item of Array.from(items || [])) {
        const types = Array.from(item?.types || []);
        if (types.length === 0) continue;
        const preferred =
          types.find((t) => /^image\/(png|jpeg|webp|gif|bmp|avif)$/i.test(t)) ||
          types.find((t) => t.startsWith("image/")) ||
          types.find((t) => t.startsWith("video/") || t.startsWith("audio/")) ||
          types.find((t) => !t.startsWith("text/"));
        if (!preferred || typeof item.getType !== "function") continue;
        const blob = await item.getType(preferred);
        if (!blob) continue;
        const mime = blob.type || preferred;
        const ext = extFromMime(mime, mime.startsWith("image/") ? "png" : "bin");
        const prefix = mime.startsWith("image/")
          ? "image"
          : mime.startsWith("video/")
            ? "video"
            : mime.startsWith("audio/")
              ? "audio"
              : "file";
        files.push({
          name: `pasted-${prefix}-${++fileSeq}.${ext}`,
          type: mime,
          size: Number(blob.size || 0),
          arrayBuffer: () => blob.arrayBuffer(),
        });
      }
      return { supported: true, files };
    }

    function isNodeInside(node, container) {
      if (!node || !container) return false;
      let cur = node;
      while (cur) {
        if (cur === container) return true;
        cur = cur.parentNode;
      }
      return false;
    }

    function findAncestorFileFieldKey(node) {
      let cur = node;
      while (cur) {
        const key =
          cur.dataset?.fileFieldKey ||
          (typeof cur.getAttribute === "function" ? cur.getAttribute("data-file-field-key") : null);
        if (key) return key;
        cur = cur.parentNode;
      }
      return null;
    }

    function pickTargetFileField(incomingFiles, eventTarget = null) {
      if (fileFieldsMeta.length === 0) return null;
      const files = Array.from(incomingFiles || []).filter(Boolean);
      if (files.length === 0) return null;

      const directKey =
        findAncestorFileFieldKey(eventTarget) ||
        findAncestorFileFieldKey(document?.activeElement);
      if (directKey) {
        const directMeta = fileFieldsMeta.find((m) => m.key === directKey);
        if (directMeta) {
          const matched = files.filter((f) => fileMatchesAccept(f, directMeta.accept, directMeta.type));
          if (matched.length > 0) return { meta: directMeta, files: matched };
        }
      }

      const candidates = [];
      for (let idx = 0; idx < fileFieldsMeta.length; idx += 1) {
        const meta = fileFieldsMeta[idx];
        const matched = files.filter((f) => fileMatchesAccept(f, meta.accept, meta.type));
        if (matched.length === 0) continue;
        const isGeneric = !meta.accept || meta.accept === "*/*";
        const specificity = isGeneric ? 1 : 2;
        const isEmpty = (filesByField[meta.key] || []).length === 0;
        const isLastActive = meta.key === lastActiveFileFieldKey;
        candidates.push({ meta, files: matched, specificity, isEmpty, isLastActive, idx });
      }
      if (candidates.length === 0) return null;

      candidates.sort((a, b) => {
        if (b.specificity !== a.specificity) return b.specificity - a.specificity;
        if (a.isEmpty !== b.isEmpty) return a.isEmpty ? -1 : 1;
        if (a.isLastActive !== b.isLastActive) return a.isLastActive ? -1 : 1;
        return a.idx - b.idx;
      });
      return { meta: candidates[0].meta, files: candidates[0].files };
    }

    async function addPiAttachments(targetList, incomingFiles) {
      const files = Array.from(incomingFiles || []).filter(Boolean);
      if (files.length === 0) return false;
      if (targetList.length + files.length > MAX_PI_ATTACHMENTS) {
        throw new Error(
          L(
            `At most ${MAX_PI_ATTACHMENTS} attachments are allowed per message`,
            `单条消息最多附加 ${MAX_PI_ATTACHMENTS} 个文件`
          )
        );
      }
      let total = targetList.reduce((acc, item) => acc + Number(item.size || 0), 0);
      for (const file of files) {
        const size = Number(file.size || 0);
        if (size > MAX_PI_SINGLE_BYTES) {
          throw new Error(
            L(`File ${file.name || ""} exceeds the 10 MiB limit`, `文件 ${file.name || ""} 超过 10 MiB 上限`)
          );
        }
        total += size;
        if (total > MAX_PI_TOTAL_BYTES) {
          throw new Error(L("Total attachment size exceeds the 16 MiB limit", "附件总大小超过 16 MiB 上限"));
        }
      }
      for (const file of files) {
        const buf = new Uint8Array(await file.arrayBuffer());
        const rawMime = file.type || "application/octet-stream";
        let name = file.name || "";
        if (!name || (name === "image.png" && targetList.some((x) => x.name === "image.png"))) {
          const ext = rawMime.startsWith("image/") ? rawMime.split("/")[1].replace(/[^a-z0-9]/gi, "") || "png" : "bin";
          name = `pasted-${++fileSeq}.${ext}`;
        }
        targetList.push({
          id: ++fileSeq,
          name,
          mime: rawMime,
          size: Number(file.size || buf.length),
          base64: bytesToBase64(buf),
        });
      }
      return true;
    }

    function renderAttachmentStrip(stripEl, list, onRemove) {
      if (!stripEl) return;
      if (!Array.isArray(list) || list.length === 0) {
        stripEl.replaceChildren();
        stripEl.hidden = true;
        return;
      }
      stripEl.replaceChildren(
        ...list.map((item) => {
          const chip = makeEl("span", "", "attach-chip");
          if (item.mime && item.mime.startsWith("image/") && item.base64) {
            const img = document.createElement("img");
            img.src = `data:${item.mime};base64,${item.base64}`;
            img.alt = item.name;
            img.className = "attach-thumb";
            chip.append(img);
          }
          const label = makeEl("span", `${item.name} (${formatBytes(item.size)})`, "attach-name");
          label.title = item.name;
          chip.append(label);
          const rm = makeEl("button", "×", "attach-remove");
          rm.type = "button";
          rm.title = L("Remove", "移除");
          rm.addEventListener("click", () => onRemove(item.id));
          chip.append(rm);
          return chip;
        })
      );
      stripEl.hidden = false;
    }

    function renderChatAttachments() {
      renderAttachmentStrip($("chat-attachments"), chatAttachments, (id) => {
        chatAttachments = chatAttachments.filter((a) => a.id !== id);
        renderChatAttachments();
      });
    }

    function renderQuickAttachments() {
      renderAttachmentStrip($("quick-attachments"), quickAttachments, (id) => {
        quickAttachments = quickAttachments.filter((a) => a.id !== id);
        renderQuickAttachments();
      });
    }

    function makeEl(tag, textValue = "", className = "") {
      const el = document.createElement(tag);
      if (textValue) el.textContent = textValue;
      if (className) el.className = className;
      return el;
    }

    function notice(msg, isError = false) {
      const bar = $("notice");
      bar.textContent = msg || "";
      bar.hidden = !msg;
      bar.classList.toggle("notice-error", Boolean(isError));
    }

    function setSettingsOpen(open) {
      $("settings-panel").hidden = !open;
      $("btn-settings").setAttribute("aria-expanded", open ? "true" : "false");
    }

    function rememberAttempt(id) {
      loginAttempt = id || "";
      if (loginAttempt) {
        sessionStorage.setItem("colabAttempt", loginAttempt);
        setSettingsOpen(true);
      } else {
        sessionStorage.removeItem("colabAttempt");
      }
      $("consent").hidden = !loginAttempt;
    }

    async function requestJson(url, { method = "GET", body, key = token, omitAuth = false } = {}) {
      const headers = {};
      if (!omitAuth && key) {
        headers.Authorization = "Bearer " + key;
      }
      if (body !== undefined) {
        headers["Content-Type"] = "application/json";
      }
      const res = await fetch(url, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
      let data;
      try {
        data = await res.json();
      } catch {
        const raw = await res.text().catch(() => "");
        data = { error: raw || `HTTP ${res.status}` };
      }
      if (!res.ok) {
        const err = new Error(data?.error || `HTTP ${res.status}`);
        err.status = res.status;
        err.code = data?.code || null;
        err.detail = data?.detail ?? null;
        err.data = data;
        throw err;
      }
      return data;
    }

    let sessionRecoverPromise = null;
    let bgPollFailCount = 0;
    let transientConnNoticeShown = false;

    async function recoverUiSessionOnce() {
      if (sessionRecoverPromise) {
        return sessionRecoverPromise;
      }
      sessionRecoverPromise = (async () => {
        token = "";
        sessionStorage.removeItem("panelSession");
        await tryAutoUiSession();
      })();
      try {
        await sessionRecoverPromise;
      } finally {
        sessionRecoverPromise = null;
      }
    }

    async function api(path, method = "GET", body, key = undefined) {
      const explicitKey = key !== undefined;
      const usedKey = explicitKey ? key : token;
      try {
        return await requestJson("/api/" + path, { method, body, key: usedKey });
      } catch (err) {
        const isAuthEndpoint =
          path === "ui-session" || path === "browser-claim" || path === "browser-ticket";
        const isLocalSession401 =
          err &&
          err.status === 401 &&
          !err.code &&
          !explicitKey &&
          !isAuthEndpoint &&
          !$("controls").hidden;
        if (isLocalSession401) {
          try {
            await recoverUiSessionOnce();
          } catch {
            throw err;
          }
          return requestJson("/api/" + path, { method, body, key: token });
        }
        throw err;
      }
    }

    function isPiAutoGpuTestEnabled() {
      const el = $("pi-auto-gpu-test");
      return el ? Boolean(el.checked) : true;
    }

    function isPiAutoDiagnoseEnabled() {
      const el = $("pi-auto-diagnose");
      return el ? Boolean(el.checked) : true;
    }

    function syncPiAutoGpuTestTooltip() {
      const lbl = $("pi-auto-gpu-test-label");
      if (lbl) {
        lbl.title = isPiAutoGpuTestEnabled()
          ? L(
              "Enabled: Pi Agent may automatically trigger Start Service / Run Test on GPU to verify fixes",
              "已开启：Pi Agent 修复或适配后可自动在 GPU 上执行实测验证"
            )
          : L(
              "Disabled: Pi Agent only runs static & read-only checks and will not trigger GPU tests",
              "已关闭：Pi Agent 仅做静态与只读自检，不会自动发起 GPU 实测"
            );
      }
      const diagLbl = $("pi-auto-diagnose-label");
      if (diagLbl) {
        diagLbl.title = isPiAutoDiagnoseEnabled()
          ? L(
              "Enabled: automatically inspect Run Test failures/anomalies with Pi Agent, update Notebook, and notify you",
              "已开启：执行测试报错或日志异常时，自动让 Pi Agent 排查、更新 Notebook 并提醒"
            )
          : L(
              "Disabled: Run Test failures will not auto-trigger Pi Agent (you can still click Fix with Pi manually)",
              "已关闭：执行测试出错时不自动触发 Pi Agent（仍可手动点击「交给 Pi 修复」）"
            );
      }
    }

    function renderPiAutofixBanner() {
      const el = $("pi-autofix-banner");
      if (!el) return;
      const nbId = activeNotebook?.id || null;
      const entry = nbId ? autofixBannerByNb.get(nbId) : null;
      if (!entry || !entry.text) {
        el.replaceChildren();
        el.hidden = true;
        return;
      }
      el.className = `banner banner-${entry.kind || "info"}`;
      const row = makeEl("div", "", "banner-row");
      row.append(makeEl("span", entry.text));
      const actions = makeEl("div", "", "error-actions");
      if (entry.actionLabel && typeof entry.onAction === "function") {
        const actBtn = makeEl("button", entry.actionLabel, "small");
        actBtn.type = "button";
        actBtn.addEventListener("click", () => entry.onAction());
        actions.append(actBtn);
      }
      const dismissBtn = makeEl("button", L("Dismiss", "知道了"), "quiet small");
      dismissBtn.type = "button";
      dismissBtn.addEventListener("click", () => {
        if (nbId) autofixBannerByNb.delete(nbId);
        renderPiAutofixBanner();
      });
      actions.append(dismissBtn);
      row.append(actions);
      el.replaceChildren(row);
      el.hidden = false;
    }

    function setPiAutofixBanner(nbId, entry) {
      if (!nbId) return;
      if (!entry) {
        autofixBannerByNb.delete(nbId);
      } else {
        autofixBannerByNb.set(nbId, entry);
      }
      renderPiAutofixBanner();
    }

    function savePrefs() {
      if (!localStore) return;
      try {
        localStore.setItem("panelKeepAlive", $("keep-alive").value);
        localStore.setItem("panelDriveCache", $("use-drive-cache").checked ? "1" : "0");
        if ($("setting-save-outputs-to-drive")) {
          localStore.setItem("panelSaveOutputsDrive", $("setting-save-outputs-to-drive").checked ? "1" : "0");
        }
        const dir = $("drive-cache-dir").value.trim() || DEFAULT_DRIVE_CACHE_DIR;
        localStore.setItem("panelDriveCacheDir", dir);
        if ($("pi-auto-gpu-test")) {
          localStore.setItem("panelPiAutoGpuTest", $("pi-auto-gpu-test").checked ? "1" : "0");
        }
        if ($("pi-auto-diagnose")) {
          localStore.setItem("panelPiAutoDiagnose", $("pi-auto-diagnose").checked ? "1" : "0");
        }
      } catch {
        // Storage unavailable
      }
    }

    function loadPrefs() {
      if (!localStore) return;
      try {
        const savedKa = localStore.getItem("panelKeepAlive");
        if (savedKa && ["-1", "1800", "600", "7200", "0"].includes(savedKa)) {
          $("keep-alive").value = savedKa;
        }
        const savedDrive = localStore.getItem("panelDriveCache");
        if (savedDrive === "0" || savedDrive === "1") {
          $("use-drive-cache").checked = savedDrive === "1";
        }
        const savedOutDrive = localStore.getItem("panelSaveOutputsDrive");
        if ((savedOutDrive === "0" || savedOutDrive === "1") && $("setting-save-outputs-to-drive")) {
          $("setting-save-outputs-to-drive").checked = savedOutDrive === "1";
        }
        const savedDir = localStore.getItem("panelDriveCacheDir");
        if (savedDir && savedDir.trim()) {
          $("drive-cache-dir").value = savedDir.trim();
        }
        const savedAutoGpuTest = localStore.getItem("panelPiAutoGpuTest");
        if ((savedAutoGpuTest === "0" || savedAutoGpuTest === "1") && $("pi-auto-gpu-test")) {
          $("pi-auto-gpu-test").checked = savedAutoGpuTest === "1";
        }
        const savedAutoDiag = localStore.getItem("panelPiAutoDiagnose");
        if ((savedAutoDiag === "0" || savedAutoDiag === "1") && $("pi-auto-diagnose")) {
          $("pi-auto-diagnose").checked = savedAutoDiag === "1";
        }
      } catch {
        // Storage unavailable
      }
      syncPiAutoGpuTestTooltip();
    }

    function formatSpecOptionLabel(specItem) {
      const key = specItem?.key || specItem || {};
      const shape = (key.shape || "").replace("SHAPE_", "");
      const base = shape === "HIGHMEM" ? `${key.accelerator} Highmem` : `${key.accelerator}`;
      const vram = getSpecVramGb(specItem);
      return vram ? `${base} · ${vram}GB` : base;
    }

    function getRuntimeVramGb(rt) {
      if (!rt || typeof rt !== "object") return null;
      if (typeof rt.vram_gb === "number" && rt.vram_gb > 0) return rt.vram_gb;
      const gpuName = String(rt.gpu || "");
      const m = gpuName.match(/(\d{2,3})\s*GB/i);
      if (m) return Number(m[1]);
      const fromSpec = getSpecVramGb(rt.spec);
      if (fromSpec != null) return fromSpec;
      return null;
    }

    function isUnprobedA100Standard(rt) {
      if (!rt || typeof rt !== "object") return false;
      const acc = String(rt.spec?.accelerator || rt.gpu || "").trim().toUpperCase();
      const shape = String(rt.spec?.shape || "SHAPE_STANDARD").trim().toUpperCase();
      if (acc !== "A100" || shape === "SHAPE_HIGHMEM") return false;
      if (typeof rt.vram_gb === "number" && rt.vram_gb > 0) return false;
      if (/(\d{2,3})\s*GB/i.test(String(rt.gpu || ""))) return false;
      return true;
    }

    function getReusableWarmRuntimesForNotebook(state, nb, minVramGb = 0) {
      const runtimes = getWarmRuntimes(state);
      if (!runtimes.length) return [];
      const out = [];
      for (const rt of runtimes) {
        if (!rt || !rt.endpoint) continue;
        if (nb && doesWarmMatchNotebook(rt, nb)) continue;
        const isUnassigned = !rt.notebook_id;
        const vram = getRuntimeVramGb(rt);
        const unprobedA100 = isUnprobedA100Standard(rt);
        // Colab console A100 runtimes report SHAPE_STANDARD even when backed by 80GB SXM4 VRAM
        const maxPossibleVram = unprobedA100 ? Math.max(vram || 0, 80) : vram;
        const belowMinVram = Boolean(minVramGb > 0 && maxPossibleVram != null && maxPossibleVram < minVramGb);
        // Keep filtering under-VRAM GPUs bound to OTHER Notebooks, but NEVER hide an unassigned live Colab GPU
        if (!isUnassigned && belowMinVram) continue;
        const ownerNb = rt.notebook_id ? notebooks.find((n) => n.id === rt.notebook_id) : null;
        const ownerTitle =
          ownerNb?.title ||
          (rt.model ? String(rt.model).split("/").pop() : "") ||
          rt.notebook_id ||
          (rt.adopted
            ? L("Unassigned Colab GPU", "未绑定 Colab 活卡")
            : rt.recovered
              ? L("Recovered GPU", "已恢复 GPU")
              : L("Unassigned GPU", "未绑定 GPU"));
        const gpuLabel = formatGpuLabel(rt.gpu, rt.spec);
        const vramTag = unprobedA100 ? "40/80GB" : (vram != null ? `${vram}GB` : "");
        const isIdle = rt.state === "idle";
        out.push({
          rt,
          endpoint: rt.endpoint,
          gpuLabel,
          vram: maxPossibleVram,
          vramTag,
          belowMinVram,
          minVramGb,
          ownerTitle,
          isUnassigned,
          isIdle,
        });
      }
      // Idle runtimes first, then qualifying before below-min, then unassigned before bound, then higher VRAM
      out.sort((a, b) => {
        if (a.isIdle !== b.isIdle) return a.isIdle ? -1 : 1;
        if (a.belowMinVram !== b.belowMinVram) return a.belowMinVram ? 1 : -1;
        if (a.isUnassigned !== b.isUnassigned) return a.isUnassigned ? -1 : 1;
        return (b.vram || 0) - (a.vram || 0);
      });
      return out;
    }

    function getSelectedReuseEndpoint() {
      const raw = String($("spec")?.value || "");
      if (raw.startsWith("REUSE:")) {
        const ep = raw.slice(6).trim();
        return ep || null;
      }
      return null;
    }

    function getSelectedReuseRuntime() {
      const ep = getSelectedReuseEndpoint();
      if (!ep) return null;
      return getWarmRuntimes(runtimeState).find((r) => r && r.endpoint === ep) || null;
    }

    function populateSpecOptions(specs, { minVramGb = 0, keepSpec = null } = {}) {
      if (Array.isArray(specs) && specs.length > 0) {
        allAvailableSpecs = specs;
      }
      const sourceList = (Array.isArray(allAvailableSpecs) && allAvailableSpecs.length > 0
        ? allAvailableSpecs
        : DEFAULT_GPU_SPECS
      ).filter((s) => s?.eligible && s.key?.variant === "VARIANT_GPU");

      let filtered = sourceList;
      if (minVramGb > 0) {
        const qualifying = sourceList.filter((s) => {
          const vram = getSpecVramGb(s);
          if (vram == null || vram >= minVramGb) return true;
          return Boolean(keepSpec && isSameSpec(s.key, keepSpec));
        });
        if (qualifying.length > 0) {
          filtered = qualifying;
        } else if (sourceList.length > 0) {
          const maxVram = Math.max(...sourceList.map((s) => getSpecVramGb(s) || 0));
          filtered = sourceList.filter((s) => (getSpecVramGb(s) || 0) >= maxVram);
        }
      }

      const orderedForAuto = [...filtered];
      if (minVramGb >= 40) {
        orderedForAuto.sort((a, b) => {
          const va = getSpecVramGb(a) ?? 9999;
          const vb = getSpecVramGb(b) ?? 9999;
          if (vb !== va) return vb - va;
          const rank = (acc) => (acc === "G4" ? 0 : acc === "H100" ? 1 : 2);
          return rank(a.key?.accelerator) - rank(b.key?.accelerator);
        });
      }
      currentCandidateSpecs = orderedForAuto.map((s) => s.key);

      // Keep Script recommended GPU dropdown synced with live Colab GPUs
      const byAcc = new Map();
      for (const s of sourceList) {
        const acc = String(s?.key?.accelerator || "").trim().toUpperCase();
        if (!acc) continue;
        const vram = getSpecVramGb(s);
        const list = byAcc.get(acc) || [];
        if (vram != null && !list.includes(vram)) list.push(vram);
        byAcc.set(acc, list);
      }
      for (const [selId, includeAuto] of [
        ["edit-recommended-gpu", true],
      ]) {
        const sel = $(selId);
        if (!sel) continue;
        const prev = sel.value;
        sel.replaceChildren();
        if (includeAuto) {
          sel.add(new OptionCtor(L("Auto-rotate eligible GPUs", "自动轮询可用 GPU"), "AUTO"));
        }
        for (const [acc, vrams] of byAcc.entries()) {
          const sorted = [...vrams].sort((a, b) => a - b);
          const lbl = sorted.length ? `${acc} · ${sorted.join("/")}GB` : acc;
          sel.add(new OptionCtor(lbl, acc));
        }
        if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
          sel.value = prev;
        }
      }

      const select = $("spec");
      const prevValue = select.value;
      select.replaceChildren();

      const reusable = getReusableWarmRuntimesForNotebook(runtimeState, activeNotebook, minVramGb);
      const hasReusable = reusable.length > 0;

      let queueContainer = select;
      if (hasReusable) {
        const hasBoundReusable = reusable.some((item) => !item.isUnassigned);
        const reuseGroup = document.createElement("optgroup");
        reuseGroup.label = hasBoundReusable
          ? L(
              "Use Existing GPU (stops previous Notebook)",
              "复用现有 GPU（切换并停用原 Notebook）"
            )
          : L("Use Existing GPU", "复用现有 GPU");
        for (const item of reusable) {
          const vramPart = item.vramTag && !item.gpuLabel.includes(item.vramTag) ? ` · ${item.vramTag}` : "";
          const lowVramNote =
            item.belowMinVram && item.minVramGb > 0
              ? L(` (below ${item.minVramGb}GB)`, `（低于推荐 ${item.minVramGb}GB）`)
              : "";
          const label = item.isIdle
            ? item.isUnassigned
              ? L(
                  `Use ${item.gpuLabel}${vramPart} · ${item.ownerTitle}${lowVramNote}`,
                  `复用 ${item.gpuLabel}${vramPart} · ${item.ownerTitle}${lowVramNote}`
                )
              : L(
                  `Use ${item.gpuLabel}${vramPart} · from ${item.ownerTitle}${lowVramNote}`,
                  `复用 ${item.gpuLabel}${vramPart} · 接管 ${item.ownerTitle}${lowVramNote}`
                )
            : L(
                `${item.gpuLabel}${vramPart} · ${item.ownerTitle} (Busy)`,
                `${item.gpuLabel}${vramPart} · ${item.ownerTitle}（运行中）`
              );
          const opt = new OptionCtor(label, `REUSE:${item.endpoint}`);
          if (!item.isIdle) opt.disabled = true;
          reuseGroup.append(opt);
        }
        select.append(reuseGroup);

        const queueGroup = document.createElement("optgroup");
        queueGroup.label = L("Queue New GPU", "新排队申请 GPU");
        select.append(queueGroup);
        queueContainer = queueGroup;
      }

      const appendOpt = (opt) => {
        if (queueContainer === select) {
          select.add(opt);
        } else {
          queueContainer.append(opt);
        }
      };

      let defaultQueueVal = "";
      if (filtered.length > 1) {
        const autoLabel =
          minVramGb > 0
            ? L(
                `Auto-rotate GPUs (≥ ${minVramGb}GB · ${filtered.length})`,
                `自动轮询可用 GPU（≥ ${minVramGb}GB · ${filtered.length} 款）`
              )
            : L(
                `Auto-rotate GPUs (${filtered.length})`,
                `自动轮询可用 GPU（${filtered.length} 款）`
              );
        appendOpt(new OptionCtor(autoLabel, "AUTO"));
        defaultQueueVal = "AUTO";
      }
      for (const s of filtered) {
        const val = JSON.stringify(s.key);
        if (!defaultQueueVal) defaultQueueVal = val;
        appendOpt(new OptionCtor(formatSpecOptionLabel(s), val));
      }

      const opts = Array.from(select.options);
      if (prevValue && opts.some((o) => o.value === prevValue && !o.disabled)) {
        select.value = prevValue;
      } else if (defaultQueueVal && opts.some((o) => o.value === defaultQueueVal)) {
        // Default to normal queue choice rather than auto-hijacking another Notebook's GPU
        select.value = defaultQueueVal;
      }
    }

    function getActiveSpecForNotebook(nb) {
      if (!nb) return null;
      const activeJob = jobsList.find(
        (j) =>
          ["queued", "running", "cancelling"].includes(j.status) &&
          j.notebook_id === nb.id &&
          j.spec &&
          j.spec.accelerator
      );
      if (activeJob) {
        if (Array.isArray(activeJob.candidate_specs) && activeJob.candidate_specs.length > 1) {
          return { mode: "auto", spec: activeJob.spec };
        }
        return activeJob.spec;
      }
      const warm = getWarmRuntimeForNotebook(runtimeState, nb);
      if (warm && warm.spec?.accelerator) return warm.spec;
      return null;
    }

    function applyNotebookSpecOptions(nb) {
      const minVramGb = getNotebookMinVramGb(nb);
      const activeSpec = getActiveSpecForNotebook(nb);
      const keepSpec = activeSpec?.mode === "auto" ? activeSpec.spec : activeSpec;
      populateSpecOptions(null, { minVramGb, keepSpec });
      if (activeSpec?.mode === "auto") {
        selectRecommendedSpec("AUTO");
      } else if (activeSpec?.accelerator) {
        selectRecommendedSpec(activeSpec.accelerator, activeSpec.shape);
      } else if (nb?.recommended_gpu) {
        selectRecommendedSpec(nb.recommended_gpu, nb.recommended_shape);
      }
    }

    function setLockedState(errorMessage = "") {
      token = "";
      sessionStorage.removeItem("panelSession");
      $("unlock").hidden = false;
      $("controls").hidden = true;
      $("runtime-group").hidden = true;
      $("google-first-banner").hidden = true;
      $("account-pill").textContent = L("Locked", "未解锁");
      $("account-pill").className = "pill pill-muted";
      const etaPill = $("cu-eta-pill");
      if (etaPill) {
        etaPill.textContent = "";
        etaPill.hidden = true;
      }
      const netBar = $("net-live-bar");
      if (netBar) {
        netBar.replaceChildren();
        netBar.hidden = true;
      }
      stopNetPoll();
      if (errorMessage) {
        notice(errorMessage, true);
      }
    }

    function updateGoogleBanner(connected) {
      $("google-first-banner").hidden = !token || Boolean(connected);
    }

    function formatSyncClock(iso) {
      if (!iso) return "";
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return "";
      const hh = String(d.getHours()).padStart(2, "0");
      const mm = String(d.getMinutes()).padStart(2, "0");
      return `${hh}:${mm}`;
    }

    function renderDriveSyncStatus(syncInfo) {
      lastDriveSyncInfo = syncInfo || null;
      const pill = $("drive-sync-pill");
      const retryBtn = $("btn-drive-pull");
      if (syncInfo?.ok) {
        const hhmm = formatSyncClock(syncInfo.synced_at);
        pill.textContent = hhmm ? L(`Drive Synced · ${hhmm}`, `Drive 已同步 · ${hhmm}`) : L("Drive Synced", "Drive 已同步");
        pill.className = "pill pill-ok";
        pill.title = syncInfo.synced_at
          ? L(`Auto-sync enabled · Last sync ${syncInfo.synced_at}`, `已开启自动同步 · 最近同步 ${syncInfo.synced_at}`)
          : L("Auto-sync enabled; all changes sync to Google Drive", "已开启自动同步，所有改动自动保存到 Google Drive");
        if (retryBtn) retryBtn.hidden = true;
      } else if (syncInfo?.code === "drive_api_not_enabled" && syncInfo?.detail?.enable_url) {
        pill.textContent = L("Enable Drive API", "需启用 Drive API");
        pill.className = "pill pill-err";
        pill.title = formatErrorDetail(syncInfo.error);
        if (retryBtn) retryBtn.hidden = false;
        const enableUrl = String(syncInfo.detail.enable_url);
        if (enableUrl.startsWith("https://console.developers.google.com/")) {
          const bar = $("notice");
          const link = document.createElement("a");
          link.href = enableUrl;
          link.target = "_blank";
          link.rel = "noreferrer";
          link.textContent = L("Enable Google Drive API", "启用 Google Drive API");
          link.className = "auth-link";
          bar.replaceChildren(
            makeEl("span", `${syncInfo.error || L("Please enable Google Drive API first", "请先启用 Google Drive API")} `),
            link
          );
          bar.classList.add("notice-error");
          bar.hidden = false;
        }
      } else if (syncInfo?.error) {
        pill.textContent = L("Drive Sync Error", "Drive 同步异常");
        pill.className = "pill pill-err";
        pill.title = L(
          `${formatErrorDetail(syncInfo.error)} (auto-retrying every 30s)`,
          `${formatErrorDetail(syncInfo.error)}（后台每 30 秒自动重试）`
        );
        if (retryBtn) retryBtn.hidden = false;
      } else {
        pill.textContent = L("Drive Auto-Sync", "Drive 自动同步中");
        pill.className = "pill pill-muted";
        pill.title = L("Connect Google account for automatic two-way sync", "连接 Google 账号后自动双向同步");
        if (retryBtn) retryBtn.hidden = true;
      }
    }

    function applyStudioSettings(settings) {
      if (!settings || typeof settings !== "object") return;
      const isAuthoritative =
        Boolean(settings.updated_at) ||
        Boolean(settings.drive_sync?.ok) ||
        (settings.drive_cache_dir && settings.drive_cache_dir !== DEFAULT_DRIVE_CACHE_DIR);

      if (settings.keep_alive_seconds != null) {
        const kaStr = String(settings.keep_alive_seconds);
        if (["-1", "1800", "600", "7200", "0"].includes(kaStr)) {
          $("setting-keep-alive").value = kaStr;
          if (isAuthoritative || !localStore?.getItem("panelKeepAlive")) {
            $("keep-alive").value = kaStr;
          }
        }
      }
      if (typeof settings.use_drive_cache === "boolean") {
        $("setting-use-drive-cache").checked = settings.use_drive_cache;
        if (isAuthoritative || !localStore?.getItem("panelDriveCache")) {
          $("use-drive-cache").checked = settings.use_drive_cache;
        }
      }
      if (typeof settings.save_outputs_to_drive === "boolean" && $("setting-save-outputs-to-drive")) {
        $("setting-save-outputs-to-drive").checked = settings.save_outputs_to_drive;
      }
      if (settings.drive_cache_dir) {
        const localDir = localStore ? localStore.getItem("panelDriveCacheDir") : null;
        if (isAuthoritative || !localDir) {
          $("drive-cache-dir").value = settings.drive_cache_dir;
        }
      }
      if (typeof settings.pi_auto_gpu_test === "boolean" && $("pi-auto-gpu-test") && !piAutoGpuTestUserToggled) {
        if (isAuthoritative || localStore?.getItem("panelPiAutoGpuTest") == null) {
          $("pi-auto-gpu-test").checked = settings.pi_auto_gpu_test;
          syncPiAutoGpuTestTooltip();
        }
      }
      if (typeof settings.pi_auto_diagnose === "boolean" && $("pi-auto-diagnose") && !piAutoDiagnoseUserToggled) {
        if (isAuthoritative || localStore?.getItem("panelPiAutoDiagnose") == null) {
          $("pi-auto-diagnose").checked = settings.pi_auto_diagnose;
          syncPiAutoGpuTestTooltip();
        }
      }
      if (settings.ui_locale && !localeUserToggled) {
        const savedLoc = localStore ? localStore.getItem("panelLocale") : null;
        if ((isAuthoritative || !savedLoc) && normalizeLocale(settings.ui_locale) !== getLocale()) {
          applyLocale(settings.ui_locale, { persistLocal: true, persistRemote: false, rerender: true });
        }
      }
      $("hf-key").placeholder = settings.has_hf_token ? L("Saved (leave blank to keep)", "已保存，留空不变") : "hf_...";
      if (settings.drive_sync) {
        renderDriveSyncStatus(settings.drive_sync);
      }
      if (!activeNotebook?.recommended_gpu && settings.default_gpu) {
        selectRecommendedSpec(settings.default_gpu, settings.default_shape);
      }
      updateApiDrawer();
    }

    async function refreshSettings() {
      try {
        const settings = await api("settings");
        applyStudioSettings(settings);
      } catch (err) {
        if (err.status !== 404) {
          renderDriveSyncStatus({ ok: false, error: formatError(err) });
        }
      }
    }

    function renderAccountWarnings(warnings) {
      const box = $("account-warnings");
      const items = [];
      if (warnings && typeof warnings === "object") {
        const entries = Array.isArray(warnings)
          ? warnings.map((v, i) => [L(`Warning ${i + 1}`, `告警 ${i + 1}`), v])
          : Object.entries(warnings);
        for (const [key, value] of entries) {
          if (!value) continue;
          const text =
            typeof value === "string"
              ? value
              : value.error || value.message || formatErrorDetail(value);
          items.push(makeEl("p", `${key}: ${text}`));
        }
      }
      box.replaceChildren(...items);
      box.hidden = items.length === 0;
    }

    function renderPiStatus(status) {
      piStatus = status;
      const pill = $("pi-status");
      if (!status?.available) {
        pill.textContent = L("Pi Unavailable", "Pi 不可用");
        pill.className = "pill pill-err";
        pill.title = status?.error || "";
        return;
      }
      if (status.default_provider && status.default_model) {
        pill.textContent = `${status.default_provider} / ${status.default_model}`;
        pill.className = "pill pill-ok";
        pill.title = status.sdk_version ? `Pi SDK ${status.sdk_version}` : "";
        return;
      }
      if (status.sdk_version || Array.isArray(status.configured_providers)) {
        pill.textContent = L("No Model Set", "未配置模型");
        pill.className = "pill pill-warn";
        pill.title = status.sdk_version ? `Pi SDK ${status.sdk_version}` : "";
        return;
      }
      pill.textContent = status.version ? `Pi ${status.version}` : L("Pi Ready", "Pi 就绪");
      pill.className = "pill pill-ok";
      pill.title = status.path || "";
    }

    async function refreshPiStatus() {
      try {
        const data = await api("pi/status");
        renderPiStatus(data);
      } catch (err) {
        renderPiStatus({ available: false, error: formatError(err) });
      }
    }

    function stopNetPoll() {
      if (netPollTimer !== null) {
        cancelTimeout(netPollTimer);
        netPollTimer = null;
      }
    }

    function renderLiveNetworkBar(data, { checking = false } = {}) {
      const bar = $("net-live-bar");
      if (!bar) return;
      if (!token || $("controls")?.hidden) {
        bar.hidden = true;
        return;
      }
      if (!data) {
        if (checking) {
          bar.replaceChildren(makeEl("span", L("Network…", "网络检测中…"), "pill pill-muted"));
          bar.title = L("Checking Google Colab, Hugging Face & egress IP…", "正在检测 Google Colab、Hugging Face 与出口 IP…");
          bar.hidden = false;
        }
        return;
      }

      const source = data?.checks || data?.targets || data || {};
      const colab = source.colab || source.google_colab || source.google || null;
      const hf = source.huggingface || source.hf || source.hugging_face || null;
      const egress = data?.egress && typeof data.egress === "object" ? data.egress : null;
      const greg = egress?.google_region && typeof egress.google_region === "object" ? egress.google_region : null;
      const v4 = egress?.ipv4 && typeof egress.ipv4 === "object" ? egress.ipv4 : null;
      const v6 = egress?.ipv6 && typeof egress.ipv6 === "object" ? egress.ipv6 : null;

      const chips = [];
      const tips = [];

      if (colab) {
        const colabOk = Boolean(colab.ok);
        const restricted = Boolean(greg?.colab_restricted);
        const gCode = greg?.country_code || "";
        const gIp = greg?.ip || (!v4 || v4.country_code === gCode ? v4?.ip || "" : "");
        const colabLabelParts = [];
        if (!colabOk) {
          colabLabelParts.push(L("Colab ✕", "Colab 不可达"));
        } else if (restricted) {
          colabLabelParts.push(L("Colab Blocked", "Colab 受限"));
        } else {
          colabLabelParts.push("Colab ✓");
        }
        if (gCode) colabLabelParts.push(gCode);
        if (gIp) colabLabelParts.push(gIp);
        const colabClass = !colabOk || restricted ? "pill pill-err" : "pill pill-ok";
        chips.push(makeEl("span", colabLabelParts.join(" · "), colabClass));

        const colabTip = [
          "Google Colab",
          colabOk ? L("Reachable", "可达") : L("Unreachable", "不可达"),
          colab.status != null ? `HTTP ${colab.status}` : "",
          colab.latency_ms != null ? `${Math.round(colab.latency_ms)}ms` : "",
          !colabOk ? formatErrorDetail(colab.error || colab.detail || colab.message) : "",
        ].filter(Boolean);
        tips.push(colabTip.join(" · "));

        if (greg && (greg.ok || greg.ip || greg.country_code || greg.country_name)) {
          const regionText =
            greg.country_name && greg.country_code
              ? `${greg.country_name} (${greg.country_code})`
              : greg.country_name || greg.country_code || "";
          const gTip = [L("Google / Colab Egress", "Google / Colab 出口"), greg.ip || "", regionText].filter(Boolean);
          if (restricted) {
            gTip.push(
              L(
                "Colab may block this location (HTTP 503) — switch proxy to US/EU/JP/TW",
                "Colab 可能限制该地区分配 GPU（HTTP 503），建议切至美/欧/日/台节点"
              )
            );
          }
          tips.push(gTip.join(" · "));
        }
      }

      if (hf) {
        const hfOk = Boolean(hf.ok);
        chips.push(makeEl("span", hfOk ? "HF ✓" : L("HF ✕", "HF 不可达"), hfOk ? "pill pill-ok" : "pill pill-err"));
        const hfTip = [
          "Hugging Face",
          hfOk ? L("Reachable", "可达") : L("Unreachable", "不可达"),
          hf.status != null ? `HTTP ${hf.status}` : "",
          hf.latency_ms != null ? `${Math.round(hf.latency_ms)}ms` : "",
          !hfOk ? formatErrorDetail(hf.error || hf.detail || hf.message) : "",
        ].filter(Boolean);
        tips.push(hfTip.join(" · "));
      }

      if (v6 && v6.leak_warning) {
        chips.push(
          makeEl(
            "span",
            L(`IPv6 Leak (${v6.country_code || "CN"})`, `IPv6 泄漏 (${v6.country_code || "CN"})`),
            "pill pill-warn"
          )
        );
      } else if (v4 && v4.ip) {
        const diffFromGoogle =
          !greg?.ip && !greg?.country_code
            ? true
            : Boolean(
                (v4.country_code && greg?.country_code && v4.country_code !== greg.country_code) ||
                  (greg?.ip && v4.ip !== greg.ip)
              );
        if (diffFromGoogle) {
          const v4Chip = [v4.country_code || "IPv4", v4.ip].filter(Boolean).join(" · ");
          chips.push(makeEl("span", v4Chip, "pill pill-muted"));
        }
      }

      if (v4 && v4.ip) {
        const loc = [v4.location, v4.country_code, v4.colo ? `edge ${v4.colo}` : ""].filter(Boolean).join(" / ");
        tips.push([L("General Egress (IPv4)", "常规出口（IPv4）"), v4.ip, loc].filter(Boolean).join(" · "));
      }
      if (v6 && v6.ip) {
        const v6Tip = [L("IPv6 Egress", "IPv6 出口"), v6.ip, v6.country_code || ""];
        if (v6.leak_warning) {
          v6Tip.push(
            L(
              "Direct IPv6 bypasses IPv4-only TUN and may cause HF/Google resets",
              "检测到直连 IPv6 绕过代理，可能导致 Hugging Face / Google 连接重置"
            )
          );
        }
        tips.push(v6Tip.filter(Boolean).join(" · "));
      }

      if (data.checked_at) {
        const hm = formatSyncClock(data.checked_at);
        if (hm) {
          tips.push(L(`Auto-checks every 1 min · Updated ${hm} · Click to refresh`, `每 1 分钟自动检测 · 更新于 ${hm} · 点击立即刷新`));
        }
      } else {
        tips.push(L("Auto-checks every 1 min · Click to refresh", "每 1 分钟自动检测 · 点击立即刷新"));
      }

      if (chips.length === 0) {
        chips.push(makeEl("span", L("Network OK", "网络正常"), "pill pill-muted"));
      }
      bar.replaceChildren(...chips);
      bar.title = tips.join("\n");
      bar.setAttribute("aria-label", tips.join("; "));
      bar.hidden = false;
    }

    async function refreshNetworkStatus({ force = false, silent = true } = {}) {
      if (destroyed || !token || $("controls")?.hidden || netCheckInFlight) return null;
      const bar = $("net-live-bar");
      netCheckInFlight = true;
      if (bar) {
        bar.disabled = true;
        if (!lastNetStatus) renderLiveNetworkBar(null, { checking: true });
      }
      try {
        const path = force ? "network?force=1" : "network";
        const result = await api(path, "GET");
        if (destroyed) return null;
        lastNetStatus = result;
        lastNetCheckAt = getNow();
        renderLiveNetworkBar(result);
        return result;
      } catch (err) {
        if (!silent) {
          notice(L(`Connectivity check failed: ${formatError(err)}`, `连通性检测失败：${formatError(err)}`), true);
        }
        return null;
      } finally {
        netCheckInFlight = false;
        if (bar) bar.disabled = false;
      }
    }

    function scheduleNetPoll() {
      stopNetPoll();
      if (destroyed) return;
      netPollTimer = scheduleTimeout(async () => {
        netPollTimer = null;
        if (destroyed) return;
        if (token && !$("controls").hidden && !document.hidden) {
          await refreshNetworkStatus({ force: false, silent: true });
        }
        scheduleNetPoll();
      }, NET_POLL_INTERVAL_MS);
    }

    function renderRuntime(state, { showLive = false } = {}) {
      const summary = formatWarmRuntimeSummary(state);
      const pill = $("runtime-status");
      pill.textContent = summary.text;
      pill.className = summary.active
        ? summary.busy
          ? "pill pill-warn"
          : "pill pill-ok"
        : "pill pill-muted";

      const runtimes = getWarmRuntimes(state);
      const activeWarm = getWarmRuntimeForNotebook(state, activeNotebook) || runtimes[0] || null;
      if (runtimes.length > 0) {
        pill.title = runtimes
          .map((r) => {
            const g = formatGpuLabel(r.gpu, r.spec);
            const m = r.model
              ? String(r.model).split("/").pop()
              : r.notebook_id || (r.adopted ? L("Unassigned Colab GPU", "未绑定 Colab 活卡") : L("Unloaded", "未加载"));
            const st = r.state === "busy" ? L("Running", "运行中") : L("Ready", "就绪");
            const ttl = r.always_on || r.keep_alive_seconds === -1 ? L("Always On", "一直保活") : `${Math.round((r.idle_remaining_seconds || 0) / 60)}m`;
            return `${g} · ${m} · ${st} · ${ttl}`;
          })
          .join("\n");
      } else {
        pill.title = "";
      }
      if ($("runtime-release")) {
        $("runtime-release").textContent = runtimes.length > 1 ? L("Release All", "全部释放") : L("Release", "释放");
      }
      if (activeWarm && $("warm-keep-alive")) {
        const kaStr = String(activeWarm.keep_alive_seconds ?? -1);
        if (["-1", "1800", "600", "7200", "0"].includes(kaStr)) {
          $("warm-keep-alive").value = kaStr;
        }
      }

      const recErr = formatErrorDetail(state?.recovery_error);
      $("runtime-recovery-error").textContent = recErr ? L(`Runtime release warning: ${recErr}`, `运行时释放警告：${recErr}`) : "";
      $("runtime-recovery-error").hidden = !recErr;
      if (recErr) setSettingsOpen(true);

      const liveList = state?.live_assignments ?? state?.assignments;
      const liveError = formatErrorDetail(state?.live_error);
      if (showLive || Array.isArray(liveList) || liveError) {
        const box = $("runtime-live-list");
        const rows = [];
        if (liveError) {
          rows.push(makeEl("p", L(`Failed to check live runtimes: ${liveError}`, `核查活跃实例失败：${liveError}`), "status-err"));
        } else if (Array.isArray(liveList) && liveList.length > 0) {
          rows.push(makeEl("p", L(`Live Colab Instances · ${liveList.length}`, `Colab 活跃实例 · ${liveList.length}`)));
          const ul = makeEl("ul", "", "live-rt-list");
          const managedByEp = new Map(runtimes.map((r) => [r.endpoint, r]));
          for (const item of liveList) {
            const isObj = item && typeof item === "object";
            const ep = typeof item === "string" ? item : item?.endpoint || item?.name || JSON.stringify(item);
            const acc = isObj ? [item.accelerator, item.variant].filter(Boolean).join(" / ") : "";
            const managedRt = managedByEp.get(ep) || null;
            const isManaged = Boolean((isObj && item.managed) || managedRt);
            const nbId = (isObj ? item.notebook_id : null) || managedRt?.notebook_id || null;
            const ownerNb = nbId ? notebooks.find((n) => n.id === nbId) : null;
            const isBusy = (isObj && item.state === "busy") || managedRt?.state === "busy";
            const statusTag = !isManaged
              ? L("Unmanaged", "未接管")
              : nbId
                ? L(`Bound · ${ownerNb?.title || nbId}`, `已绑定 · ${ownerNb?.title || nbId}`)
                : L("Unassigned · Reusable", "未绑定 · 可复用");

            const li = makeEl("li", "", "live-rt-row");
            const infoText = [ep, acc, statusTag].filter(Boolean).join(" · ");
            li.append(makeEl("span", infoText, "live-rt-info"));

            const actions = makeEl("span", "", "live-rt-actions");
            if (!isManaged && typeof ep === "string" && ep) {
              const adoptBtn = makeEl("button", L("Adopt", "接管"), "quiet small live-rt-adopt");
              adoptBtn.type = "button";
              adoptBtn.addEventListener("click", async () => {
                adoptBtn.disabled = true;
                try {
                  runtimeState = await api("runtime/adopt", "POST", { endpoint: ep });
                  renderRuntime(runtimeState, { showLive: true });
                  notice(
                    L(
                      `Adopted ${ep} — pick "Use Existing GPU" in any Notebook or click Release.`,
                      `已接管 ${ep}，可在任意 Notebook 的 GPU 列表中直接复用或手动释放。`
                    )
                  );
                } catch (err) {
                  adoptBtn.disabled = false;
                  notice(L(`Failed to adopt GPU: ${formatError(err)}`, `接管 GPU 失败：${formatError(err)}`), true);
                }
              });
              actions.append(adoptBtn);
            }
            if (!isBusy && typeof ep === "string" && ep) {
              const relBtn = makeEl("button", L("Release", "释放"), "danger-quiet small live-rt-release");
              relBtn.type = "button";
              relBtn.addEventListener("click", async () => {
                relBtn.disabled = true;
                try {
                  if (isManaged) {
                    await api("runtime/release", "POST", { endpoint: ep });
                  } else {
                    await api("runtime/cleanup", "POST", { endpoints: [ep] });
                  }
                  notice(L(`Released ${ep}`, `已释放 ${ep}`));
                  await refreshRuntime(true);
                  await refreshAccountQuiet();
                } catch (err) {
                  relBtn.disabled = false;
                  notice(L(`Failed to release ${ep}: ${formatError(err)}`, `释放 ${ep} 失败：${formatError(err)}`), true);
                }
              });
              actions.append(relBtn);
            }
            if (actions.children.length > 0) {
              li.append(actions);
            }
            ul.append(li);
          }
          rows.push(ul);
        } else {
          rows.push(makeEl("p", L("No active Colab instances", "当前无活跃 Colab 实例"), "status-ok"));
        }
        box.replaceChildren(...rows);
        box.hidden = false;
        if (showLive) setSettingsOpen(true);
      }
      const reuseSig = runtimes
        .map((r) => `${r.endpoint || ""}:${r.state || ""}:${r.notebook_id || ""}:${r.gpu || ""}`)
        .sort()
        .join("|");
      if (reuseSig !== lastWarmReuseSig) {
        lastWarmReuseSig = reuseSig;
        const minVramGb = getNotebookMinVramGb(activeNotebook);
        const activeSpec = getActiveSpecForNotebook(activeNotebook);
        const keepSpec = activeSpec?.mode === "auto" ? activeSpec.spec : activeSpec;
        populateSpecOptions(null, { minVramGb, keepSpec });
        const ownWarm = getWarmRuntimeForNotebook(state, activeNotebook);
        const ownWarmKey = activeNotebook?.id ? `${activeNotebook.id}:${ownWarm?.endpoint || ""}` : "";
        if (ownWarm?.spec?.accelerator && ownWarmKey !== lastActiveNbWarmKey) {
          selectRecommendedSpec(ownWarm.spec.accelerator, ownWarm.spec.shape);
        }
        lastActiveNbWarmKey = ownWarmKey;
      }
      renderServiceStatus();
      updateApiDrawer();
      renderNotebookList();
      const warmEpKey = runtimes.map((r) => r.endpoint || "").filter(Boolean).sort().join(",");
      if (warmEpKey !== lastWarmEndpoint) {
        lastWarmEndpoint = warmEpKey;
        if (accountInfo?.connected) {
          refreshAccountQuiet();
        }
      }
      renderAccountAndCuEta();
    }

    async function refreshRuntime(live = false) {
      try {
        runtimeState = await api(live ? "runtime?live=1" : "runtime");
        renderRuntime(runtimeState, { showLive: live });
        if (live && Array.isArray(runtimeState?.adopted_endpoints) && runtimeState.adopted_endpoints.length > 0) {
          const n = runtimeState.adopted_endpoints.length;
          notice(
            L(
              `Auto-discovered ${n} live Colab GPU(s); select "Use Existing GPU" in any Notebook or click Release.`,
              `自动发现 ${n} 台未绑定 Colab 活卡，可在任意 Notebook 的 GPU 下拉中直接复用，或点击释放。`
            )
          );
        }
      } catch (err) {
        $("runtime-status").textContent = L("Error", "状态异常");
        $("runtime-status").className = "pill pill-err";
        if (live) {
          const msg = L(`Failed to check runtime: ${formatError(err)}`, `核查运行时失败：${formatError(err)}`);
          $("runtime-live-list").replaceChildren(makeEl("p", msg, "status-err"));
          $("runtime-live-list").hidden = false;
          setSettingsOpen(true);
          notice(msg, true);
        }
      }
    }

    function renderAccountAndCuEta() {
      const etaPill = $("cu-eta-pill");
      if (!accountInfo?.connected) {
        if (etaPill) {
          etaPill.textContent = "";
          etaPill.hidden = true;
        }
        return;
      }

      const u = accountInfo.usage;
      const elapsedSec = accountUsageAt > 0 ? Math.max(0, (getNow() - accountUsageAt) / 1000) : 0;
      const activeAssignmentsCount = Array.isArray(accountInfo.active_assignments)
        ? accountInfo.active_assignments.length
        : 0;
      const eta = formatCuRemainingTime(u, { elapsedSec, activeAssignmentsCount });

      const parts = [accountInfo.email || L("Connected", "已连接")];
      if (accountInfo.tier) parts.push(formatTier(accountInfo.tier));
      if (u && u.paid_compute_units_balance != null) {
        const displayBal = eta ? formatCuBalance(eta.liveBalance) : formatCuBalance(u.paid_compute_units_balance);
        if (displayBal) {
          parts.push(`${displayBal} CU`);
        }
      }
      $("account-pill").textContent = parts.join(" · ");
      $("account-pill").className = "pill pill-ok";

      if (etaPill) {
        if (eta) {
          etaPill.textContent = L(`${eta.text} left`, `剩余 ${eta.text}`);
          etaPill.className = `pill pill-${eta.level}`;
          etaPill.title = L(
            `${eta.count} active runtime(s) · ${formatCuBalance(eta.rate)} CU/hr · Balance ${formatCuBalance(eta.liveBalance)} CU`,
            `当前 ${eta.count} 个活跃运行时 · 消耗 ${formatCuBalance(eta.rate)} CU/小时 · 余额 ${formatCuBalance(eta.liveBalance)} CU`
          );
          etaPill.hidden = false;
        } else {
          etaPill.textContent = "";
          etaPill.title = "";
          etaPill.hidden = true;
        }
      }
    }

    function isAccountAuthFailure(info, errStatus = null) {
      const code = String(info?.code || "").trim().toLowerCase();
      const blockerCode = String(info?.blocker?.code || "").trim().toLowerCase();
      if (["colab_api_not_enabled", "colab_api_project_required"].includes(blockerCode)) return false;
      if (["not_authenticated", "auth_expired", "invalid_credentials"].includes(code)) return true;
      if (info?.errors && typeof info.errors === "object" && info.errors.permission) return true;
      const st = Number(errStatus || info?.blocker?.status || 0);
      return st === 401 || st === 403 || st === 428;
    }

    async function refreshAccountQuiet() {
      if (!token || (!accountInfo?.connected && !accountNetworkDegraded) || accountQuietInFlight || destroyed) return;
      accountQuietInFlight = true;
      try {
        const fresh = await api("account");
        if (fresh && typeof fresh === "object" && fresh.connected) {
          const recovered = accountNetworkDegraded;
          accountNetworkDegraded = false;
          accountHadVerifiedIdentity = true;
          if (fresh.email) accountLastEmail = fresh.email;
          accountInfo = fresh;
          accountUsageAt = getNow();
          renderAccountWarnings(accountInfo.warnings);
          if (recovered) {
            populateSpecOptions(accountInfo.specs, {
              minVramGb: getNotebookMinVramGb(activeNotebook),
              keepSpec: getActiveSpecForNotebook(activeNotebook),
            });
            if (activeNotebook) applyNotebookSpecOptions(activeNotebook);
          }
          renderAccountAndCuEta();
          updateGoogleBanner(true);
        }
      } catch {
        // Ignore transient background poll errors; manual refresh surfaces errors visibly
      } finally {
        accountQuietInFlight = false;
      }
    }

    async function refreshAccount() {
      $("account-pill").textContent = L("Loading…", "读取中…");
      $("account-pill").className = "pill pill-muted";
      renderAccountWarnings(null);
      let errStatus = null;
      try {
        accountInfo = await api("account");
        accountUsageAt = getNow();
      } catch (e) {
        errStatus = e?.status || null;
        accountInfo = e.data && typeof e.data === "object" ? { ...e.data } : {};
        if (!accountInfo.code && e?.code) accountInfo.code = e.code;
        if (!accountInfo.error) accountInfo.error = formatError(e);
        if (!accountInfo.detail && e.detail) accountInfo.detail = e.detail;
      }

      if (accountInfo.identity_verified || accountInfo.connected) {
        accountHadVerifiedIdentity = true;
      }
      if (accountInfo.email) {
        accountLastEmail = accountInfo.email;
      }

      renderAccountWarnings(accountInfo.warnings);
      populateSpecOptions(accountInfo.specs, {
        minVramGb: getNotebookMinVramGb(activeNotebook),
        keepSpec: getActiveSpecForNotebook(activeNotebook),
      });
      if (activeNotebook) {
        applyNotebookSpecOptions(activeNotebook);
      }

      if (accountInfo.connected) {
        accountNetworkDegraded = false;
        renderAccountAndCuEta();
        updateGoogleBanner(true);
        if (Array.isArray(accountInfo.adopted_endpoints) && accountInfo.adopted_endpoints.length > 0) {
          const n = accountInfo.adopted_endpoints.length;
          await refreshRuntime(false);
          notice(
            L(
              `Auto-discovered ${n} live Colab GPU(s); select "Use Existing GPU" in any Notebook or click Release.`,
              `自动发现 ${n} 台未绑定 Colab 活卡，可在任意 Notebook 的 GPU 下拉中直接复用，或点击释放。`
            )
          );
        }
      } else {
        const blockerCode = String(accountInfo?.blocker?.code || "").trim().toLowerCase();
        const colabApiSetupMissing = ["colab_api_not_enabled", "colab_api_project_required"].includes(blockerCode);
        const authFailed = isAccountAuthFailure(accountInfo, errStatus);
        const transientNet = !authFailed && !colabApiSetupMissing && (accountInfo.identity_verified || accountHadVerifiedIdentity);
        const displayEmail = accountInfo.email || accountLastEmail || "";
        const errText = accountInfo.error
          ? formatError({ message: accountInfo.error, detail: accountInfo.detail })
          : L("Disconnected", "未连接");
        if (colabApiSetupMissing) {
          accountNetworkDegraded = false;
          $("account-pill").textContent = displayEmail
            ? L(`${displayEmail} · Enable Colab API`, `${displayEmail} · 需启用 Colab API`)
            : L("Enable Colab API", "需启用 Colab API");
          $("account-pill").className = "pill pill-warn";
          renderAccountAndCuEta();
          updateGoogleBanner(true);
          const enableUrl = String(accountInfo?.blocker?.detail?.enable_url || "");
          if (
            enableUrl.startsWith("https://console.developers.google.com/") ||
            enableUrl.startsWith("https://console.cloud.google.com/")
          ) {
            const bar = $("notice");
            const link = document.createElement("a");
            link.href = enableUrl;
            link.target = "_blank";
            link.rel = "noreferrer";
            link.textContent = L("Open Google Cloud Console", "前往 Google Cloud 启用 Colab API");
            link.className = "auth-link";
            bar.replaceChildren(
              makeEl("span", `${accountInfo.blocker.error || L("Please enable Colab API in your Google Cloud project", "请先在 Google Cloud 项目中启用免费的 Colab API")} `),
              link
            );
            bar.classList.add("notice-error");
            bar.hidden = false;
          } else if (accountInfo.blocker?.error) {
            notice(accountInfo.blocker.error, true);
          }
        } else if (transientNet) {
          accountNetworkDegraded = true;
          $("account-pill").textContent = displayEmail
            ? L(`${displayEmail} · Network Error`, `${displayEmail} · 网络异常`)
            : L("Network Error", "网络异常");
          $("account-pill").className = "pill pill-warn";
          renderAccountAndCuEta();
          updateGoogleBanner(true);
        } else {
          accountNetworkDegraded = false;
          $("account-pill").textContent = accountInfo.email
            ? L(`${accountInfo.email} · Auth Needed`, `${accountInfo.email} · 需授权`)
            : L("Disconnected", "未连接");
          $("account-pill").className = "pill pill-warn";
          renderAccountAndCuEta();
          updateGoogleBanner(false);
        }
        if (!colabApiSetupMissing && accountInfo.error) notice(errText, true);
      }
    }

    async function loadAccountStatus() {
      try {
        const { previous, attempt } = await api("account/status");
        const expired = attempt?.status === 401 && (!previous || attempt.time >= previous.time);
        if (expired) {
          accountNetworkDegraded = false;
          $("account-pill").textContent = L("Auth Expired", "授权过期");
          $("account-pill").className = "pill pill-warn";
          updateGoogleBanner(false);
          return;
        }
        if (previous?.identity_verified) {
          accountHadVerifiedIdentity = true;
          if (previous.email) accountLastEmail = previous.email;
          await refreshAccount();
        } else {
          accountNetworkDegraded = false;
          $("account-pill").textContent = L("Disconnected", "未连接");
          $("account-pill").className = "pill pill-muted";
          updateGoogleBanner(false);
        }
      } catch (err) {
        $("account-pill").textContent = L("Error", "状态异常");
        $("account-pill").className = "pill pill-err";
        updateGoogleBanner(false);
        notice(L(`Failed to load account status: ${formatError(err)}`, `账号状态读取失败：${formatError(err)}`), true);
      }
    }

    function upsertNotebook(nb) {
      if (!nb || !nb.id) return;
      const idx = notebooks.findIndex((item) => item.id === nb.id);
      if (idx >= 0) {
        notebooks[idx] = nb;
      } else {
        notebooks.unshift(nb);
      }
      if (activeNotebook && activeNotebook.id === nb.id) {
        activeNotebook = nb;
      }
    }

    function showQuickStatus(msg, isError = false) {
      const box = $("quick-status");
      box.textContent = msg || "";
      box.hidden = !msg;
      box.classList.toggle("inline-note-err", Boolean(isError));
    }

    function selectRecommendedSpec(gpu, shape) {
      if (!gpu) return;
      const select = $("spec");
      const targetGpu = String(gpu).toUpperCase();
      if (targetGpu === "AUTO") {
        if (Array.from(select.options).some((o) => o.value === "AUTO")) {
          select.value = "AUTO";
        }
        return;
      }
      const targetShape = shape ? String(shape).toUpperCase() : null;
      let fallbackVal = null;
      for (const opt of select.options) {
        if (opt.value === "AUTO" || String(opt.value || "").startsWith("REUSE:")) continue;
        try {
          const parsed = JSON.parse(opt.value);
          if (String(parsed.accelerator || "").toUpperCase() !== targetGpu) continue;
          if (!fallbackVal) fallbackVal = opt.value;
          if (!targetShape || String(parsed.shape || "").toUpperCase() === targetShape) {
            select.value = opt.value;
            return;
          }
        } catch {
          // Ignore unparseable spec option
        }
      }
      if (fallbackVal) select.value = fallbackVal;
    }

    function renderNotebookList() {
      const query = ($("nb-search").value || "").trim().toLowerCase();
      const filtered = notebooks.filter((nb) => {
        if (!query) return true;
        const haystack = [nb.title, nb.model, nb.kind, nb.description, nb.runner]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return haystack.includes(query);
      });

      const listEl = $("nb-list");
      const loc = getLocale();
      const activeId = activeNotebook ? activeNotebook.id : "";

      if (filtered.length === 0) {
        const emptyKey = JSON.stringify({ loc, empty: true, total: notebooks.length });
        if (emptyKey === renderedNbListKey) return;
        renderedNbListKey = emptyKey;
        const empty = makeEl("li", notebooks.length === 0 ? L("No Notebooks yet", "暂无 Notebook") : L("No matches", "无匹配项"), "nb-empty");
        listEl.replaceChildren(empty);
        return;
      }

      const rowModels = filtered.map((nb) => {
        const nbRt = getWarmRuntimeForNotebook(runtimeState, nb);
        const nbActiveJob = jobsList.find((j) => j.notebook_id === nb.id && isJobActive(j));
        const isPiActiveHere = isSessionBusy(nb.id);
        const isStarting = Boolean(!nbRt && (nbActiveJob || startingNotebookIds.has(nb.id)));
        const gpuShort = nbRt ? formatGpuShortLabel(nbRt.gpu, nbRt.spec) : "";
        const gpuFull = nbRt ? formatGpuLabel(nbRt.gpu, nbRt.spec) : "";
        const rtBusy = Boolean(nbRt && (nbRt.busy || nbRt.state === "busy" || nbActiveJob));
        return {
          nb,
          isActive: activeId === nb.id,
          isPiActiveHere,
          nbRt,
          gpuShort,
          gpuFull,
          rtBusy,
          isStarting,
          hasDrive: Boolean(!nbRt && !isStarting && !isPiActiveHere && nb.synced_to_drive_at),
        };
      });

      const listKey = JSON.stringify({
        loc,
        rows: rowModels.map((r) => [
          r.nb.id,
          r.nb.title || "",
          r.nb.kind || "",
          r.nb.runner || "",
          r.nb.recommended_gpu || "",
          r.nb.model || "",
          r.isActive ? 1 : 0,
          r.isPiActiveHere ? 1 : 0,
          r.nbRt ? `${r.gpuShort}:${r.rtBusy ? 1 : 0}` : "",
          r.isStarting ? 1 : 0,
          r.hasDrive ? 1 : 0,
        ]),
      });
      if (listKey === renderedNbListKey) {
        return;
      }
      renderedNbListKey = listKey;
      const prevScrollTop = typeof listEl.scrollTop === "number" ? listEl.scrollTop : 0;

      listEl.replaceChildren(
        ...rowModels.map(({ nb, isActive, isPiActiveHere, nbRt, gpuShort, gpuFull, rtBusy, isStarting, hasDrive }) => {
          const li = makeEl("li");
          const btn = makeEl("button", "", "nb-card");
          btn.type = "button";
          if (isActive) {
            btn.classList.add("is-active");
            btn.setAttribute("aria-current", "true");
          }

          const top = makeEl("div", "", "nb-card-top");
          const titleText = nb.title || L("Untitled Notebook", "未命名 Notebook");
          const titleEl = makeEl("span", titleText, "nb-card-title");
          titleEl.title = titleText;
          top.append(titleEl);

          const badgesWrap = makeEl("div", "", "nb-card-badges");
          if (isPiActiveHere) {
            badgesWrap.append(makeEl("span", L("Pi Running", "Pi 运行中"), "tag tag-busy"));
          }
          if (nbRt) {
            const badgeEl = makeEl(
              "span",
              rtBusy ? L(`${gpuShort} Running`, `${gpuShort} 运行中`) : L(`${gpuShort} Online`, `${gpuShort} 在线`),
              rtBusy ? "tag tag-busy" : "tag tag-live"
            );
            if (gpuFull) badgeEl.title = gpuFull;
            badgesWrap.append(badgeEl);
          } else if (isStarting) {
            badgesWrap.append(makeEl("span", L("Starting", "启动中"), "tag tag-busy"));
          } else if (hasDrive) {
            badgesWrap.append(makeEl("span", "Drive", "tag tag-drive"));
          }
          if (badgesWrap.children.length > 0) {
            top.append(badgesWrap);
          }

          const meta = makeEl("div", "", "nb-card-meta");
          meta.append(makeEl("span", getKindLabel(nb.kind), "tag"));
          const runnerGpu = [nb.runner || "auto", nb.recommended_gpu || null].filter(Boolean).join(" · ");
          meta.append(makeEl("span", runnerGpu));

          btn.append(top, meta);
          if (nb.model) {
            const modelEl = makeEl("div", nb.model, "nb-card-model");
            modelEl.title = nb.model;
            btn.append(modelEl);
          }

          btn.addEventListener("click", () => selectNotebook(nb.id, { fetchFresh: true }));
          li.append(btn);
          return li;
        })
      );
      if (prevScrollTop > 0) {
        listEl.scrollTop = prevScrollTop;
      }
    }

    let nbTitleEditingId = null;
    let nbTitleSaving = false;

    function exitInlineTitleEdit() {
      nbTitleEditingId = null;
      const titleEl = $("nb-title");
      const inputEl = $("nb-title-input");
      if (inputEl) {
        inputEl.hidden = true;
        inputEl.disabled = false;
      }
      if (titleEl) {
        titleEl.hidden = false;
      }
    }

    function beginInlineTitleEdit() {
      if (!activeNotebook?.id || nbTitleSaving) return;
      const titleEl = $("nb-title");
      const inputEl = $("nb-title-input");
      if (!titleEl || !inputEl) return;
      nbTitleEditingId = activeNotebook.id;
      inputEl.value = activeNotebook.title || "";
      inputEl.placeholder = L("Notebook title", "输入任务标题");
      inputEl.setAttribute("aria-label", L("Edit Notebook title", "编辑任务标题"));
      titleEl.hidden = true;
      inputEl.hidden = false;
      if (typeof inputEl.focus === "function") inputEl.focus();
      if (typeof inputEl.select === "function") inputEl.select();
    }

    async function commitInlineTitleEdit() {
      const targetId = nbTitleEditingId;
      const inputEl = $("nb-title-input");
      if (!targetId || nbTitleSaving || !inputEl || inputEl.hidden) return;
      const currentNb =
        (activeNotebook?.id === targetId ? activeNotebook : notebooks.find((n) => n.id === targetId)) || null;
      const prevTitle = String(currentNb?.title || "").trim();
      const nextTitle = String(inputEl.value || "").trim();
      if (!currentNb || !nextTitle || nextTitle === prevTitle) {
        exitInlineTitleEdit();
        return;
      }
      if (nextTitle.length > 200) {
        notice(L("Title must be 1 to 200 characters", "标题须为 1 到 200 字符的非空文本"), true);
        if (typeof inputEl.focus === "function") inputEl.focus();
        return;
      }
      nbTitleSaving = true;
      inputEl.disabled = true;
      try {
        const res = await api(`notebooks/${encodeURIComponent(targetId)}`, "PUT", { title: nextTitle });
        const updated = res?.notebook || { ...currentNb, title: nextTitle };
        upsertNotebook(updated);
        if (activeNotebook?.id === targetId) {
          activeNotebook = updated;
          if ($("edit-title")) $("edit-title").value = updated.title || "";
        }
        if (res?.drive_sync) {
          renderDriveSyncStatus(res.drive_sync);
        }
        exitInlineTitleEdit();
        renderActiveNotebookHeader();
        renderNotebookList();
        notice(L("Title updated", "标题已更新"));
      } catch (err) {
        exitInlineTitleEdit();
        renderActiveNotebookHeader();
        notice(L(`Failed to update title: ${formatError(err)}`, `修改标题失败：${formatError(err)}`), true);
      } finally {
        nbTitleSaving = false;
      }
    }

    function renderActiveNotebookHeader() {
      if (!activeNotebook) {
        exitInlineTitleEdit();
        $("workbench-empty").hidden = false;
        $("workbench-active").hidden = true;
        return;
      }
      $("workbench-empty").hidden = true;
      $("workbench-active").hidden = false;
      if (nbTitleEditingId && nbTitleEditingId !== activeNotebook.id) {
        exitInlineTitleEdit();
      }
      const titleEl = $("nb-title");
      const titleText = activeNotebook.title || L("Untitled Notebook", "未命名 Notebook");
      titleEl.textContent = titleText;
      const editHint = L("Click to rename", "点击直接编辑标题");
      titleEl.title = editHint;
      titleEl.setAttribute("aria-label", `${titleText} (${editHint})`);
      if (nbTitleEditingId === activeNotebook.id && $("nb-title-input")) {
        titleEl.hidden = true;
        $("nb-title-input").hidden = false;
      } else {
        titleEl.hidden = false;
        if ($("nb-title-input")) $("nb-title-input").hidden = true;
      }

      const descEl = $("nb-desc");
      if (activeNotebook.description) {
        descEl.textContent = activeNotebook.description;
        descEl.hidden = false;
      } else {
        descEl.textContent = "";
        descEl.hidden = true;
      }

      const badges = [];
      badges.push(makeEl("span", getKindLabel(activeNotebook.kind), "tag"));
      if (activeNotebook.runner) badges.push(makeEl("span", activeNotebook.runner, "tag"));
      if (activeNotebook.model) badges.push(makeEl("span", activeNotebook.model, "tag mono"));
      const minVram = getNotebookMinVramGb(activeNotebook);
      if (minVram > 0) badges.push(makeEl("span", L(`VRAM ≥ ${minVram}GB`, `显存 ≥ ${minVram}GB`), "tag"));
      if (activeNotebook.synced_to_drive_at) badges.push(makeEl("span", "Drive", "tag tag-drive"));
      $("nb-badges").replaceChildren(...badges);

      const exportEl = $("btn-export-ipynb");
      if (SAFE_SLUG_RE.test(String(activeNotebook.id || ""))) {
        exportEl.href = `/api/notebooks/${encodeURIComponent(activeNotebook.id)}/export.ipynb`;
        const safeFileBase = String(activeNotebook.title || "")
          .trim()
          .replace(/[\\/:*?"<>|\x00-\x1f]+/g, "-")
          .replace(/\s+/g, "-")
          .replace(/^[.\s-]+|[.\s-]+$/g, "")
          .slice(0, 80);
        exportEl.download = `${safeFileBase || activeNotebook.id}.ipynb`;
        exportEl.title = L(
          "Export shareable .ipynb (includes full Colab Studio UI, preview, scripts & GPU config — no private chat or keys)",
          "导出可分享的 .ipynb（内置完整 Colab Studio 界面、交互预览、脚本与 GPU 配置，不含个人密钥与对话记录）"
        );
      } else {
        exportEl.removeAttribute("href");
      }
    }

    async function copyText(text, label) {
      try {
        if (!navigator?.clipboard?.writeText) {
          throw new Error(L("Clipboard is not supported in this browser", "当前浏览器不支持剪贴板"));
        }
        await navigator.clipboard.writeText(text);
        notice(L(`Copied ${label}`, `已复制 ${label}`));
      } catch (err) {
        notice(L(`Copy failed: ${formatError(err)}`, `复制失败：${formatError(err)}`), true);
      }
    }

    function createCopyButton(label, getText) {
      const btn = makeEl("button", label, "quiet small");
      btn.type = "button";
      btn.addEventListener("click", () => copyText(getText(), label));
      return btn;
    }

    function isAutoGpuSelected() {
      return $("spec").value === "AUTO";
    }

    function getCurrentSpec() {
      const raw = $("spec").value;
      if (!raw || raw === "AUTO") return null;
      if (raw.startsWith("REUSE:")) {
        return getSelectedReuseRuntime()?.spec || null;
      }
      try {
        return JSON.parse(raw);
      } catch {
        return null;
      }
    }

    function collectRawFieldValues() {
      const rawValues = {};
      for (const [key, meta] of fieldControls.entries()) {
        const el = meta.el;
        if (meta.type === "checkbox" || meta.type === "boolean") {
          rawValues[key] = Boolean(el.checked);
        } else {
          rawValues[key] = el.value;
        }
      }
      return rawValues;
    }

    function collectLoadParamValues(notebook, rawValues = {}) {
      const fields = getEffectiveInputFields(notebook);
      const values = {};
      for (const field of fields) {
        if (field.target !== "load_parameters") continue;
        const key = field.key;
        const type = String(field.type || "text").toLowerCase();
        if (FILE_FIELD_TYPES.has(type)) continue;
        if (type === "checkbox" || type === "boolean") {
          values[key] = Boolean(
            Object.prototype.hasOwnProperty.call(rawValues, key) ? rawValues[key] : field.default
          );
          continue;
        }
        const rawVal = Object.prototype.hasOwnProperty.call(rawValues, key) ? rawValues[key] : field.default;
        if (type === "number" || type === "slider" || type === "range" || type === "seed") {
          const str = rawVal === undefined || rawVal === null ? "" : String(rawVal).trim();
          if (!str) continue;
          const num = Number(str);
          if (Number.isFinite(num)) values[key] = num;
          continue;
        }
        const str = rawVal === undefined || rawVal === null ? "" : String(rawVal);
        if (str !== "") values[key] = str;
      }
      return values;
    }

    function getAllAttachedFiles() {
      const all = [];
      for (const list of Object.values(filesByField)) {
        if (Array.isArray(list)) all.push(...list);
      }
      return all;
    }

    function updateApiDrawer() {
      const svcEl = $("nb-service-api");
      const curlLabel = $("snippet-curl-label");
      const pyLabel = $("snippet-python-label");
      if (!activeNotebook) {
        $("snippet-curl").textContent = "";
        $("snippet-python").textContent = "";
        $("nb-api-example").hidden = true;
        if (svcEl) {
          svcEl.replaceChildren();
          svcEl.hidden = true;
        }
        return;
      }

      const matchedWarm = getWarmRuntimeForNotebook(runtimeState, activeNotebook);
      const svcInfo = detectNotebookServiceInfo(
        activeNotebook,
        matchedWarm,
        location.origin,
        healthKeyFile,
        healthAuthEnabled
      );
      const customExample = activeNotebook.api_example;
      const customExampleText = customExample
        ? typeof customExample === "string"
          ? customExample.trim()
          : Object.keys(customExample).length > 0
            ? JSON.stringify(customExample, null, 2)
            : ""
        : "";

      if (svcEl) {
        if (svcInfo.declaresService) {
          const card = document.createElement("div");
          card.className = "service-api-card";
          const head = makeEl("div", "", "snippet-head");
          head.append(
            makeEl("strong", L("Direct Service API (127.0.0.1 · Non-blocking)", "直连服务 API（本机 127.0.0.1 · 非阻塞）")),
            makeEl(
              "span",
              svcInfo.live
                ? svcInfo.servicePort
                  ? L(`Live · VM :${svcInfo.servicePort}`, `已就绪 · VM :${svcInfo.servicePort}`)
                  : L("Live", "已就绪")
                : L("Available after Start Service", "启动服务后可用"),
              svcInfo.live ? "pill pill-ok" : "pill pill-muted"
            )
          );
          card.append(head);

          const baseRow = makeEl("div", "", "service-url-row");
          baseRow.append(
            makeEl("span", L("Service Base URL", "服务根地址"), "service-url-label"),
            makeEl("code", svcInfo.serviceBaseUrl, "service-url-code"),
            createCopyButton(L("Copy", "复制"), () => svcInfo.serviceBaseUrl)
          );
          card.append(baseRow);

          if (svcInfo.isOpenAi) {
            const oaiRow = makeEl("div", "", "service-url-row");
            oaiRow.append(
              makeEl("span", L("OpenAI Base URL", "OpenAI 根地址"), "service-url-label"),
              makeEl("code", svcInfo.openaiBaseUrl, "service-url-code"),
              createCopyButton(L("Copy", "复制"), () => svcInfo.openaiBaseUrl)
            );
            card.append(oaiRow);
          }

          card.append(
            makeEl(
              "p",
              L(
                `Append any internal VM HTTP route directly (GET/POST/PUT/PATCH/DELETE, SSE streaming, uploads, binary, concurrent — creates 0 Run History jobs). Auth: Authorization: Bearer $(tr -d '\\n' < '${svcInfo.keyPath}').`,
                `直接拼接 VM 内部任意 HTTP 路径即可调用（支持 GET/POST/PUT/PATCH/DELETE、SSE 流式、文件上传、二进制返回与并发，不产生运行记录）。鉴权请求头：Authorization: Bearer $(tr -d '\\n' < '${svcInfo.keyPath}')。`
              ),
              "service-api-hint"
            )
          );

          const exampleAlreadyUsesService = /\/api\/notebooks\/[^/\s'"]+\/service\b/i.test(customExampleText);
          if (!exampleAlreadyUsesService && svcInfo.directCurl) {
            const curlHead = makeEl("div", "", "snippet-head");
            curlHead.append(
              makeEl("strong", L("Direct Service curl", "直连服务 curl")),
              createCopyButton(L("Copy", "复制"), () => svcInfo.directCurl)
            );
            card.append(curlHead, makeEl("pre", svcInfo.directCurl));
          }
          svcEl.replaceChildren(card);
          svcEl.hidden = false;
        } else {
          svcEl.replaceChildren();
          svcEl.hidden = true;
        }
      }

      if (curlLabel) {
        curlLabel.textContent = svcInfo.declaresService
          ? L("curl (/run · Task History)", "curl（/run · 创建运行记录）")
          : "curl";
      }
      if (pyLabel) {
        pyLabel.textContent = svcInfo.declaresService
          ? L("Python (/run · Task History)", "Python（/run · 创建运行记录）")
          : "Python";
      }

      const kaRaw = $("keep-alive").value;
      let samplePayload;
      try {
        samplePayload = buildNotebookRunPayload(activeNotebook, {
          rawValues: collectRawFieldValues(),
          filesByField,
          spec: getCurrentSpec(),
          keepAliveSeconds: kaRaw === "" ? 1800 : Number(kaRaw),
          useDriveCache: $("use-drive-cache").checked,
          driveCacheDir: $("drive-cache-dir").value.trim() || DEFAULT_DRIVE_CACHE_DIR,
          async: false,
        });
      } catch {
        samplePayload = {
          values: collectRawFieldValues(),
          files: [],
          spec: getCurrentSpec() || undefined,
          keep_alive_seconds: kaRaw === "" ? 1800 : Number(kaRaw),
          use_drive_cache: $("use-drive-cache").checked,
          drive_cache_dir: $("drive-cache-dir").value.trim() || DEFAULT_DRIVE_CACHE_DIR,
          async: false,
        };
      }

      const { curl, python } = generateNotebookApiSnippets(
        activeNotebook,
        samplePayload,
        location.origin,
        healthKeyFile,
        healthAuthEnabled
      );
      $("snippet-curl").textContent = curl;
      $("snippet-python").textContent = python;

      const exampleEl = $("nb-api-example");
      if (customExampleText) {
        const head = makeEl("div", "", "snippet-head");
        head.append(
          makeEl(
            "strong",
            svcInfo.declaresService
              ? L("Service API Examples (Notebook)", "服务 API 示例（Notebook 定义）")
              : L("Notebook Example", "Notebook 示例")
          ),
          createCopyButton(L("Copy", "复制"), () => customExampleText)
        );
        exampleEl.replaceChildren(head, makeEl("pre", customExampleText));
        exampleEl.hidden = false;
      } else {
        exampleEl.replaceChildren();
        exampleEl.hidden = true;
      }
    }

    function syncScriptDrawer(nb) {
      if (!nb) return;
      $("edit-title").value = nb.title || "";
      $("edit-kind").value = KIND_LABELS[nb.kind] ? nb.kind : "custom";
      $("edit-model").value = nb.model || "";
      $("edit-runner").value = nb.runner || "auto";
      $("edit-recommended-gpu").value = nb.recommended_gpu || "";
      if ($("edit-min-vram")) {
        $("edit-min-vram").value = nb.min_vram_gb ? String(nb.min_vram_gb) : "";
      }
      $("edit-extra-packages").value = Array.isArray(nb.extra_packages)
        ? nb.extra_packages.join(" ")
        : String(nb.extra_packages || "");
      $("edit-trust-remote-code").checked = Boolean(nb.trust_remote_code);
      $("edit-load-code").value = nb.load_code || "";
      $("edit-run-code").value = nb.run_code || "";
      if ($("edit-preview-html")) {
        $("edit-preview-html").value = (nb.ui_schema && typeof nb.ui_schema.preview_html === "string")
          ? nb.ui_schema.preview_html
          : "";
      }
    }

    function renderFileSlotList(fieldKey, listEl, onChange = null) {
      const items = Array.isArray(filesByField[fieldKey]) ? filesByField[fieldKey] : [];
      listEl.replaceChildren(
        ...items.map((item) => {
          const li = makeEl("li", "", "file-slot-item");
          const left = makeEl("div", "", "file-slot-left");
          if (item.mime && item.mime.startsWith("image/") && item.base64) {
            const thumb = document.createElement("img");
            thumb.src = `data:${item.mime};base64,${item.base64}`;
            thumb.alt = item.name;
            thumb.className = "file-thumb";
            left.append(thumb);
          }
          left.append(makeEl("span", `${item.name} · ${formatBytes(item.size)}`, "file-slot-meta"));
          const removeBtn = makeEl("button", L("Remove", "移除"), "quiet small");
          removeBtn.type = "button";
          removeBtn.addEventListener("click", () => {
            filesByField[fieldKey] = (filesByField[fieldKey] || []).filter((f) => f.id !== item.id);
            renderFileSlotList(fieldKey, listEl, onChange);
            if (typeof onChange === "function") onChange();
            updateApiDrawer();
          });
          li.append(left, removeBtn);
          return li;
        })
      );
      listEl.hidden = items.length === 0;
    }

    function renderDynamicInputs(nb, { preserveValues = false } = {}) {
      const prevValues = preserveValues ? collectRawFieldValues() : {};
      const prevRandomize = {};
      if (preserveValues) {
        for (const [key, meta] of fieldControls.entries()) {
          if (meta.isSeed && meta.randomCb) {
            prevRandomize[key] = Boolean(meta.randomCb.checked);
          }
        }
      }
      const prevFiles = preserveValues ? { ...filesByField } : {};
      const prevActiveFileKey = preserveValues ? lastActiveFileFieldKey : null;
      fieldControls = new Map();
      filesByField = {};
      fileFieldsMeta = [];
      lastActiveFileFieldKey = null;

      const notesEl = $("schema-notes");
      const notesText = nb?.ui_schema?.notes;
      if (typeof notesText === "string" && notesText.trim()) {
        notesEl.textContent = notesText.trim();
        notesEl.hidden = false;
      } else {
        notesEl.textContent = "";
        notesEl.hidden = true;
      }

      const container = $("dynamic-inputs");
      if (!nb) {
        container.replaceChildren();
        return;
      }

      const fields = getEffectiveInputFields(nb);
      const nodes = [];
      const onFieldChanged = (field) => {
        updateApiDrawer();
        if (field?.target === "load_parameters" && activeNotebook?.id) {
          dirtyLoadParamNotebookIds.add(activeNotebook.id);
          renderServiceStatus();
        }
      };

      for (const field of fields) {
        const key = field.key;
        const type = String(field.type || "text").toLowerCase();
        const labelText = field.label || key;
        const inputId = `dyn-${key}`;
        const wrap = makeEl("div", "", "dyn-field");

        if (type === "checkbox" || type === "boolean") {
          const lbl = makeEl("label", "", "check-inline");
          const cb = document.createElement("input");
          cb.type = "checkbox";
          cb.id = inputId;
          cb.checked = Object.prototype.hasOwnProperty.call(prevValues, key)
            ? Boolean(prevValues[key])
            : Boolean(field.default);
          cb.addEventListener("change", () => onFieldChanged(field));
          lbl.append(cb, makeEl("span", labelText));
          wrap.append(lbl);
          fieldControls.set(key, { type, target: field.target || "parameters", el: cb });
          nodes.push(wrap);
          continue;
        }

        const lbl = makeEl("label", labelText);
        lbl.htmlFor = inputId;
        wrap.append(lbl);

        if (FILE_FIELD_TYPES.has(type)) {
          filesByField[key] = Array.isArray(prevFiles[key]) ? prevFiles[key] : [];
          const acceptSpec = field.accept || FILE_ACCEPT_MAP[type] || "*/*";
          wrap.dataset.fileFieldKey = key;
          const fileInput = document.createElement("input");
          fileInput.type = "file";
          fileInput.id = inputId;
          fileInput.className = "file-input-hidden";
          fileInput.accept = acceptSpec;
          if (field.multiple) fileInput.multiple = true;
          const pickerRow = makeEl("div", "", "file-picker-row file-drop-zone");
          pickerRow.setAttribute("tabindex", "0");
          pickerRow.dataset.fileFieldKey = key;
          const pickBtn = makeEl("button", L("Choose File", "选择文件"), "quiet small");
          pickBtn.type = "button";
          const pasteBtn = makeEl("button", L("Paste", "粘贴"), "quiet small file-paste-btn");
          pasteBtn.type = "button";
          pasteBtn.title = L(
            "Paste image or file from clipboard (or press Ctrl/Cmd+V)",
            "从剪贴板粘贴图片或文件（也可直接按 Ctrl/Cmd+V）"
          );
          const pickHint = makeEl("span", "", "file-picker-hint");
          const syncHint = () => {
            const cnt = (filesByField[key] || []).length;
            pickHint.textContent =
              cnt === 0
                ? L("Paste (Ctrl/Cmd+V), drop, or choose file", "支持粘贴 (Ctrl/Cmd+V)、拖拽或选择文件")
                : cnt === 1
                  ? filesByField[key][0].name
                  : L(`${cnt} files selected`, `已选 ${cnt} 个文件`);
          };
          const listEl = makeEl("ul", "", "file-slot-list");
          listEl.hidden = filesByField[key].length === 0;

          const attachFiles = async (incoming, { source = "pick" } = {}) => {
            const rawList = Array.from(incoming || []).filter(Boolean);
            if (rawList.length === 0) return false;
            const filtered =
              source === "pick"
                ? rawList
                : rawList.filter((f) => fileMatchesAccept(f, acceptSpec, type));
            if (filtered.length === 0) {
              notice(
                L(
                  `${labelText} expects ${acceptSpec} files`,
                  `「${labelText}」需要 ${acceptSpec} 类型的文件`
                ),
                true
              );
              return false;
            }
            const picked = field.multiple ? filtered : [filtered[0]];
            try {
              const otherFiles = getAllAttachedFiles().filter(
                (f) => field.multiple || f.fieldKey !== key
              );
              validateAttachmentBounds(otherFiles, picked);
              const nextList = field.multiple ? [...(filesByField[key] || [])] : [];
              const existingNames = new Set([
                ...otherFiles.map((item) => item.name),
                ...nextList.map((item) => item.name),
              ]);
              const addedNames = [];
              for (const file of picked) {
                const buf = new Uint8Array(await file.arrayBuffer());
                const { name, mime } = normalizeIncomingFileName(file, existingNames, type);
                addedNames.push(name);
                nextList.push({
                  id: ++fileSeq,
                  fieldKey: key,
                  name,
                  mime,
                  size: Number(file.size || buf.length),
                  base64: bytesToBase64(buf),
                });
              }
              filesByField[key] = nextList;
              lastActiveFileFieldKey = key;
              renderFileSlotList(key, listEl, syncHint);
              syncHint();
              updateApiDrawer();
              if (source === "paste") {
                notice(
                  addedNames.length === 1
                    ? L(`Pasted ${addedNames[0]} into ${labelText}`, `已粘贴 ${addedNames[0]} 到「${labelText}」`)
                    : L(
                        `Pasted ${addedNames.length} files into ${labelText}`,
                        `已粘贴 ${addedNames.length} 个文件到「${labelText}」`
                      )
                );
              } else if (source === "drop") {
                notice(
                  addedNames.length === 1
                    ? L(`Added ${addedNames[0]} to ${labelText}`, `已拖入 ${addedNames[0]} 到「${labelText}」`)
                    : L(
                        `Added ${addedNames.length} files to ${labelText}`,
                        `已拖入 ${addedNames.length} 个文件到「${labelText}」`
                      )
                );
              }
              return true;
            } catch (err) {
              notice(formatError(err), true);
              return false;
            }
          };

          pickBtn.addEventListener("click", () => {
            lastActiveFileFieldKey = key;
            fileInput.click();
          });

          pasteBtn.addEventListener("click", async () => {
            lastActiveFileFieldKey = key;
            if (typeof pickerRow.focus === "function") pickerRow.focus();
            try {
              const res = await readFilesFromClipboardApi();
              if (!res.supported) {
                notice(
                  L(
                    `Press Ctrl/Cmd+V to paste directly into ${labelText}`,
                    `请直接按 Ctrl/Cmd+V 粘贴到「${labelText}」`
                  )
                );
                return;
              }
              if (res.files.length === 0) {
                notice(
                  L(
                    `No image in clipboard — press Ctrl/Cmd+V to paste a copied file into ${labelText}`,
                    `剪贴板中未检测到图片；如已复制本地文件，请直接按 Ctrl/Cmd+V 粘贴到「${labelText}」`
                  )
                );
                return;
              }
              await attachFiles(res.files, { source: "paste" });
            } catch {
              notice(
                L(
                  `Clipboard read unavailable — press Ctrl/Cmd+V to paste into ${labelText}`,
                  `无法直接读取剪贴板，请直接按 Ctrl/Cmd+V 粘贴到「${labelText}」`
                )
              );
            }
          });

          pickerRow.addEventListener("focus", () => {
            lastActiveFileFieldKey = key;
          });
          pickerRow.addEventListener("click", () => {
            lastActiveFileFieldKey = key;
          });

          const onFieldPaste = async (e) => {
            if (e.defaultPrevented) return;
            const pasted = extractFilesFromClipboard(e.clipboardData);
            if (pasted.length === 0) return;
            e.preventDefault();
            if (typeof e.stopPropagation === "function") e.stopPropagation();
            await attachFiles(pasted, { source: "paste" });
          };
          pickerRow.addEventListener("paste", onFieldPaste);
          wrap.addEventListener("paste", onFieldPaste);

          wrap.addEventListener("dragover", (e) => {
            const types = Array.from(e.dataTransfer?.types || []);
            if (types.length > 0 && !types.includes("Files")) return;
            e.preventDefault();
            if (typeof e.stopPropagation === "function") e.stopPropagation();
            pickerRow.classList.add("drop-active");
          });
          wrap.addEventListener("dragleave", () => {
            pickerRow.classList.remove("drop-active");
          });
          wrap.addEventListener("drop", async (e) => {
            const dropped = extractFilesFromClipboard(e.dataTransfer);
            pickerRow.classList.remove("drop-active");
            if (dropped.length === 0) return;
            e.preventDefault();
            if (typeof e.stopPropagation === "function") e.stopPropagation();
            await attachFiles(dropped, { source: "drop" });
          });

          fileInput.addEventListener("change", async (e) => {
            const picked = Array.from(e.target.files || []);
            if (picked.length === 0) return;
            try {
              await attachFiles(picked, { source: "pick" });
            } finally {
              fileInput.value = "";
            }
          });

          pickerRow.append(pickBtn, pasteBtn, pickHint, fileInput);
          renderFileSlotList(key, listEl, syncHint);
          syncHint();
          wrap.append(pickerRow, listEl);
          fileFieldsMeta.push({
            key,
            type,
            label: labelText,
            accept: acceptSpec,
            multiple: Boolean(field.multiple),
            pickerRow,
            wrap,
            attachFiles,
          });
          if (prevActiveFileKey && prevActiveFileKey === key) {
            lastActiveFileFieldKey = key;
          }
          nodes.push(wrap);
          continue;
        }

        const initialVal = Object.prototype.hasOwnProperty.call(prevValues, key)
          ? prevValues[key]
          : field.default ?? "";

        if (type === "textarea") {
          const ta = document.createElement("textarea");
          ta.id = inputId;
          ta.rows = Number(field.rows || 3);
          if (field.placeholder) ta.placeholder = field.placeholder;
          if (field.required) ta.required = true;
          ta.value = String(initialVal ?? "");
          ta.addEventListener("input", () => onFieldChanged(field));
          wrap.append(ta);
          fieldControls.set(key, { type, target: field.target || "parameters", el: ta });
        } else if (type === "select") {
          const sel = document.createElement("select");
          sel.id = inputId;
          const opts = Array.isArray(field.options) ? field.options : [];
          for (const opt of opts) {
            if (opt && typeof opt === "object") {
              sel.add(new OptionCtor(String(opt.label ?? opt.value ?? ""), String(opt.value ?? "")));
            } else {
              sel.add(new OptionCtor(String(opt), String(opt)));
            }
          }
          if (initialVal !== "" && initialVal !== undefined) {
            sel.value = String(initialVal);
          }
          sel.addEventListener("change", () => onFieldChanged(field));
          wrap.append(sel);
          fieldControls.set(key, { type, target: field.target || "parameters", el: sel });
        } else if (type === "slider" || type === "range") {
          const row = makeEl("div", "", "slider-row");
          const inp = document.createElement("input");
          inp.type = "range";
          inp.id = inputId;
          if (field.min !== undefined) inp.min = String(field.min);
          if (field.max !== undefined) inp.max = String(field.max);
          if (field.step !== undefined) inp.step = String(field.step);
          const startVal = initialVal !== "" ? String(initialVal) : String(field.min ?? 0);
          inp.value = startVal;
          const readout = makeEl("span", startVal, "slider-val");
          inp.addEventListener("input", () => {
            readout.textContent = inp.value;
            onFieldChanged(field);
          });
          row.append(inp, readout);
          wrap.append(row);
          fieldControls.set(key, { type, target: field.target || "parameters", el: inp });
        } else if (isSeedField(field)) {
          const row = makeEl("div", "", "seed-input-row");
          const inp = document.createElement("input");
          inp.type = "number";
          inp.id = inputId;
          inp.step = String(field.step ?? 1);
          if (field.min !== undefined) inp.min = String(field.min);
          if (field.max !== undefined) inp.max = String(field.max);
          inp.placeholder = field.placeholder || L("Random each submit", "每次提交随机");
          if (field.required) inp.required = true;
          const numericInit =
            initialVal !== "" && initialVal !== null && initialVal !== undefined ? Number(initialVal) : NaN;
          inp.value = Number.isFinite(numericInit) && numericInit >= 0 ? String(numericInit) : "";

          const randLabel = makeEl("label", "", "check-inline seed-random-check");
          const randCb = document.createElement("input");
          randCb.type = "checkbox";
          randCb.className = "seed-random-toggle";
          randCb.checked = Object.prototype.hasOwnProperty.call(prevRandomize, key)
            ? prevRandomize[key]
            : field.randomize !== false;
          randLabel.append(randCb, makeEl("span", L("Random", "每次随机")));

          const rollBtn = makeEl("button", L("Roll", "随机"), "quiet small seed-roll-btn");
          rollBtn.type = "button";
          rollBtn.addEventListener("click", () => {
            inp.value = String(rollRandomSeed(env.crypto));
            onFieldChanged(field);
          });

          inp.addEventListener("input", () => {
            const v = inp.value.trim();
            if (v !== "" && v !== "-1") {
              randCb.checked = false;
            }
            onFieldChanged(field);
          });
          randCb.addEventListener("change", () => onFieldChanged(field));

          row.append(inp, randLabel, rollBtn);
          wrap.append(row);
          fieldControls.set(key, { type: "seed", target: field.target || "parameters", el: inp, isSeed: true, randomCb: randCb });
        } else {
          const inp = document.createElement("input");
          inp.type = type === "number" ? "number" : "text";
          inp.id = inputId;
          if (field.min !== undefined) inp.min = String(field.min);
          if (field.max !== undefined) inp.max = String(field.max);
          if (field.step !== undefined) inp.step = String(field.step);
          if (field.placeholder) inp.placeholder = field.placeholder;
          if (field.required) inp.required = true;
          inp.value = String(initialVal ?? "");
          inp.addEventListener("input", () => onFieldChanged(field));
          wrap.append(inp);
          fieldControls.set(key, { type, target: field.target || "parameters", el: inp });
        }

        nodes.push(wrap);
      }

      container.replaceChildren(...nodes);
      container.hidden = nodes.length === 0;
      updateApiDrawer();
    }

    function getJobsForActiveNotebook() {
      if (!activeNotebook?.id) return [];
      return jobsList.filter((j) => j.notebook_id === activeNotebook.id);
    }

    function isJobActive(job) {
      return Boolean(job && (["queued", "running", "cancelling"].includes(job.status) || job.interacting));
    }

    function getDisplayedJob() {
      const nbJobs = getJobsForActiveNotebook();
      if (selectedJobId) {
        const direct = jobsList.find((j) => j.id === selectedJobId);
        if (direct && (!activeNotebook?.id || !direct.notebook_id || direct.notebook_id === activeNotebook.id)) {
          return direct;
        }
      }
      return nbJobs[0] || null;
    }

    function hideGlobalServicePopup() {
      const popup = $("global-service-popup");
      if (popup) popup.hidden = true;
      globalPopupNotebookId = null;
    }

    function showGlobalServicePopup(job, { title, subtitle, bodyText, awayFromWindow = false } = {}) {
      const popup = $("global-service-popup");
      if (popup) {
        globalPopupNotebookId = job?.notebook_id || null;
        $("global-popup-title").textContent = title || L("Service Update", "服务状态更新");
        $("global-popup-body").textContent = bodyText || "";
        $("btn-global-popup-open").hidden = !globalPopupNotebookId;
        popup.hidden = false;
      }

      if (awayFromWindow) {
        api("notify/desktop", "POST", {
          title: "Colab Studio",
          subtitle: subtitle || title || L("Service Update", "服务状态更新"),
          message: bodyText || "",
        }).catch(() => {});

        const NotifCtor = window.Notification || globalThis.Notification;
        if (typeof NotifCtor === "function" && NotifCtor.permission === "granted") {
          try {
            const n = new NotifCtor(`Colab Studio · ${title || L("Service Update", "服务状态更新")}`, { body: bodyText || "" });
            if (n) {
              n.onclick = () => {
                if (typeof window.focus === "function") window.focus();
                if (globalPopupNotebookId && activeNotebook?.id !== globalPopupNotebookId) {
                  selectNotebook(globalPopupNotebookId, { fetchFresh: true });
                }
                hideGlobalServicePopup();
              };
            }
          } catch {
            // Ignore browser Notification constructor errors
          }
        }
      }
    }

    function showGlobalServiceReadyPopup(job, { awayFromWindow = false } = {}) {
      const nb = job?.notebook_id ? notebooks.find((n) => n.id === job.notebook_id) : null;
      const nbTitle = nb?.title || job?.model_label || job?.model || L("Current Service", "当前服务");
      const gpuLabel = formatGpuLabel(job?.gpu, job?.spec);
      const bodyText = L(
        `${nbTitle} is ready on ${gpuLabel} for testing.`,
        `${nbTitle} 已在 ${gpuLabel} 上加载就绪，可以进行测试了。`
      );
      showGlobalServicePopup(job, {
        title: L("Service Ready", "服务启动完成"),
        subtitle: L("Service ready for testing", "服务启动完成，可以进行测试了"),
        bodyText,
        awayFromWindow,
      });
    }

    function observeJobStatus(job) {
      if (!job || !job.id) return;
      const prevStatus = knownJobStatuses.get(job.id);
      knownJobStatuses.set(job.id, job.status);
      const hasFocus = typeof document.hasFocus === "function" ? document.hasFocus() : true;
      const awayFromWindow = Boolean(document.hidden) || !hasFocus;
      const awayFromNotebook = Boolean(job.notebook_id && activeNotebook?.id !== job.notebook_id);

      if (
        ["queued", "running"].includes(job.status) &&
        job.drive_auth_url &&
        !notifiedDriveAuthJobs.has(job.id)
      ) {
        notifiedDriveAuthJobs.add(job.id);
        if (awayFromWindow || awayFromNotebook) {
          const nb = job?.notebook_id ? notebooks.find((n) => n.id === job.notebook_id) : null;
          const nbTitle = nb?.title || job?.model_label || job?.model || L("Current Service", "当前服务");
          showGlobalServicePopup(job, {
            title: L("Google Drive Auth Required", "需要 Google Drive 授权"),
            subtitle: L(`${nbTitle} needs Drive authorization`, `${nbTitle} 需要 Drive 授权`),
            bodyText: L(
              `${nbTitle} allocated a GPU. Return to authorize Google Drive mounting.`,
              `${nbTitle} 已分配到 GPU，请返回页面完成 Google Drive 授权以继续挂载。`
            ),
            awayFromWindow,
          });
        }
      }

      const wasActive = ["queued", "running", "cancelling"].includes(prevStatus);
      if (wasActive && job.load_only && !notifiedReadyJobs.has(job.id)) {
        if (job.status === "succeeded") {
          notifiedReadyJobs.add(job.id);
          if (awayFromWindow || awayFromNotebook) {
            showGlobalServiceReadyPopup(job, { awayFromWindow });
          } else {
            notice(L("Service ready for testing", "服务启动完成，可以进行测试了"));
          }
        } else if (job.status === "failed") {
          notifiedReadyJobs.add(job.id);
          const nb = job?.notebook_id ? notebooks.find((n) => n.id === job.notebook_id) : null;
          const nbTitle = nb?.title || job?.model_label || job?.model || L("Current Service", "当前服务");
          const errSummary = String(job.error || L("Startup failed", "启动失败")).slice(0, 140);
          if (awayFromWindow || awayFromNotebook) {
            showGlobalServicePopup(job, {
              title: L("Service Start Failed", "服务启动失败"),
              subtitle: L(`${nbTitle} failed to start`, `${nbTitle} 启动失败`),
              bodyText: L(`${nbTitle} failed to start: ${errSummary}`, `${nbTitle} 启动失败：${errSummary}`),
              awayFromWindow,
            });
          } else {
            notice(L(`Service start failed: ${errSummary}`, `服务启动失败：${errSummary}`), true);
          }
        }
      }

      if (
        !job.load_only &&
        ["succeeded", "failed"].includes(job.status) &&
        userInitiatedRunJobIds.has(job.id) &&
        !autoDiagnosedJobIds.has(job.id)
      ) {
        Promise.resolve().then(() => maybeAutoDiagnoseRunJob(job));
      }
    }

    function upsertJob(job) {
      if (!job || !job.id) return;
      observeJobStatus(job);
      const idx = jobsList.findIndex((item) => item.id === job.id);
      if (idx >= 0) {
        jobsList[idx] = job;
      } else {
        jobsList.unshift(job);
      }
    }

    function renderDriveAuthBanner(code, detail, liveUrl = null, { onRefresh = null } = {}) {
      const candidateUrl = liveUrl || (code === "drive_auth_required" ? detail?.auth_url : null);
      if (!candidateUrl && code !== "drive_auth_required") return null;
      const safeUrl = validateGoogleAuthUrl(candidateUrl);
      const banner = makeEl("div", "", "banner banner-warn drive-auth-banner");
      if (safeUrl) {
        const msg = liveUrl
          ? L(
              "Complete Google Drive authorization in your browser; the current job will resume automatically",
              "请在浏览器完成 Google Drive 授权，完成后当前任务将自动继续"
            )
          : L(
              "Google Drive authorization timed out or was incomplete. Request a new link to continue mounting.",
              "Google Drive 授权已超时或未完成，重新获取授权后即可继续挂载"
            );
        banner.append(makeEl("p", msg));
        const actions = makeEl("div", "", "error-actions");
        if (!liveUrl && typeof onRefresh === "function") {
          const refreshBtn = makeEl("button", L("Refresh Auth", "重新获取授权"), "small");
          refreshBtn.id = "btn-refresh-drive-auth";
          refreshBtn.type = "button";
          refreshBtn.addEventListener("click", () => onRefresh());
          actions.append(refreshBtn);
        }
        const link = document.createElement("a");
        link.href = safeUrl;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.textContent = L("Open Google Drive Auth Page", "打开 Google Drive 授权页");
        link.className = "auth-link";
        actions.append(link);
        banner.append(actions);
      } else {
        banner.append(makeEl("p", L("Drive auth URL failed security validation and was blocked", "Drive 授权链接未通过安全校验，已拒绝生成链接")));
        if (!liveUrl && typeof onRefresh === "function") {
          const refreshBtn = makeEl("button", L("Refresh Auth", "重新获取授权"), "small");
          refreshBtn.id = "btn-refresh-drive-auth";
          refreshBtn.type = "button";
          refreshBtn.addEventListener("click", () => onRefresh());
          banner.append(refreshBtn);
        }
      }
      return banner;
    }

    function isTextPreviewArtifact(art) {
      if (!art) return false;
      const mime = String(art.mime || "").toLowerCase();
      const name = String(art.name || "");
      if (mime === "text/html" || HTML_ARTIFACT_EXT_RE.test(name)) return false;
      if (Number(art.size || 0) > PREVIEW_TEXT_MAX_BYTES) return false;
      return (
        mime.startsWith("text/") ||
        mime === "application/json" ||
        mime === "application/javascript" ||
        mime === "application/xml" ||
        CODE_PREVIEW_EXT_RE.test(name)
      );
    }

    function isHtmlArtifact(art) {
      if (!art) return false;
      const mime = String(art.mime || "").toLowerCase();
      const name = String(art.name || "");
      return mime === "text/html" || HTML_ARTIFACT_EXT_RE.test(name);
    }

    function isGlbArtifact(art) {
      if (!art) return false;
      const mime = String(art.mime || "").toLowerCase();
      const name = String(art.name || "");
      return mime === "model/gltf-binary" || mime === "model/gltf+json" || GLB_ARTIFACT_EXT_RE.test(name);
    }

    async function fetchArtifactBytes(url) {
      const headers = {};
      if (token) headers.Authorization = "Bearer " + token;
      const resp = await fetch(url, { headers });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return await resp.arrayBuffer();
    }

    async function hydratePreviewPayload(job, artifacts) {
      const rawArts = Array.isArray(artifacts) ? artifacts : [];
      const hydrated = [];
      let totalBytes = 0;
      const decoder = typeof TextDecoder === "function" ? new TextDecoder("utf-8", { fatal: false }) : null;

      for (const art of rawArts) {
        if (!art || typeof art !== "object" || !isSafeArtifactUrl(art.url)) continue;
        const size = Number(art.size || 0);
        const item = {
          name: art.name || "output",
          mime: art.mime || "application/octet-stream",
          kind: art.kind || "file",
          size,
          bytes: null,
          text: null,
        };
        if (size <= PREVIEW_MAX_ARTIFACT_BYTES && totalBytes + size <= PREVIEW_MAX_TOTAL_BYTES) {
          try {
            const cacheKey = `${art.url}:${size}`;
            let buf = previewArtifactCache.get(cacheKey);
            if (!buf) {
              buf = await fetchArtifactBytes(art.url);
              if (buf && buf.byteLength <= PREVIEW_MAX_ARTIFACT_BYTES) {
                if (previewArtifactCache.size >= 64) {
                  const oldestKey = previewArtifactCache.keys().next().value;
                  previewArtifactCache.delete(oldestKey);
                }
                previewArtifactCache.set(cacheKey, buf);
              }
            }
            totalBytes += buf.byteLength;
            item.bytes = buf;
            if (decoder && buf.byteLength <= PREVIEW_TEXT_MAX_BYTES && (isTextPreviewArtifact(art) || isHtmlArtifact(art))) {
              item.text = decoder.decode(buf);
            }
          } catch {
            // Keep metadata even if binary fetch fails
          }
        }
        hydrated.push(item);
      }

      const resObj = job?.result || {};
      return {
        job_id: job?.id || "",
        notebook_id: job?.notebook_id || activeNotebook?.id || "",
        status: job?.status || "",
        text: typeof resObj.text === "string" ? resObj.text : "",
        value: resObj.value !== undefined ? resObj.value : null,
        hud: job?.hud && typeof job.hud === "object" ? job.hud : {},
        locale: getLocale(),
        artifacts: hydrated,
      };
    }

    function previewNeedsMediaDevices(html) {
      return /\b(?:getUserMedia|mediaDevices|webkitGetUserMedia|mozGetUserMedia)\b/i.test(String(html || ""));
    }

    function getCrossOriginPreviewBase() {
      try {
        const u = new URL(location.origin);
        if (u.protocol === "http:" && u.hostname === "127.0.0.1") {
          return `http://localhost${u.port ? `:${u.port}` : ""}`;
        }
      } catch {
        // Fallback to relative same-origin sandbox
      }
      return "";
    }

    function pushPreviewUpdate(frameId, entry, job, artifacts) {
      if (!entry || !previewFrames.has(frameId)) return;
      entry.jobId = job && !job.load_only && job.status === "succeeded" ? job.id || "" : "";
      const updateSeq = (entry.updateSeq || 0) + 1;
      entry.updateSeq = updateSeq;
      (async () => {
        try {
          const payload = await hydratePreviewPayload(job, artifacts);
          if (!previewFrames.has(frameId) || destroyed || entry.updateSeq !== updateSeq) return;
          if (entry.pendingMessage && entry.pendingMessage.type === "colab-preview:render") {
            entry.pendingMessage = { ...entry.pendingMessage, payload };
          }
          const targetWin = entry.iframe ? entry.iframe.contentWindow : entry.win;
          if (entry.ready && targetWin) {
            targetWin.postMessage({ type: "colab-preview:update", frameId, payload }, "*");
          }
        } catch {
          // Ignore transient fetch errors if user switched jobs
        }
      })();
    }

    function createSandboxedPreviewCard({
      title,
      html,
      htmlArtifactUrl = null,
      job,
      artifacts,
      defaultHeight = 440,
      notebookId = "",
      isCustomNotebookPreview = false,
    }) {
      const card = makeEl("div", "", "output-card preview-card");
      const frameId = `pf-${++previewSeq}`;
      const boundNbId = notebookId || job?.notebook_id || activeNotebook?.id || "";
      const head = makeEl("div", "", "output-head");
      head.append(makeEl("strong", title || L("Interactive Preview", "交互预览")));

      const needsMedia = previewNeedsMediaDevices(html);
      const crossBase = getCrossOriginPreviewBase();
      const useCrossOrigin = Boolean(needsMedia && crossBase);

      const actions = makeEl("div", "", "preview-actions");
      const openTabBtn = makeEl("button", L("Open in Tab", "新窗口打开"), "quiet small btn-preview-open-tab");
      openTabBtn.type = "button";
      openTabBtn.title = L(
        "Open interactive preview in a standalone browser tab",
        "在独立浏览器标签页中打开交互预览"
      );
      const expandBtn = makeEl("button", L("Expand", "展开"), "quiet small");
      expandBtn.type = "button";
      actions.append(openTabBtn, expandBtn);
      head.append(actions);

      const iframe = document.createElement("iframe");
      iframe.className = "preview-frame";
      iframe.setAttribute("referrerpolicy", "no-referrer");
      if (useCrossOrigin) {
        // Cross-origin isolated loopback (localhost vs 127.0.0.1): browser Same-Origin Policy
        // isolates cookies/session/API while keeping a real Secure Context for camera/microphone.
        iframe.setAttribute("allow", "camera *; microphone *; fullscreen *; autoplay *");
        iframe.src = `${crossBase}/preview-sandbox#${frameId}`;
      } else {
        iframe.setAttribute("sandbox", "allow-scripts");
        iframe.setAttribute("allow", "camera *; microphone *; fullscreen *; autoplay *");
        iframe.src = `/preview-sandbox#${frameId}`;
      }
      if (iframe.style) iframe.style.height = `${defaultHeight}px`;

      const entry = {
        iframe,
        ready: false,
        pendingMessage: null,
        expanded: false,
        defaultHeight,
        isStandalone: false,
        notebookId: boundNbId,
        jobId: job && !job.load_only && job.status === "succeeded" ? job.id || "" : "",
        isCustomNotebookPreview: Boolean(isCustomNotebookPreview),
        updateSeq: 0,
      };
      previewFrames.set(frameId, entry);

      openTabBtn.addEventListener("click", () => {
        const tabFrameId = `pf-${++previewSeq}`;
        const tabUrl = `${crossBase || ""}/preview-sandbox#${tabFrameId}`;
        const tabWin = typeof window.open === "function" ? window.open(tabUrl, "_blank") : null;
        if (!tabWin) {
          notice(L("Popup blocked — allow popups for this page to open in a new tab", "浏览器拦截了弹窗，请允许本页打开新标签页"), true);
          return;
        }
        const tabEntry = {
          iframe: null,
          win: tabWin,
          ready: false,
          pendingMessage: entry.pendingMessage
            ? { ...entry.pendingMessage, frameId: tabFrameId }
            : null,
          expanded: true,
          defaultHeight,
          isStandalone: true,
          notebookId: boundNbId,
          jobId: entry.jobId || "",
          isCustomNotebookPreview: Boolean(isCustomNotebookPreview),
          updateSeq: 0,
        };
        previewFrames.set(tabFrameId, tabEntry);
      });

      expandBtn.addEventListener("click", () => {
        entry.expanded = !entry.expanded;
        iframe.classList.toggle("is-expanded", entry.expanded);
        if (iframe.style) iframe.style.height = entry.expanded ? "680px" : `${defaultHeight}px`;
        expandBtn.textContent = entry.expanded ? L("Compact", "收起") : L("Expand", "展开");
      });

      card.append(head, iframe);
      card.dataset.frameId = frameId;

      (async () => {
        try {
          let resolvedHtml = html || "";
          if (!resolvedHtml && htmlArtifactUrl && isSafeArtifactUrl(htmlArtifactUrl)) {
            const buf = await fetchArtifactBytes(htmlArtifactUrl);
            resolvedHtml = new TextDecoder("utf-8").decode(buf);
          }
          const payload = await hydratePreviewPayload(job, artifacts);
          if (!previewFrames.has(frameId) || destroyed) return;
          const msg = { type: "colab-preview:render", frameId, html: resolvedHtml, payload };
          entry.pendingMessage = msg;
          if (entry.ready && iframe.contentWindow) {
            iframe.contentWindow.postMessage(msg, "*");
          }
        } catch {
          // Ignore transient fetch errors if user switched jobs
        }
      })();

      return card;
    }

    function renderArtifacts(artifacts, job = null) {
      if (!Array.isArray(artifacts) || artifacts.length === 0) return null;
      const container = makeEl("div", "", "artifact-grid");
      for (const art of artifacts) {
        if (!art || typeof art !== "object") continue;
        const card = makeEl("div", "", "artifact-card");
        const name = art.name || "output";
        const mime = art.mime || "application/octet-stream";
        const kind = art.kind || "";
        const meta = [name, formatBytes(art.size)].filter(Boolean).join(" · ");

        if (!isSafeArtifactUrl(art.url)) {
          card.append(makeEl("p", L(`Blocked unsafe artifact URL for ${name}`, `${name} 链接未通过安全校验，已拒绝渲染`), "status-err"));
          container.append(card);
          continue;
        }

        if (kind === "image" || mime.startsWith("image/")) {
          const img = document.createElement("img");
          img.src = art.url;
          img.alt = name;
          img.className = "artifact-media";
          card.append(img);
        } else if (kind === "video" || mime.startsWith("video/")) {
          const video = document.createElement("video");
          video.src = art.url;
          video.controls = true;
          video.playsInline = true;
          video.className = "artifact-media";
          card.append(video);
        } else if (kind === "audio" || mime.startsWith("audio/")) {
          const audio = document.createElement("audio");
          audio.src = art.url;
          audio.controls = true;
          audio.className = "artifact-audio";
          card.append(audio);
        } else if (isHtmlArtifact(art)) {
          card.append(
            createSandboxedPreviewCard({
              title: name,
              htmlArtifactUrl: art.url,
              job,
              artifacts,
              defaultHeight: 420,
            })
          );
        } else if (isTextPreviewArtifact(art)) {
          const det = document.createElement("details");
          det.className = "artifact-code-preview";
          const sum = makeEl("summary", L(`Preview ${name}`, `预览 ${name}`));
          const pre = makeEl("pre", L("Loading…", "加载中…"), "artifact-code-body");
          let loaded = false;
          det.addEventListener("toggle", async () => {
            if (!det.open || loaded) return;
            loaded = true;
            try {
              const buf = await fetchArtifactBytes(art.url);
              pre.textContent = new TextDecoder("utf-8").decode(buf);
            } catch (err) {
              pre.textContent = formatError(err);
            }
          });
          det.append(sum, pre);
          card.append(det);
        }

        const footer = makeEl("div", "", "artifact-footer");
        footer.append(makeEl("span", meta, "artifact-meta"));
        const dl = document.createElement("a");
        dl.href = art.url;
        dl.download = name;
        dl.textContent = L("Download", "下载");
        dl.className = "download-link";
        footer.append(dl);
        card.append(footer);
        container.append(card);
      }
      return container;
    }

    function renderHud(nb, job) {
      const { metrics, updatedAt } = mergeHudMetrics(nb?.ui_schema?.hud, job?.hud);
      const section = $("hud-section");
      if (metrics.length === 0) {
        section.hidden = true;
        $("hud-grid").replaceChildren();
        $("hud-updated").textContent = "";
        return;
      }
      section.hidden = false;
      $("hud-updated").textContent = updatedAt ? updatedAt.replace("T", " ").replace("Z", "") : "";
      $("hud-grid").replaceChildren(
        ...metrics.map((m) => {
          const card = makeEl("div", "", "hud-card");
          card.append(makeEl("span", m.label, "hud-label"));
          const valRow = makeEl("div", "", "hud-value-row");
          valRow.append(makeEl("span", m.formattedValue, "hud-value"));
          if (m.unit) valRow.append(makeEl("span", m.unit, "hud-unit"));
          card.append(valRow);
          return card;
        })
      );
    }

    function isSameSpec(a, b) {
      if (!a || !b) return true;
      return (
        String(a.variant || "") === String(b.variant || "") &&
        String(a.accelerator || "") === String(b.accelerator || "") &&
        String(a.shape || "SHAPE_STANDARD") === String(b.shape || "SHAPE_STANDARD")
      );
    }

    function doesWarmMatchNotebook(warm, nb) {
      return Boolean(
        warm &&
          nb &&
          ((warm.notebook_id && warm.notebook_id === nb.id) ||
            (!warm.notebook_id && nb.model && warm.model && String(warm.model).toLowerCase() === String(nb.model).toLowerCase()))
      );
    }

    function getWarmRuntimeForNotebook(state, nb) {
      if (!nb) return null;
      const runtimes = getWarmRuntimes(state);
      if (runtimes.length === 0) return null;
      const exact = runtimes.find((r) => r.notebook_id && r.notebook_id === nb.id);
      if (exact) return exact;
      if (nb.model) {
        const target = String(nb.model).toLowerCase();
        const byModel = runtimes.find((r) => !r.notebook_id && r.model && String(r.model).toLowerCase() === target);
        if (byModel) return byModel;
      }
      return null;
    }

    function renderServiceStatus() {
      const pill = $("service-status");
      const startBtn = $("btn-start-service");
      const stopBtn = $("btn-stop-service");
      const runBtn = $("btn-run");
      if (!pill || !stopBtn) return;
      const nb = activeNotebook;
      const job = getDisplayedJob();
      const nbActiveJobs = nb?.id
        ? jobsList.filter((j) => j.notebook_id === nb.id && isJobActive(j))
        : jobsList.filter((j) => isJobActive(j));
      const jobActive = isJobActive(job);
      const nbJobActive = Boolean(jobActive || nbActiveJobs.length > 0);
      const matchedWarm = getWarmRuntimeForNotebook(runtimeState, nb);
      const matchesWarm = Boolean(matchedWarm);
      const nbStarting =
        Boolean(nb?.id && startingNotebookIds.has(nb.id)) ||
        Boolean(
          nbActiveJobs.some((j) => j.load_only || !matchesWarm)
        );
      const selectedSpec = getCurrentSpec();
      const autoMode = isAutoGpuSelected();
      const selectedReuseEp = getSelectedReuseEndpoint();
      const selectedReuseRt = selectedReuseEp ? getSelectedReuseRuntime() : null;
      const reusableIdleCount = getReusableWarmRuntimesForNotebook(
        runtimeState,
        nb,
        getNotebookMinVramGb(nb)
      ).filter((item) => item.isIdle).length;
      const specLabel = $("spec-label");
      if (specLabel) {
        specLabel.textContent =
          !matchesWarm && reusableIdleCount > 0
            ? L(`GPU (${reusableIdleCount} reusable)`, `GPU（${reusableIdleCount} 台可复用）`)
            : L("GPU", "GPU");
      }
      const sameSpecAsWarm = matchedWarm
        ? selectedReuseEp
          ? false
          : autoMode
            ? currentCandidateSpecs.some((cand) => isSameSpec(cand, matchedWarm.spec))
            : isSameSpec(selectedSpec, matchedWarm.spec)
        : false;

      const activeHasGpu = Boolean(matchedWarm || nbActiveJobs.some((j) => Boolean(j.endpoint)));
      const isWarmLoaded = Boolean(
        matchedWarm && (matchedWarm.loaded_at || matchedWarm.model) && !matchedWarm.needs_kernel_restart
      );
      const isWarmProbing = Boolean(
        matchedWarm && !nbJobActive && (matchedWarm.state === "busy" || matchedWarm.busy)
      );

      if (nbStarting || (jobActive && job?.load_only)) {
        pill.textContent = L("Starting", "启动中");
        pill.className = "pill pill-warn";
        stopBtn.hidden = false;
        stopBtn.disabled = false;
        stopBtn.className = "quiet small";
        stopBtn.textContent = activeHasGpu
          ? L("Cancel (Keep GPU)", "停止加载（保留 GPU）")
          : L("Cancel Start", "取消启动");
        stopBtn.title = activeHasGpu
          ? L("Cancel active loading task without releasing the GPU", "仅取消当前加载任务，不会释放已分配的 GPU")
          : L("Cancel pending start request", "取消当前启动/排队任务");
        if (startBtn) {
          startBtn.disabled = true;
          startBtn.textContent = L("Starting…", "启动中…");
        }
        if (runBtn) {
          runBtn.disabled = true;
          runBtn.textContent = L("Waiting for service…", "等待服务就绪…");
        }
      } else if (matchesWarm) {
        const gpuLabel = formatGpuLabel(matchedWarm.gpu, matchedWarm.spec);
        const needsRecoveryReload = Boolean(!isWarmLoaded);
        if (isWarmProbing) {
          pill.textContent = L(`Busy · ${gpuLabel}`, `探测中 · ${gpuLabel}`);
          pill.className = "pill pill-warn";
        } else {
          pill.textContent = needsRecoveryReload
            ? L(`GPU Preserved · ${gpuLabel}`, `已保留 GPU · ${gpuLabel}`)
            : L(`Ready · ${gpuLabel}`, `服务就绪 · ${gpuLabel}`);
          pill.className = needsRecoveryReload ? "pill pill-warn" : "pill pill-ok";
        }
        stopBtn.hidden = false;
        stopBtn.disabled = Boolean(isWarmProbing);
        if (nbJobActive) {
          stopBtn.className = "quiet small";
          stopBtn.textContent = L("Stop Task (Keep GPU)", "停止任务（保留 GPU）");
          stopBtn.title = L("Stop the running task without releasing the GPU", "仅停止当前运行任务，不会释放 GPU");
        } else {
          stopBtn.className = "danger-quiet small";
          stopBtn.textContent = L("Release GPU", "释放 GPU");
          stopBtn.title = L(
            "Release this Notebook's Colab GPU runtime",
            "释放当前 Notebook 的 Colab GPU 运行时（释放后需重新申请算力）"
          );
        }
        if (startBtn) {
          const nbUpdatedMs = nb?.updated_at ? Date.parse(nb.updated_at) : NaN;
          const rtLoadedMs = matchedWarm?.loaded_at ? Date.parse(matchedWarm.loaded_at) : NaN;
          const loadParamsDirty = Boolean(nb?.id && dirtyLoadParamNotebookIds.has(nb.id));
          const needsHotReload =
            needsRecoveryReload ||
            loadParamsDirty ||
            (Number.isFinite(nbUpdatedMs) &&
              Number.isFinite(rtLoadedMs) &&
              nbUpdatedMs > rtLoadedMs + 1500);
          if (sameSpecAsWarm && !needsHotReload) {
            startBtn.disabled = true;
            startBtn.textContent = L("Started", "已启动");
          } else if (sameSpecAsWarm && needsHotReload) {
            startBtn.disabled = nbJobActive;
            startBtn.textContent = L("Reload Service", "重新加载");
          } else {
            startBtn.disabled = nbJobActive || Boolean(selectedReuseEp && selectedReuseRt?.state !== "idle");
            startBtn.textContent = selectedReuseEp
              ? L("Use Existing GPU", "复用此 GPU")
              : L("Switch GPU", "切换 GPU 启动");
          }
        }
        if (runBtn) {
          runBtn.disabled = nbJobActive;
          runBtn.textContent = nbJobActive ? L("Running…", "执行中…") : L("Run Test", "执行测试");
        }
      } else {
        const unmountedWarm = getWarmRuntimes(runtimeState).find(
          (w) =>
            !w.model &&
            !w.drive_mounted &&
            (!w.notebook_id || w.notebook_id === nb?.id) &&
            job?.status === "failed" &&
            job?.error_code === "drive_auth_required" &&
            (!job.endpoint || !w.endpoint || job.endpoint === w.endpoint)
        );
        if (unmountedWarm) {
          const gpuLabel = formatGpuLabel(unmountedWarm.gpu, unmountedWarm.spec);
          pill.textContent = L(`Drive Auth Needed · ${gpuLabel}`, `待 Drive 授权 · ${gpuLabel}`);
          pill.className = "pill pill-warn";
          stopBtn.hidden = false;
          stopBtn.disabled = false;
          if (nbJobActive) {
            stopBtn.className = "quiet small";
            stopBtn.textContent = L("Cancel (Keep GPU)", "停止加载（保留 GPU）");
            stopBtn.title = L("Cancel active task without releasing the GPU", "仅取消当前任务，不会释放 GPU");
          } else {
            stopBtn.className = "danger-quiet small";
            stopBtn.textContent = L("Release GPU", "释放 GPU");
            stopBtn.title = L(
              "Release this Notebook's Colab GPU runtime",
              "释放当前 Notebook 的 Colab GPU 运行时（释放后需重新申请算力）"
            );
          }
          if (startBtn) {
            startBtn.disabled = nbJobActive;
            startBtn.textContent = L("Retry Auth", "重新请求授权");
          }
          if (runBtn) {
            runBtn.disabled = nbJobActive;
            runBtn.textContent = nbJobActive ? L("Running…", "执行中…") : L("Start & Test", "启动并测试");
          }
        } else {
          pill.textContent = L("Stopped", "未启动");
          pill.className = "pill pill-muted";
          stopBtn.hidden = !nbJobActive;
          stopBtn.disabled = false;
          stopBtn.className = "quiet small";
          stopBtn.textContent = L("Cancel Task", "停止任务");
          stopBtn.title = L("Cancel active task", "停止当前任务");
          if (startBtn) {
            startBtn.disabled = nbJobActive || Boolean(selectedReuseEp && selectedReuseRt?.state !== "idle");
            startBtn.textContent = selectedReuseEp
              ? L("Use Existing GPU", "复用此 GPU")
              : L("Start Service", "启动服务");
          }
          if (runBtn) {
            runBtn.disabled = nbJobActive || Boolean(selectedReuseEp && selectedReuseRt?.state !== "idle");
            runBtn.textContent = nbJobActive
              ? L("Running…", "执行中…")
              : selectedReuseEp
                ? L("Use GPU & Test", "复用 GPU 并测试")
                : L("Start & Test", "启动并测试");
          }
        }
      }
    }

    function renderJobArea() {
      const job = getDisplayedJob();
      renderHud(activeNotebook, job);
      renderServiceStatus();

      const isActive = isJobActive(job);
      $("btn-cancel").hidden = !isActive;
      $("btn-cancel").disabled = job?.status === "cancelling";

      if (job) {
        let statusText = job.interacting ? L("Interacting…", "交互中…") : getStatusLabel(job.status);
        if (
          !job.interacting &&
          job.status === "queued" &&
          Number.isFinite(Number(job.queue_position)) &&
          Number(job.queue_position) > 0
        ) {
          statusText = L(
            `Queued (#${job.queue_position})`,
            `排队中（第 ${job.queue_position} 位）`
          );
        }
        const dur = !job.interacting && job.total_ms != null ? ` · ${formatDurationMs(job.total_ms)}` : "";
        $("run-status").textContent = `${statusText}${dur}`;
      } else {
        $("run-status").textContent = "";
      }

      // Drive auth banner (live in-place prompt while running, or fallback on error)
      const liveAuthUrl = isActive && job?.drive_auth_url ? job.drive_auth_url : null;
      const driveBanner = job
        ? renderDriveAuthBanner(job.error_code, job.error_detail, liveAuthUrl, {
            onRefresh: !isActive && job.error_code === "drive_auth_required"
              ? () => refreshTimedOutDriveAuth(job, { manual: true })
              : null,
          })
        : null;
      const hudStageStr = String(job?.hud?.stage || "");
      const isCapacityQueuing = Boolean(
        isActive &&
        job?.phase === "allocate" &&
        /(?:排队|Queued|轮询|Rotating|Round\s+\d)/i.test(hudStageStr)
      );
      let queueHintBanner = null;
      if (!driveBanner && isCapacityQueuing) {
        queueHintBanner = makeEl("div", "", "banner");
        const colabLink = document.createElement("a");
        colabLink.href = "https://colab.research.google.com/#create=true";
        colabLink.target = "_blank";
        colabLink.rel = "noreferrer";
        colabLink.className = "auth-link";
        colabLink.textContent = L("Open Colab Web UI", "打开 Colab 网页端申请");
        queueHintBanner.append(
          makeEl(
            "span",
            L(
              "Waiting for Colab GPU capacity… You can also connect a matching GPU in Colab Web UI; this page will auto-adopt it within seconds. ",
              "当前 GPU 正在排队等待空闲算力… 你也可以在 Colab 网页端申请同型号 GPU，连上后本页会在几秒内自动发现并接管。"
            )
          ),
          colabLink
        );
      }
      const slotNodes = driveBanner ? [driveBanner] : queueHintBanner ? [queueHintBanner] : [];
      $("drive-auth-slot").replaceChildren(...slotNodes);

      // Error box + one-click Pi fix
      const errSlot = $("job-error-slot");
      if (job && (job.error || job.error_detail)) {
        const box = makeEl("div", "", "banner banner-error");
        if (job.error) box.append(makeEl("p", job.error));
        if (job.error_code) box.append(makeEl("p", L(`Error code: ${job.error_code}`, `错误码：${job.error_code}`), "mono"));
        const detailText = formatErrorDetail(job.error_detail);
        if (detailText && (!job.error || !job.error.includes(detailText))) {
          const det = document.createElement("details");
          det.append(makeEl("summary", L("Error details", "详细错误")), makeEl("pre", detailText));
          box.append(det);
        }
        if (job.status === "failed" && activeNotebook?.id) {
          const actions = makeEl("div", "", "error-actions");
          const fixBtn = makeEl("button", L("Fix with Pi", "交给 Pi 修复"), "small");
          fixBtn.id = "btn-fix-with-pi";
          fixBtn.type = "button";
          fixBtn.addEventListener("click", () => {
            if (typeof onFixWithPi === "function") {
              return onFixWithPi(job);
            }
          });
          actions.append(fixBtn);
          box.append(actions);
        }
        errSlot.replaceChildren(box);
      } else {
        errSlot.replaceChildren();
      }

      // Outputs (Drive dir, interactive custom/3D preview, text/JSON, multi-modal artifacts)
      const outSlot = $("job-output-slot");
      const driveOutDir = job?.drive_output_dir || job?.result?.drive_output_dir || "";
      const resObj = job?.result || null;
      const artifactsList = (resObj && Array.isArray(resObj.artifacts) ? resObj.artifacts : null) || job?.artifacts || [];
      const customPreviewHtml =
        typeof activeNotebook?.ui_schema?.preview_html === "string"
          ? activeNotebook.ui_schema.preview_html.trim()
          : "";
      const hideDefaultOutput = Boolean(customPreviewHtml && activeNotebook?.ui_schema?.hide_default_output === true);
      const previewJob = job && !job.load_only ? job : null;
      const previewArtifacts = previewJob ? artifactsList : [];
      const customPreviewKey = customPreviewHtml
        ? JSON.stringify({
            loc: getLocale(),
            nbId: activeNotebook?.id || "",
            len: customPreviewHtml.length,
            head: customPreviewHtml.slice(0, 64),
            tail: customPreviewHtml.slice(-64),
          })
        : "";
      const outputKey = JSON.stringify({
        loc: getLocale(),
        nbId: activeNotebook?.id || "",
        id: job?.id || "",
        status: job?.status || "",
        loadOnly: Boolean(job?.load_only),
        driveOutDir,
        hasResult: Boolean(resObj),
        textLen: typeof resObj?.text === "string" ? resObj.text.length : -1,
        textHead: typeof resObj?.text === "string" ? resObj.text.slice(0, 80) : "",
        valueJsonLen: resObj?.value !== undefined ? JSON.stringify(resObj.value).length : -1,
        arts: artifactsList.map((a) => `${a?.name || ""}:${a?.size || 0}:${a?.url || ""}`),
        customPreviewKey,
        hideDefaultOutput,
      });

      if (outputKey !== renderedOutputKey) {
        renderedOutputKey = outputKey;

        // Maintain stable sibling slots so the mounted Interactive Preview iframe
        // is NEVER detached/reloaded across consecutive jobs of the same Notebook.
        let driveSlot = outSlot.querySelector(".job-drive-slot");
        let previewSlot = outSlot.querySelector(".job-preview-slot");
        let resultsSlot = outSlot.querySelector(".job-results-slot");
        if (!driveSlot || !previewSlot || !resultsSlot) {
          driveSlot = makeEl("div", "", "job-drive-slot");
          previewSlot = makeEl("div", "", "job-preview-slot");
          resultsSlot = makeEl("div", "", "job-results-slot");
          outSlot.replaceChildren(driveSlot, previewSlot, resultsSlot);
        }

        const canReuseCustomPreview = Boolean(
          customPreviewKey &&
            customPreviewKey === renderedCustomPreviewKey &&
            activeCustomPreviewFrameId &&
            previewFrames.has(activeCustomPreviewFrameId)
        );

        for (const [k, ent] of previewFrames.entries()) {
          if (ent.isStandalone) {
            if (ent.win?.closed) {
              closePreviewFrameSockets(k);
              previewFrames.delete(k);
            }
            continue;
          }
          if (canReuseCustomPreview && k === activeCustomPreviewFrameId) {
            continue;
          }
          closePreviewFrameSockets(k);
          previewFrames.delete(k);
        }

        if (driveOutDir) {
          driveSlot.replaceChildren(makeEl("div", L(`Drive Output: ${driveOutDir}`, `Drive 输出: ${driveOutDir}`), "drive-output-pill"));
          driveSlot.hidden = false;
        } else {
          driveSlot.replaceChildren();
          driveSlot.hidden = true;
        }

        if (customPreviewHtml) {
          if (canReuseCustomPreview) {
            const activeEnt = previewFrames.get(activeCustomPreviewFrameId);
            pushPreviewUpdate(activeCustomPreviewFrameId, activeEnt, previewJob, previewArtifacts);
          } else {
            renderedCustomPreviewKey = customPreviewKey;
            const previewCard = createSandboxedPreviewCard({
              title: L("Interactive Preview", "交互预览"),
              html: customPreviewHtml,
              job: previewJob,
              artifacts: previewArtifacts,
              defaultHeight: previewNeedsMediaDevices(customPreviewHtml) ? 520 : 460,
              notebookId: activeNotebook?.id || "",
              isCustomNotebookPreview: true,
            });
            activeCustomPreviewFrameId = previewCard.dataset?.frameId || "";
            previewSlot.replaceChildren(previewCard);
          }
          previewSlot.hidden = false;
          // Also push incremental updates to any open standalone preview tabs for this Notebook
          for (const [tabId, tabEnt] of previewFrames.entries()) {
            if (tabEnt.isStandalone && !tabEnt.win?.closed && tabEnt.isCustomNotebookPreview && tabEnt.notebookId === (activeNotebook?.id || "")) {
              pushPreviewUpdate(tabId, tabEnt, previewJob, previewArtifacts);
            }
          }
        } else {
          renderedCustomPreviewKey = "";
          activeCustomPreviewFrameId = "";
          previewSlot.replaceChildren();
          previewSlot.hidden = true;
        }

        const resultNodes = [];
        if (resObj && !hideDefaultOutput) {
          const hasHtmlArtifact = artifactsList.some(isHtmlArtifact);
          const hasGlbArtifact = artifactsList.some(isGlbArtifact);
          if (!customPreviewHtml && hasGlbArtifact && !hasHtmlArtifact) {
            resultNodes.push(
              createSandboxedPreviewCard({
                title: L("3D Model Preview", "3D 模型预览"),
                html: BUILT_IN_GLB_PREVIEW_HTML,
                job,
                artifacts: artifactsList,
                defaultHeight: 440,
                notebookId: activeNotebook?.id || "",
              })
            );
          }
          const textOut =
            typeof resObj.text === "string"
              ? resObj.text
              : resObj.value !== undefined
                ? JSON.stringify(resObj.value, null, 2)
                : "";
          if (textOut) {
            const wrap = makeEl("div", "", "output-card");
            const head = makeEl("div", "", "output-head");
            head.append(makeEl("strong", L("Output", "输出")), createCopyButton(L("Copy", "复制"), () => textOut));
            wrap.append(head, makeEl("pre", textOut));
            resultNodes.push(wrap);
          }
          const artGrid = renderArtifacts(artifactsList, job);
          if (artGrid) {
            const wrap = makeEl("div", "", "output-card");
            wrap.append(artGrid);
            resultNodes.push(wrap);
          }
        }
        resultsSlot.replaceChildren(...resultNodes);
        resultsSlot.hidden = resultNodes.length === 0;
      }

      // Compact 6-stage pills
      const stagesSlot = $("job-stages-slot");
      if (job?.stages && typeof job.stages === "object") {
        const card = makeEl("div", "", "stages-card");
        const row = makeEl("div", "", "stages-row");
        const stageKeys = ["allocate", "mount_drive", "load", "infer", "return", "release"];
        for (const key of stageKeys) {
          const s = job.stages[key];
          if (!s && key === "mount_drive" && !job.use_drive_cache) continue;
          const outcome = s?.outcome || "";
          const cls =
            outcome === "completed" || outcome === "succeeded"
              ? "stage-pill stage-ok"
              : outcome === "failed"
                ? "stage-pill stage-err"
                : outcome === "running"
                  ? "stage-pill stage-run"
                  : "stage-pill";
          const label = [
            getStageName(key),
            s?.reused
              ? L("Reused", "复用")
              : s?.duration_ms != null
                ? formatDurationMs(s.duration_ms)
                : outcome
                  ? getStatusLabel(outcome)
                  : "—",
          ].join(" ");
          row.append(makeEl("span", label, cls));
        }
        card.append(row);
        stagesSlot.replaceChildren(card);
      } else {
        stagesSlot.replaceChildren();
      }

      // Live logs (reuse DOM nodes so scrollbar defaults to bottom and survives polling)
      const logsSlot = $("job-logs-slot");
      const scrollLogsToBottom = (pre) => {
        if (!pre) return;
        const apply = () => {
          pre.scrollTop = pre.scrollHeight;
        };
        apply();
        if (typeof window.requestAnimationFrame === "function") {
          window.requestAnimationFrame(apply);
        }
      };
      if (Array.isArray(job?.logs) && job.logs.length > 0) {
        const logText = job.logs.join("\n");
        const sameJob =
          renderedLogJobId === job.id &&
          logsDetailsEl &&
          logsSummaryEl &&
          logsPreEl &&
          logsDetailsEl.parentNode === logsSlot;
        const shouldDefaultOpen =
          ["running", "cancelling", "failed"].includes(job.status) || Boolean(job.interacting);

        if (!sameJob) {
          renderedLogJobId = job.id;
          renderedLogText = "";
          logsAutoFollow = true;
          logsUserToggledOpen = false;

          const det = document.createElement("details");
          det.open = shouldDefaultOpen;
          const summary = makeEl("summary", "");
          const pre = makeEl("pre", "", "logs-pre");

          pre.addEventListener("scroll", () => {
            const clientH = Number(pre.clientHeight || 0);
            const scrollH = Number(pre.scrollHeight || 0);
            const scrollT = Number(pre.scrollTop || 0);
            logsAutoFollow = scrollH - scrollT - clientH <= 24;
          });
          det.addEventListener("toggle", () => {
            logsUserToggledOpen = true;
            if (det.open && logsAutoFollow) {
              scrollLogsToBottom(pre);
            }
          });

          det.append(summary, pre);
          logsSlot.replaceChildren(det);
          logsDetailsEl = det;
          logsSummaryEl = summary;
          logsPreEl = pre;
        } else if (!logsUserToggledOpen && shouldDefaultOpen && !logsDetailsEl.open) {
          logsDetailsEl.open = true;
        }

        logsSummaryEl.textContent = L(`Logs · ${job.logs.length} lines`, `日志 · ${job.logs.length} 行`);
        if (logText !== renderedLogText) {
          const prevScrollTop = logsPreEl.scrollTop;
          logsPreEl.textContent = logText;
          renderedLogText = logText;
          if (logsAutoFollow) {
            scrollLogsToBottom(logsPreEl);
          } else {
            logsPreEl.scrollTop = prevScrollTop;
          }
        } else if (logsAutoFollow && logsDetailsEl.open) {
          scrollLogsToBottom(logsPreEl);
        }
      } else {
        renderedLogJobId = null;
        renderedLogText = "";
        logsAutoFollow = true;
        logsUserToggledOpen = false;
        logsDetailsEl = null;
        logsSummaryEl = null;
        logsPreEl = null;
        if (job && job.status === "queued") {
          const blockingJob =
            jobsList.find(
              (j) =>
                j.id !== job.id &&
                j.notebook_id === job.notebook_id &&
                (["running", "cancelling"].includes(j.status) || j.interacting)
            ) ||
            jobsList.find(
              (j) => j.id !== job.id && (["running", "cancelling"].includes(j.status) || j.interacting)
            ) ||
            null;
          const qPos =
            Number.isFinite(Number(job.queue_position)) && Number(job.queue_position) > 0
              ? Number(job.queue_position)
              : null;
          const posPrefix = qPos
            ? L(`Queued (#${qPos} in line): `, `排队中（第 ${qPos} 位）：`)
            : L("Queued: ", "排队中：");
          let detailMsg;
          if (blockingJob) {
            const shortBlocker = String(blockingJob.id || "").slice(0, 8);
            const sameNb = Boolean(blockingJob.notebook_id && blockingJob.notebook_id === job.notebook_id);
            const blockerNb = blockingJob.notebook_id
              ? notebooks.find((n) => n.id === blockingJob.notebook_id)
              : null;
            const blockerLabel = blockingJob.interacting
              ? L("interactive step", "交互任务")
              : blockingJob.load_only
                ? L("Start Service", "启动服务")
                : L("running job", "运行中任务");
            if (sameNb) {
              detailMsg = L(
                `${posPrefix}waiting for ${shortBlocker} (${blockerLabel}) to finish. Live logs will appear once this job starts.`,
                `${posPrefix}正在等待前置任务 ${shortBlocker}（${blockerLabel}）完成，轮到本任务后将自动显示实时日志。`
              );
            } else {
              const nbLabel = blockerNb?.title || blockingJob.notebook_id || shortBlocker;
              detailMsg = L(
                `${posPrefix}waiting for ${nbLabel} (${shortBlocker}) to finish. Live logs will appear once this job starts.`,
                `${posPrefix}正在等待其他任务（${nbLabel} · ${shortBlocker}）完成，轮到本任务后将自动显示实时日志。`
              );
            }
          } else {
            detailMsg = L(
              `${posPrefix}waiting for an execution slot. Live logs will appear once this job starts.`,
              `${posPrefix}正在等待调度执行，开始后将自动显示实时日志。`
            );
          }
          const hintBox = makeEl("div", "", "banner banner-info job-queue-hint");
          const row = makeEl("div", "", "banner-row");
          row.append(makeEl("span", detailMsg));
          if (blockingJob && blockingJob.notebook_id === job.notebook_id) {
            const jumpBtn = makeEl("button", L("View running logs", "查看前置任务日志"), "quiet small");
            jumpBtn.type = "button";
            jumpBtn.addEventListener("click", () => {
              selectedJobId = blockingJob.id;
              renderJobArea();
              if (isJobActive(blockingJob)) scheduleJobPoll(blockingJob.id);
            });
            row.append(jumpBtn);
          }
          hintBox.append(row);
          logsSlot.replaceChildren(hintBox);
        } else {
          logsSlot.replaceChildren();
        }
      }

      // Recent runs strip for active Notebook
      const nbJobs = getJobsForActiveNotebook();
      const jobsSec = $("nb-jobs-section");
      const clearBtn = $("btn-clear-jobs");
      if (nbJobs.length > 0) {
        jobsSec.hidden = false;
        const isJobDeletable = (item) =>
          !isJobActive(item) &&
          item.resource_state !== "cleanup_pending";
        const hasDeletable = nbJobs.some(isJobDeletable);
        if (clearBtn) {
          clearBtn.hidden = !hasDeletable;
          clearBtn.disabled = !hasDeletable;
        }
        $("nb-jobs-list").replaceChildren(
          ...nbJobs.slice(0, 12).map((item) => {
            const isActiveItem = Boolean(job && item.id === job.id);
            const canDeleteItem = isJobDeletable(item);
            const wrap = makeEl("span", "", isActiveItem ? "job-pill-wrap is-active" : "job-pill-wrap");
            const itemStatusLabel = item.interacting
              ? L("Interacting…", "交互中…")
              : getStatusLabel(item.status);
            const btn = makeEl(
              "button",
              `${item.id.slice(0, 8)} · ${itemStatusLabel}`,
              isActiveItem ? "job-pill is-active" : "job-pill"
            );
            btn.type = "button";
            btn.addEventListener("click", () => {
              selectedJobId = item.id;
              renderJobArea();
              if (isJobActive(item)) {
                scheduleJobPoll(item.id);
              }
            });
            wrap.append(btn);
            if (canDeleteItem) {
              const delBtn = makeEl("button", "×", "job-pill-del");
              delBtn.type = "button";
              delBtn.title = L("Delete run record", "删除该条运行记录");
              delBtn.setAttribute("aria-label", L("Delete run record", "删除该条运行记录"));
              delBtn.addEventListener("click", async (ev) => {
                if (ev && typeof ev.stopPropagation === "function") ev.stopPropagation();
                delBtn.disabled = true;
                try {
                  const delRes = await api(`jobs/${encodeURIComponent(item.id)}`, "DELETE");
                  jobsList = jobsList.filter((j) => j.id !== item.id);
                  knownJobStatuses.delete(item.id);
                  if (selectedJobId === item.id) {
                    selectedJobId = null;
                  }
                  renderJobArea();
                  renderNotebookList();
                  if (delRes?.drive_cleanup && delRes.drive_cleanup.ok === false && !delRes.drive_cleanup.skipped) {
                    notice(
                      L(
                        `Deleted local run, but Google Drive cleanup failed: ${delRes.drive_cleanup.error || "unknown error"}`,
                        `已删除本地记录，但清理 Google Drive 产物失败：${delRes.drive_cleanup.error || "未知错误"}`
                      ),
                      true
                    );
                  }
                } catch (err) {
                  delBtn.disabled = false;
                  notice(L(`Failed to delete run: ${formatError(err)}`, `删除运行记录失败：${formatError(err)}`), true);
                }
              });
              wrap.append(delBtn);
            }
            return wrap;
          })
        );
      } else {
        jobsSec.hidden = true;
        if (clearBtn) clearBtn.hidden = true;
        $("nb-jobs-list").replaceChildren();
      }
    }

    function stopJobPoll() {
      if (jobPollTimer !== null) {
        cancelTimeout(jobPollTimer);
        jobPollTimer = null;
      }
    }

    function scheduleJobPoll(jobId, retryCount = 0) {
      stopJobPoll();
      if (destroyed || !jobId) return;
      const delayMs = retryCount > 0 ? Math.min(5000, 1200 * (retryCount + 1)) : 1200;
      jobPollTimer = scheduleTimeout(async () => {
        jobPollTimer = null;
        if (destroyed) return;
        try {
          const fresh = await api(`jobs/${encodeURIComponent(jobId)}`);
          if (transientConnNoticeShown) {
            transientConnNoticeShown = false;
            notice("");
          }
          upsertJob(fresh);
          renderJobArea();
          const phaseKey = `${fresh.id}:${fresh.phase || ""}`;
          if (fresh.phase && fresh.phase !== "allocate" && phaseKey !== lastObservedJobPhase) {
            lastObservedJobPhase = phaseKey;
            refreshAccountQuiet();
          }
          if (isJobActive(fresh)) {
            scheduleJobPoll(jobId, 0);
          } else {
            await refreshRuntime(false);
            await refreshAccountQuiet();
          }
        } catch (err) {
          const fatal = err && (err.status === 404 || err.status === 401 || err.status === 403);
          if (fatal) {
            notice(L(`Job status check failed: ${formatError(err)}`, `查询任务进度失败：${formatError(err)}`), true);
            return;
          }
          const nextRetry = retryCount + 1;
          if (nextRetry >= 2) {
            transientConnNoticeShown = true;
            notice(
              L(
                `Connection blip while polling job, reconnecting… (${formatError(err)})`,
                `查询任务进度连接波动，正在自动重连…（${formatError(err)}）`
              ),
              true
            );
          }
          scheduleJobPoll(jobId, nextRetry);
        }
      }, delayMs);
    }

    function formatTokenCount(n) {
      if (!Number.isFinite(n) || n <= 0) return "";
      try {
        return Number(n).toLocaleString("en-US");
      } catch {
        return String(Math.round(n));
      }
    }

    function getSelectedPiModelInfo() {
      const providers = Array.isArray(piCatalog?.providers) ? piCatalog.providers : [];
      const selectedProv = $("pi-provider")?.value || "";
      const provider = providers.find((p) => p.id === selectedProv) || null;
      const customId = ($("pi-model-custom")?.value || "").trim();
      const selectedModelId = customId || $("pi-model")?.value || "";
      const models = Array.isArray(provider?.models) ? provider.models : [];
      const model = models.find((m) => m.id === selectedModelId) || null;
      return { provider, model, modelId: selectedModelId };
    }

    function updatePiLimitsHint(model) {
      const metaEl = $("pi-limits-meta");
      const hintEl = $("pi-limits-hint");
      const resetBtn = $("btn-pi-reset-limits");
      if (!metaEl || !hintEl || !resetBtn) return;

      const defCtx = typeof model?.default_context_window === "number" ? model.default_context_window : model?.context_window ?? null;
      const defMax = typeof model?.default_max_tokens === "number" ? model.default_max_tokens : model?.max_tokens ?? null;
      const curCtxRaw = ($("pi-context-window")?.value ?? "").trim();
      const curMaxRaw = ($("pi-max-tokens")?.value ?? "").trim();
      const curCtx = curCtxRaw !== "" ? Number(curCtxRaw) : null;
      const curMax = curMaxRaw !== "" ? Number(curMaxRaw) : null;
      const differsFromDefault =
        Boolean(model?.has_override) ||
        (defCtx !== null && curCtx !== null && Number.isFinite(curCtx) && Math.round(curCtx) !== defCtx) ||
        (defMax !== null && curMax !== null && Number.isFinite(curMax) && Math.round(curMax) !== defMax);

      if (defCtx === null && defMax === null) {
        metaEl.hidden = true;
        resetBtn.hidden = true;
        return;
      }

      const parts = [];
      if (defCtx !== null) parts.push(L(`${formatTokenCount(defCtx)} ctx`, `${formatTokenCount(defCtx)} 上下文`));
      if (defMax !== null) parts.push(L(`${formatTokenCount(defMax)} out`, `${formatTokenCount(defMax)} 输出`));
      const customSuffix = model?.has_override ? L(" · Custom", " · 已自定义") : "";
      hintEl.textContent = L(`Default: ${parts.join(" / ")}${customSuffix}`, `默认：${parts.join(" / ")}${customSuffix}`);
      metaEl.hidden = false;
      resetBtn.hidden = !differsFromDefault;
    }

    function syncPiModelLimitFields() {
      const ctxEl = $("pi-context-window");
      const maxEl = $("pi-max-tokens");
      if (!ctxEl || !maxEl) return;
      const { model } = getSelectedPiModelInfo();
      const effCtx = typeof model?.context_window === "number" ? model.context_window : null;
      const effMax = typeof model?.max_tokens === "number" ? model.max_tokens : null;
      const defCtx = typeof model?.default_context_window === "number" ? model.default_context_window : effCtx;
      const defMax = typeof model?.default_max_tokens === "number" ? model.default_max_tokens : effMax;
      ctxEl.value = effCtx !== null ? String(effCtx) : "";
      maxEl.value = effMax !== null ? String(effMax) : "";
      ctxEl.placeholder = defCtx !== null ? String(defCtx) : L("Default", "默认");
      maxEl.placeholder = defMax !== null ? String(defMax) : L("Default", "默认");
      updatePiLimitsHint(model);
    }

    function syncPiProviderFields() {
      const providers = Array.isArray(piCatalog?.providers) ? piCatalog.providers : [];
      const selectedId = $("pi-provider").value;
      const provider = providers.find((p) => p.id === selectedId) || null;
      const modelSelect = $("pi-model");
      const prevModel = modelSelect.value;
      modelSelect.replaceChildren();

      const models = Array.isArray(provider?.models) ? provider.models : [];
      for (const m of models) {
        const label = m.reasoning ? `${m.name || m.id} · reasoning` : m.name || m.id;
        modelSelect.add(new OptionCtor(label, m.id));
      }

      const defaultProv = piCatalog?.settings?.defaultProvider;
      const defaultMod = piCatalog?.settings?.defaultModel;
      if (selectedId === defaultProv && defaultMod && models.some((m) => m.id === defaultMod)) {
        modelSelect.value = defaultMod;
      } else if (prevModel && models.some((m) => m.id === prevModel)) {
        modelSelect.value = prevModel;
      } else if (models.length > 0) {
        modelSelect.value = models[0].id;
      }

      $("pi-model-custom").value =
        selectedId === defaultProv && defaultMod && !models.some((m) => m.id === defaultMod)
          ? defaultMod
          : "";
      $("pi-api-key").placeholder = provider?.has_stored_key
        ? L("Saved (leave blank to keep)", "已保存，留空不变")
        : L("Enter API Key", "输入 API Key");
      $("btn-pi-clear-key").disabled = !provider?.has_stored_key;
      syncPiModelLimitFields();
    }

    function renderPiCustomProviders() {
      const listEl = $("pi-custom-list");
      const providers = Array.isArray(piCatalog?.providers)
        ? piCatalog.providers.filter((p) => p.is_custom)
        : [];
      if (providers.length === 0) {
        listEl.replaceChildren();
        return;
      }

      listEl.replaceChildren(
        ...providers.map((p) => {
          const row = makeEl("div", "", "pi-custom-item");
          const infoText = [p.id, p.base_url || "", p.api || ""].filter(Boolean).join(" · ");
          row.append(makeEl("span", infoText, "pi-custom-info mono"));

          const btns = makeEl("div", "", "pi-custom-btns");
          const editBtn = makeEl("button", L("Edit", "编辑"), "quiet small");
          editBtn.type = "button";
          editBtn.addEventListener("click", () => {
            $("pi-custom-id").value = p.id || "";
            $("pi-custom-name").value = p.name || "";
            $("pi-custom-base-url").value = p.base_url || "";
            if (p.api) $("pi-custom-api").value = p.api;
            $("pi-custom-api-key").value = "";
            $("pi-custom-api-key").placeholder = p.has_stored_key
              ? L("Saved (leave blank to keep)", "已保存，留空不变")
              : L("Enter API Key", "输入 API Key");
            $("pi-custom-models").value = (p.models || []).map((m) => m.id).join(", ");
            const firstCustomModel = Array.isArray(p.models) && p.models.length > 0 ? p.models[0] : null;
            if ($("pi-custom-context-window")) {
              const cw = firstCustomModel?.context_window ?? firstCustomModel?.contextWindow ?? null;
              $("pi-custom-context-window").value = typeof cw === "number" && cw > 0 ? String(cw) : "";
            }
            if ($("pi-custom-max-tokens")) {
              const mt = firstCustomModel?.max_tokens ?? firstCustomModel?.maxTokens ?? null;
              $("pi-custom-max-tokens").value = typeof mt === "number" && mt > 0 ? String(mt) : "";
            }
            $("pi-custom-provider-drawer").open = true;
          });

          const delBtn = makeEl("button", L("Delete", "删除"), "danger-quiet small btn-delete-custom-provider");
          delBtn.type = "button";
          delBtn.addEventListener("click", async () => {
            delBtn.disabled = true;
            try {
              const res = await api("pi/config", "PUT", { delete_custom_provider: p.id });
              applyPiConfigResponse(res);
              notice(L(`Deleted provider: ${p.id}`, `已删除提供商：${p.id}`));
            } catch (err) {
              notice(L(`Failed to delete provider: ${formatError(err)}`, `删除提供商失败：${formatError(err)}`), true);
            } finally {
              delBtn.disabled = false;
            }
          });

          btns.append(editBtn, delBtn);
          row.append(btns);
          return row;
        })
      );
    }

    function renderPiCatalog(catalog) {
      piCatalog = catalog;
      const errBox = $("pi-catalog-error");
      if (catalog?.models_error) {
        errBox.textContent = formatErrorDetail(catalog.models_error);
        errBox.hidden = false;
      } else {
        errBox.textContent = "";
        errBox.hidden = true;
      }

      const providers = Array.isArray(catalog?.providers) ? catalog.providers : [];
      const provSelect = $("pi-provider");
      const prevProv = provSelect.value;
      provSelect.replaceChildren();
      for (const p of providers) {
        const label = p.configured
          ? L(`${p.name || p.id} · Configured`, `${p.name || p.id} · 已配置`)
          : p.name || p.id;
        provSelect.add(new OptionCtor(label, p.id));
      }

      const defaultProv = catalog?.settings?.defaultProvider;
      if (defaultProv && providers.some((p) => p.id === defaultProv)) {
        provSelect.value = defaultProv;
      } else if (prevProv && providers.some((p) => p.id === prevProv)) {
        provSelect.value = prevProv;
      } else if (providers.length > 0) {
        provSelect.value = providers[0].id;
      }

      if (Array.isArray(catalog?.thinking_levels) && catalog.thinking_levels.length > 0) {
        const thinkSel = $("pi-thinking");
        thinkSel.replaceChildren();
        for (const lvl of catalog.thinking_levels) {
          thinkSel.add(new OptionCtor(lvl, lvl));
        }
      }
      if (catalog?.settings?.defaultThinkingLevel) {
        $("pi-thinking").value = catalog.settings.defaultThinkingLevel;
      }
      if ($("pi-timeout")) {
        const rawTo = Number(catalog?.settings?.chatTimeoutSeconds ?? 0);
        $("pi-timeout").value = String(Number.isFinite(rawTo) && rawTo >= 0 ? Math.round(rawTo) : 0);
      }

      if (Array.isArray(catalog?.apis) && catalog.apis.length > 0) {
        const apiSel = $("pi-custom-api");
        const prevApi = apiSel.value;
        apiSel.replaceChildren();
        for (const a of catalog.apis) {
          apiSel.add(new OptionCtor(a, a));
        }
        if (prevApi && catalog.apis.includes(prevApi)) {
          apiSel.value = prevApi;
        }
      }

      syncPiProviderFields();
      renderPiCustomProviders();
    }

    function applyPiConfigResponse(res) {
      if (res?.catalog) {
        renderPiCatalog(res.catalog);
        const s = res.catalog.settings || {};
        renderPiStatus({
          ...(piStatus || {}),
          available: true,
          sdk_version: res.catalog.sdk_version || piStatus?.sdk_version,
          default_provider: s.defaultProvider || "",
          default_model: s.defaultModel || "",
          thinking_level: s.defaultThinkingLevel || "",
          configured_providers: res.catalog.configured_providers || [],
        });
      }
      if (res?.drive_sync) {
        renderDriveSyncStatus(res.drive_sync);
      }
    }

    async function setPiConfigOpen(open) {
      $("pi-config-panel").hidden = !open;
      $("btn-pi-config").setAttribute("aria-expanded", open ? "true" : "false");
      if (open) {
        await loadPiCatalog();
      }
    }

    async function loadPiCatalog() {
      try {
        const data = await api("pi/catalog");
        renderPiCatalog(data);
      } catch (err) {
        $("pi-catalog-error").textContent = formatError(err);
        $("pi-catalog-error").hidden = false;
      }
    }

    function getCurrentChatSessionKey() {
      if (viewingAdaptSession && pendingAdaptSession) {
        return pendingAdaptSession.key;
      }
      return activeNotebook?.id || "__global__";
    }

    function getPiRun(key) {
      return piRunsByKey.get(key) || null;
    }

    function isSessionBusy(key) {
      return Boolean(piRunsByKey.get(key)?.running);
    }

    function hasAnyPiRun() {
      for (const run of piRunsByKey.values()) {
        if (run?.running) return true;
      }
      return false;
    }

    function getPiSessionTargetNotebookId(key) {
      if (!key || key === "__global__") return null;
      if (key === "__auto_adapt__") {
        return piRunsByKey.get(key)?.resolvedNotebookId || null;
      }
      return key;
    }

    function extractPiActivitySessions(data) {
      const map = new Map();
      if (!data || typeof data !== "object") return map;
      if (data.sessions && typeof data.sessions === "object" && !Array.isArray(data.sessions)) {
        for (const [k, snap] of Object.entries(data.sessions)) {
          if (snap && typeof snap === "object") {
            const normKey = k === "studio-global" ? "__global__" : k;
            map.set(normKey, snap);
          }
        }
        return map;
      }
      // Legacy single-session response shape (e.g. older mocks)
      const explicitId = data.notebook_id || data.target_id || null;
      let fallbackKey = explicitId;
      if (!fallbackKey) {
        const activeKeys = [];
        for (const [k, r] of piRunsByKey.entries()) {
          if (r?.running) activeKeys.push(k);
        }
        fallbackKey = activeKeys.length === 1 ? activeKeys[0] : "__global__";
      }
      map.set(fallbackKey, data);
      return map;
    }

    function stopPiActivityPoll() {
      if (piActivityTimer !== null) {
        cancelTimeout(piActivityTimer);
        piActivityTimer = null;
      }
    }

    function schedulePiActivityPoll() {
      stopPiActivityPoll();
      if (destroyed || !hasAnyPiRun()) return;
      piActivityTimer = scheduleTimeout(async () => {
        piActivityTimer = null;
        if (destroyed || !hasAnyPiRun()) return;
        try {
          const data = await api("pi/activity");
          if (data && typeof data === "object") {
            const sessionsMap = extractPiActivitySessions(data);
            const adaptRun = piRunsByKey.get("__auto_adapt__") || null;

            for (const [sessKey, snap] of sessionsMap.entries()) {
              piActivityByNb.set(sessKey, snap);
              if (adaptRun && adaptRun.running) {
                const knownNb = notebooks.some((n) => n.id === sessKey);
                const matchesAdapt =
                  sessKey === "__auto_adapt__" ||
                  (adaptRun.resolvedNotebookId && sessKey === adaptRun.resolvedNotebookId) ||
                  (snap.running && sessKey !== "__global__" && !knownNb && !piRunsByKey.has(sessKey));
                if (matchesAdapt) {
                  if (sessKey !== "__auto_adapt__" && sessKey !== "__global__") {
                    adaptRun.resolvedNotebookId = sessKey;
                  }
                  piActivityByNb.set("__auto_adapt__", snap);
                }
              }
            }

            // Finalize any detached sessions (restored after page refresh) whose backend run has completed
            const completedDetached = [];
            for (const [runKey, run] of Array.from(piRunsByKey.entries())) {
              if (!run?.running || !run.detached) continue;
              const lookupKey =
                runKey === "__auto_adapt__" && run.resolvedNotebookId ? run.resolvedNotebookId : runKey;
              const snap = sessionsMap.get(lookupKey) || sessionsMap.get(runKey) || null;
              if (!snap || !snap.running) {
                completedDetached.push({ runKey, lookupKey, snap });
              }
            }

            if (completedDetached.length > 0) {
              let shouldSelectAdaptNb = null;
              for (const item of completedDetached) {
                const wasAdapt = item.runKey === "__auto_adapt__";
                const finishedNbId =
                  item.snap?.notebook_id ||
                  (item.lookupKey !== "__global__" && item.lookupKey !== "__auto_adapt__" ? item.lookupKey : null);
                piRunsByKey.delete(item.runKey);
                if (wasAdapt) {
                  if (finishedNbId && finishedNbId !== "__auto_adapt__") {
                    piActivityByNb.delete("__auto_adapt__");
                    if (item.snap) piActivityByNb.set(finishedNbId, { ...item.snap, running: false });
                    if (viewingAdaptSession) shouldSelectAdaptNb = finishedNbId;
                  }
                  pendingAdaptSession = null;
                  viewingAdaptSession = false;
                } else if (item.snap) {
                  piActivityByNb.set(item.runKey, { ...item.snap, running: false });
                }
                if (item.snap?.error) {
                  const errTarget = finishedNbId || item.runKey;
                  chatErrorsByNb.set(errTarget, { message: String(item.snap.error), code: "" });
                }
              }
              syncChatComposerState();
              try {
                await Promise.all([refreshNotebooks(), refreshJobs(), refreshRuntime(false)]);
                if (shouldSelectAdaptNb && notebooks.some((n) => n.id === shouldSelectAdaptNb)) {
                  await selectNotebook(shouldSelectAdaptNb, { fetchFresh: false });
                } else if (activeNotebook && completedDetached.some((c) => c.lookupKey === activeNotebook.id)) {
                  renderActiveWorkbench({ preserveValues: true });
                }
              } catch {
                // Ignore transient refresh error after detached Pi completion
              }
              renderNotebookList();
              renderChatThread();
              syncChatComposerState();
            } else {
              renderNotebookList();
              renderChatThread();
              syncChatComposerState();
            }
          }
        } catch {
          // Ignore transient poll errors while Pi run is active
        }
        if (hasAnyPiRun() && !destroyed) {
          schedulePiActivityPoll();
        }
      }, 400);
    }

    async function syncActivePiActivity() {
      if (destroyed) return;
      let data;
      try {
        data = await api("pi/activity");
      } catch {
        return;
      }
      if (!data || typeof data !== "object") return;
      const sessionsMap = extractPiActivitySessions(data);
      let restoredAny = false;
      let autoFocusedNb = false;

      for (const [sessKey, snap] of sessionsMap.entries()) {
        const targetNbId = snap.notebook_id || snap.target_id || (sessKey !== "__global__" && sessKey !== "__auto_adapt__" ? sessKey : null);
        if (snap.running) {
          const rawLabel = String(snap.label || "").trim();
          const runningNb = targetNbId ? notebooks.find((n) => n.id === targetNbId) : null;
          const isAutoAdapt =
            sessKey === "__auto_adapt__" ||
            (!targetNbId && /(?:auto[- ]?adapt|自动适配|adapt)/i.test(rawLabel)) ||
            Boolean(targetNbId && !runningNb);
          const key = isAutoAdapt ? "__auto_adapt__" : targetNbId || "__global__";
          if (!piRunsByKey.has(key)) {
            piRunsByKey.set(key, {
              running: true,
              detached: true,
              aborting: false,
              steering: false,
              pendingPrompt: "",
              steeredMessages: [],
              resolvedNotebookId: isAutoAdapt ? targetNbId : null,
            });
            restoredAny = true;
          }
          if (isAutoAdapt && !pendingAdaptSession) {
            pendingAdaptSession = {
              key,
              title:
                rawLabel
                  .replace(/^(?:Processing:\s*|Auto-adapt:\s*|自动适配：)/i, "")
                  .slice(0, 60) || L("Auto Adapt", "自动适配"),
              prompt: rawLabel,
            };
            viewingAdaptSession = true;
          } else if (!isAutoAdapt && !autoFocusedNb && targetNbId && (!activeNotebook || activeNotebook.id !== targetNbId)) {
            const savedId = localStore ? localStore.getItem("panelActiveNotebookId") : null;
            if (runningNb && (!savedId || savedId === targetNbId)) {
              activeNotebook = runningNb;
              applyNotebookSpecOptions(activeNotebook);
              renderActiveWorkbench({ preserveValues: false });
              autoFocusedNb = true;
            }
          }
          piActivityByNb.set(key, snap);
        } else if (Array.isArray(snap.events) && snap.events.length > 0 && targetNbId && !piActivityByNb.has(targetNbId)) {
          piActivityByNb.set(targetNbId, { ...snap, running: false });
        }
      }

      if (restoredAny || hasAnyPiRun()) {
        syncChatComposerState();
        renderNotebookList();
        renderChatThread();
        schedulePiActivityPoll();
      } else {
        renderChatThread();
      }
    }

    function startPiActivity(promptLabel, sessionKey = null) {
      const key = sessionKey || activeNotebook?.id || "__global__";
      const label = String(promptLabel || "").trim();
      piRunsByKey.set(key, {
        running: true,
        detached: false,
        aborting: false,
        steering: false,
        pendingPrompt: label,
        steeredMessages: [],
        resolvedNotebookId: null,
      });
      piActivityByNb.set(key, {
        running: true,
        notebook_id: key === "__global__" || key === "__auto_adapt__" ? null : key,
        label,
        events: [{ kind: "status", text: label || L("Starting Pi Agent", "启动 Pi Agent"), time: "" }],
        partial_text: "",
      });
      syncChatComposerState();
      renderNotebookList();
      renderChatThread();
      schedulePiActivityPoll();
    }

    async function finishPiActivity(sessionKey, finalKey = null) {
      const prevKey = sessionKey || getCurrentChatSessionKey() || "__global__";
      const prevRun = piRunsByKey.get(prevKey);
      const resolvedBeforeDelete = prevRun?.resolvedNotebookId || null;
      const targetKey = finalKey || resolvedBeforeDelete || prevKey;
      piRunsByKey.delete(prevKey);
      if (!hasAnyPiRun()) {
        stopPiActivityPoll();
      }
      try {
        const finalData = await api("pi/activity");
        const sessionsMap = extractPiActivitySessions(finalData);
        const snap =
          sessionsMap.get(targetKey) ||
          (resolvedBeforeDelete ? sessionsMap.get(resolvedBeforeDelete) : null) ||
          sessionsMap.get(prevKey) ||
          null;
        if (snap && Array.isArray(snap.events) && snap.events.length > 0) {
          const resolvedKey = finalKey || snap.notebook_id || targetKey;
          if (resolvedKey !== prevKey) {
            piActivityByNb.delete(prevKey);
          }
          piActivityByNb.set(resolvedKey, { ...snap, running: false });
        } else {
          const existing = piActivityByNb.get(prevKey);
          if (existing) {
            if (targetKey !== prevKey) piActivityByNb.delete(prevKey);
            piActivityByNb.set(targetKey, { ...existing, running: false });
          }
        }
      } catch {
        const existing = piActivityByNb.get(prevKey);
        if (existing) {
          if (targetKey !== prevKey) piActivityByNb.delete(prevKey);
          piActivityByNb.set(targetKey, { ...existing, running: false });
        }
      }
      syncChatComposerState();
      renderNotebookList();
    }

    function buildActivityElement(activity, isLive) {
      const events = Array.isArray(activity?.events) ? activity.events : [];
      const partial = typeof activity?.partial_text === "string" ? activity.partial_text.trim() : "";
      if (events.length === 0 && !partial) return null;

      if (isLive) {
        const box = makeEl("div", "", "chat-activity-card");
        box.append(makeEl("div", L("Live Log", "运行日志"), "chat-activity-title"));
        const list = makeEl("ul", "", "chat-activity-list");
        for (const ev of events.slice(-12)) {
          const li = makeEl("li", "", `chat-activity-item chat-act-${ev.kind || "status"}`);
          const prefix = ev.time ? `${ev.time} ` : "";
          li.textContent = `${prefix}${ev.text || ""}`;
          list.append(li);
        }
        box.append(list);
        if (partial) {
          box.append(makeEl("div", partial, "chat-activity-stream"));
        }
        return box;
      }

      const details = document.createElement("details");
      details.className = "chat-activity-history";
      const summary = document.createElement("summary");
      summary.textContent = L(`Run Log (${events.length})`, `执行日志 (${events.length})`);
      details.append(summary);
      const list = makeEl("ul", "", "chat-activity-list");
      for (const ev of events.slice(-20)) {
        const li = makeEl("li", "", `chat-activity-item chat-act-${ev.kind || "status"}`);
        const prefix = ev.time ? `${ev.time} ` : "";
        li.textContent = `${prefix}${ev.text || ""}`;
        list.append(li);
      }
      details.append(list);
      return details;
    }

    function renderChatThread() {
      const thread = $("chat-thread");
      const badge = $("pi-session-badge");
      if (viewingAdaptSession && pendingAdaptSession) {
        const adaptKey = pendingAdaptSession.key;
        if (badge) {
          badge.textContent = L("New Session · Adapting", "新会话 · 自动适配中");
          badge.title = L(
            `Creating a fresh isolated Pi session for "${pendingAdaptSession.title}"`,
            `正在为「${pendingAdaptSession.title}」创建全新 Pi 独立会话`
          );
        }
        const nbActivity = piActivityByNb.get(adaptKey) || null;
        const errEntry = chatErrorsByNb.get(adaptKey) || null;
        const adaptRun = getPiRun(adaptKey);
        const isLiveHere = Boolean(adaptRun?.running);
        const nodes = [];
        if (pendingAdaptSession.prompt) {
          const userPending = makeEl("div", "", "chat-msg chat-msg-user");
          userPending.append(makeEl("div", pendingAdaptSession.prompt));
          nodes.push(userPending);
        }
        if (isLiveHere && Array.isArray(adaptRun.steeredMessages)) {
          for (const steeredText of adaptRun.steeredMessages) {
            const steeredBubble = makeEl("div", "", "chat-msg chat-msg-user");
            steeredBubble.append(makeEl("div", steeredText));
            steeredBubble.append(makeEl("span", L("Steered", "已插话"), "chat-steered-tag"));
            nodes.push(steeredBubble);
          }
        }
        if (nbActivity) {
          const actEl = buildActivityElement(nbActivity, isLiveHere);
          if (actEl) nodes.push(actEl);
        }
        if (errEntry) {
          const errBubble = makeEl("div", "", "chat-msg chat-msg-error");
          errBubble.append(makeEl("div", errEntry.message));
          if (errEntry.code === "pi_model_not_configured") {
            const cfgBtn = makeEl("button", L("Model Settings", "模型配置"), "small btn-open-pi-config-inline");
            cfgBtn.type = "button";
            cfgBtn.addEventListener("click", () => setPiConfigOpen(true));
            errBubble.append(cfgBtn);
          }
          nodes.push(errBubble);
        }
        thread.replaceChildren(...nodes);
        for (const cls of [".chat-activity-list", ".chat-activity-stream"]) {
          for (const el of thread.querySelectorAll(cls)) {
            el.scrollTop = el.scrollHeight;
          }
        }
        thread.scrollTop = thread.scrollHeight;
        return;
      }

      const nb = activeNotebook;
      if (badge) {
        badge.textContent = nb ? L(`Session: ${nb.title || nb.id}`, `会话：${nb.title || nb.id}`) : L("Global Session", "全局会话");
        badge.title = nb
          ? L(
              `Pi session bound to "${nb.title || nb.id}", synced automatically to Google Drive`,
              `当前 Pi 会话绑定到 Notebook「${nb.title || nb.id}」，自动同步至 Google Drive`
            )
          : L("No Notebook selected; using global Pi session", "未选择 Notebook，当前使用全局 Pi 会话");
      }
      const history = nb ? (Array.isArray(nb.chat_history) ? nb.chat_history : []) : globalChatHistory;
      const errKey = nb?.id || "__global__";
      const errEntry = chatErrorsByNb.get(errKey) || null;
      const nbActivity = piActivityByNb.get(errKey) || null;
      const runHere = getPiRun(errKey);
      const isLiveHere = Boolean(runHere?.running);
      const showActivity = Boolean(nbActivity && (isLiveHere || (Array.isArray(nbActivity.events) && nbActivity.events.length > 0)));

      if (history.length === 0 && !errEntry && !isLiveHere && !showActivity) {
        thread.replaceChildren(
          makeEl(
            "p",
            nb ? L("Describe a change or paste a model URL", "描述需求或粘贴链接") : L("Find models, create Notebooks, or inspect runtime logs", "找模型、建项目或查运行时日志"),
            "chat-empty"
          )
        );
        return;
      }

      const nodes = [];
      for (const msg of history) {
        if (!msg || typeof msg !== "object") continue;
        const isUser = msg.role === "user";
        const bubble = makeEl("div", "", isUser ? "chat-msg chat-msg-user" : "chat-msg chat-msg-assistant");
        bubble.append(makeEl("div", String(msg.content || "")));
        if (!isUser && msg.updated_notebook) {
          bubble.append(makeEl("span", L("Updated", "已更新"), "chat-updated-tag"));
        }
        nodes.push(bubble);
      }

      if (isLiveHere && runHere) {
        if (runHere.pendingPrompt) {
          const last = history[history.length - 1];
          if (!last || last.role !== "user" || last.content !== runHere.pendingPrompt) {
            const userPending = makeEl("div", "", "chat-msg chat-msg-user");
            userPending.append(makeEl("div", runHere.pendingPrompt));
            nodes.push(userPending);
          }
        }
        for (const steeredText of runHere.steeredMessages || []) {
          const steeredBubble = makeEl("div", "", "chat-msg chat-msg-user");
          steeredBubble.append(makeEl("div", steeredText));
          steeredBubble.append(makeEl("span", L("Steered", "已插话"), "chat-steered-tag"));
          nodes.push(steeredBubble);
        }
      }

      if (showActivity) {
        const actEl = buildActivityElement(nbActivity, isLiveHere);
        if (actEl) nodes.push(actEl);
      }

      if (errEntry) {
        const errBubble = makeEl("div", "", "chat-msg chat-msg-error");
        errBubble.append(makeEl("div", errEntry.message));
        if (errEntry.code === "pi_model_not_configured") {
          const cfgBtn = makeEl("button", L("Model Settings", "模型配置"), "small btn-open-pi-config-inline");
          cfgBtn.type = "button";
          cfgBtn.addEventListener("click", () => setPiConfigOpen(true));
          errBubble.append(cfgBtn);
        }
        nodes.push(errBubble);
      }

      thread.replaceChildren(...nodes);
      for (const cls of [".chat-activity-list", ".chat-activity-stream"]) {
        for (const el of thread.querySelectorAll(cls)) {
          el.scrollTop = el.scrollHeight;
        }
      }
      thread.scrollTop = thread.scrollHeight;
    }

    function canSteerCurrentSession() {
      const curKey = getCurrentChatSessionKey();
      return Boolean(getPiRun(curKey)?.running);
    }

    function syncChatComposerState() {
      const sendBtn = $("btn-chat-send");
      const stopBtn = $("btn-chat-stop");
      const inputEl = $("chat-input");
      const loadingEl = $("chat-loading");
      const curKey = getCurrentChatSessionKey();
      const curRun = getPiRun(curKey);
      const busyHere = Boolean(curRun?.running);
      const abortingHere = Boolean(curRun?.aborting);
      const steeringHere = Boolean(curRun?.steering);
      if (loadingEl) {
        loadingEl.hidden = !busyHere;
        loadingEl.textContent = abortingHere
          ? L("Stopping Pi Agent…", "正在停止 Pi Agent…")
          : L("Pi is working…", "Pi 处理中…");
      }
      if (sendBtn) {
        if (busyHere) {
          sendBtn.textContent = L("Steer", "插话");
          sendBtn.disabled = steeringHere || abortingHere;
          sendBtn.title = L(
            "Inject message mid-run to steer Pi Agent",
            "在当前执行中立即插入消息，引导 Pi Agent 调整方向"
          );
        } else {
          sendBtn.textContent = L("Send", "发送");
          sendBtn.disabled = false;
          sendBtn.title = "";
        }
      }
      if (stopBtn) {
        stopBtn.hidden = !busyHere;
        stopBtn.disabled = !busyHere || abortingHere;
      }
      if (inputEl) {
        inputEl.placeholder = busyHere
          ? L("Send a mid-run message to steer Pi…", "执行中可直接输入消息插话引导 Pi…")
          : L("Ask Pi, or paste text/image/file…", "输入消息，或粘贴图片/文件…");
      }
      if ($("btn-chat-reset")) {
        $("btn-chat-reset").disabled = busyHere;
      }
      if ($("chat-chips")) {
        for (const chip of $("chat-chips").querySelectorAll("button")) {
          chip.disabled = busyHere;
        }
      }
    }

    async function steerChatMessage(rawMessage, { attachments = [], mode = "steer" } = {}) {
      const message = String(rawMessage || "").trim();
      const attList = Array.isArray(attachments) ? attachments : [];
      const curKey = getCurrentChatSessionKey();
      const curRun = getPiRun(curKey);
      if ((!message && attList.length === 0) || !curRun?.running || curRun.steering) return false;
      const attNames = attList.map((a) => a.name).filter(Boolean);
      const displayMsg = attNames.length > 0
        ? (message ? `${message}\n[Attachments: ${attNames.join(", ")}]` : `[Attachments: ${attNames.join(", ")}]`)
        : message;
      curRun.steering = true;
      syncChatComposerState();
      try {
        const body = {
          message,
          mode,
          locale: getLocale(),
          notebook_id: getPiSessionTargetNotebookId(curKey),
        };
        if (attList.length > 0) {
          body.attachments = attList.map(({ name, mime, base64 }) => ({ name, mime, base64 }));
        }
        await api("pi/steer", "POST", body);
        curRun.steeredMessages.push(displayMsg);
        renderChatThread();
        notice(L("Injected message into active Pi run", "已向正在执行的 Pi 插入消息"));
        return true;
      } catch (err) {
        if (err && err.code === "pi_not_running" && !isSessionBusy(curKey)) {
          curRun.steering = false;
          syncChatComposerState();
          await sendChatMessage(message, { attachments: attList });
          return true;
        }
        notice(L(`Failed to steer Pi: ${formatError(err)}`, `中途插话失败：${formatError(err)}`), true);
        return false;
      } finally {
        curRun.steering = false;
        syncChatComposerState();
      }
    }

    async function sendChatMessage(
      rawMessage,
      { jobId = null, fetchModelDocs = false, attachments = [], notebookId = undefined } = {}
    ) {
      const message = String(rawMessage || "").trim();
      const attList = Array.isArray(attachments) ? attachments : [];
      const targetId = notebookId !== undefined ? notebookId : activeNotebook?.id || null;
      const errKey = targetId || "__global__";
      if ((!message && attList.length === 0) || isSessionBusy(errKey)) return null;
      if (notebookId === undefined) {
        viewingAdaptSession = false;
        if (!isSessionBusy("__auto_adapt__")) {
          pendingAdaptSession = null;
        }
      }

      const attNames = attList.map((a) => a.name).filter(Boolean);
      const displayMsg = attNames.length > 0
        ? (message ? `${message}\n[Attachments: ${attNames.join(", ")}]` : `[Attachments: ${attNames.join(", ")}]`)
        : message;

      chatErrorsByNb.delete(errKey);
      startPiActivity(displayMsg, errKey);
      try {
        const body = {
          message,
          locale: getLocale(),
          auto_gpu_test: isPiAutoGpuTestEnabled(),
        };
        if (jobId) body.job_id = jobId;
        if (fetchModelDocs) body.fetch_model_docs = true;
        if (attList.length > 0) {
          body.attachments = attList.map(({ name, mime, base64 }) => ({ name, mime, base64 }));
        }

        const endpoint = targetId
          ? `notebooks/${encodeURIComponent(targetId)}/chat`
          : "pi/chat";
        const res = await api(endpoint, "POST", body);

        if (res?.drive_sync) {
          renderDriveSyncStatus(res.drive_sync);
        }

        if (Array.isArray(res?.notebooks)) {
          notebooks = res.notebooks;
        }

        if (!targetId) {
          globalChatHistory = [
            ...globalChatHistory,
            { role: "user", content: displayMsg },
            {
              role: "assistant",
              content: String(res?.assistant_message || ""),
              updated_notebook: Boolean(res?.updated),
            },
          ].slice(-40);
        }

        const switchedId =
          (Array.isArray(res?.created_notebook_ids) && res.created_notebook_ids.length > 0
            ? res.created_notebook_ids[res.created_notebook_ids.length - 1]
            : null) ||
          res?.active_notebook_id ||
          targetId;

        if (res?.notebook) {
          if (Array.isArray(res.chat_history) && !Array.isArray(res.notebook.chat_history)) {
            res.notebook.chat_history = res.chat_history;
          }
          upsertNotebook(res.notebook);
        }

        await finishPiActivity(errKey, switchedId || errKey);
        const stillViewingTarget =
          (!targetId && !activeNotebook) ||
          (targetId && activeNotebook?.id === targetId) ||
          (switchedId && activeNotebook?.id === switchedId);
        const createdNewFromCurrent =
          Array.isArray(res?.created_notebook_ids) &&
          res.created_notebook_ids.length > 0 &&
          stillViewingTarget;
        if (
          switchedId &&
          notebooks.some((n) => n.id === switchedId) &&
          (createdNewFromCurrent || (activeNotebook?.id === switchedId))
        ) {
          const prevId = activeNotebook?.id;
          const prevGpu = activeNotebook?.recommended_gpu;
          activeNotebook = notebooks.find((n) => n.id === switchedId) || activeNotebook;
          renderNotebookList();
          if (activeNotebook && (activeNotebook.id !== prevId || (res?.updated && activeNotebook.recommended_gpu !== prevGpu))) {
            applyNotebookSpecOptions(activeNotebook);
          }
          renderActiveWorkbench({ preserveValues: activeNotebook?.id === prevId });
        } else {
          if (Array.isArray(res?.chat_history) && activeNotebook?.id === targetId) {
            activeNotebook = { ...activeNotebook, chat_history: res.chat_history };
            upsertNotebook(activeNotebook);
          }
          renderNotebookList();
          renderChatThread();
          syncChatComposerState();
        }
        return res;
      } catch (err) {
        await finishPiActivity(errKey);
        chatErrorsByNb.set(errKey, {
          message: formatError(err),
          code: err.code || null,
        });
        renderChatThread();
        syncChatComposerState();
        notice(formatError(err), true);
        return null;
      } finally {
        if (isSessionBusy(errKey)) {
          piRunsByKey.delete(errKey);
        }
        if (!hasAnyPiRun()) stopPiActivityPoll();
        syncChatComposerState();
      }
    }

    async function maybeAutoDiagnoseRunJob(job) {
      if (destroyed || !job?.id || !job.notebook_id) return;
      if (!isPiAutoDiagnoseEnabled()) return;
      if (!userInitiatedRunJobIds.has(job.id) || autoDiagnosedJobIds.has(job.id)) return;
      const targetNb = notebooks.find((n) => n.id === job.notebook_id) || (activeNotebook?.id === job.notebook_id ? activeNotebook : null);
      const issue = detectJobRunIssues(job, targetNb);
      if (!issue) return;
      if (piStatus && piStatus.available === false) return;

      autoDiagnosedJobIds.add(job.id);
      const nbId = job.notebook_id;
      const nbTitle = targetNb?.title || job.model_label || job.model || nbId;

      if (isSessionBusy(nbId)) {
        setPiAutofixBanner(nbId, {
          kind: "warn",
          text: L(
            `Run Test issue detected (${issue.summary}). Pi Agent is currently busy — click to diagnose when ready.`,
            `检测到执行测试异常（${issue.summary}），当前 Pi Agent 正忙，可在空闲后点击自动诊断修复。`
          ),
          actionLabel: L("Fix with Pi", "交给 Pi 修复"),
          onAction: () => onFixWithPi(job),
        });
        return;
      }

      const startBannerText = L(
        `Run Test issue detected (${issue.summary}). Pi Agent is automatically reading logs and updating the Notebook…`,
        `检测到执行测试异常（${issue.summary}），Pi Agent 正在自动读取运行日志并更新 Notebook…`
      );
      setPiAutofixBanner(nbId, { kind: "info", text: startBannerText });
      if (activeNotebook?.id === nbId) {
        notice(startBannerText);
      }

      const autoGpuEnabled = isPiAutoGpuTestEnabled();
      const prompt =
        issue.kind === "failed"
          ? L(
              `My Run Test (${job.id}) failed with: ${issue.summary}. Automatically inspect the full logs (get_job_logs) and warm runtime if active, diagnose the root cause, update the Notebook to fix it, and run verify_notebook.`,
              `我刚才点击执行测试（任务 ${job.id}）失败：${issue.summary}。请自动读取完整运行日志（get_job_logs）并结合当前保活环境排查根因，更新 Notebook 修复问题并完成 verify_notebook 校验。`
            )
          : L(
              `My Run Test (${job.id}) finished with anomalies: ${issue.summary}. Automatically inspect the full logs (get_job_logs) and artifacts, diagnose the root cause, update the Notebook to fix it, and run verify_notebook.`,
              `我刚才点击执行测试（任务 ${job.id}）虽结束但检测到异常：${issue.summary}。请自动读取完整运行日志（get_job_logs）排查根因，更新 Notebook 修复问题并完成 verify_notebook 校验。`
            );

      const res = await sendChatMessage(prompt, { jobId: job.id, notebookId: nbId });
      if (destroyed) return;
      const hasFocus = typeof document.hasFocus === "function" ? document.hasFocus() : true;
      const awayFromWindow = Boolean(document.hidden) || !hasFocus;
      const awayFromNotebook = activeNotebook?.id !== nbId;

      if (res?.updated) {
        const doneText = autoGpuEnabled
          ? L(
              `Pi Agent detected an issue in Run Test and automatically updated "${nbTitle}". Check the Pi Agent reply on the right or re-run Run Test.`,
              `Pi Agent 已根据本次执行测试日志自动发现问题并更新了「${nbTitle}」，请在右侧查看修复说明或重新执行测试。`
            )
          : L(
              `Pi Agent detected an issue in Run Test and updated "${nbTitle}" (Auto GPU Test is off — click Reload Service / Run Test to verify).`,
              `Pi Agent 已根据本次执行测试日志自动更新了「${nbTitle}」（已关闭自动 GPU 实测，请手动点击重新加载或执行测试验证）。`
            );
        setPiAutofixBanner(nbId, { kind: "ok", text: doneText });
        notice(doneText);
        if (awayFromWindow || awayFromNotebook) {
          showGlobalServicePopup(job, {
            title: L("Notebook Auto-Updated", "Notebook 已自动更新"),
            subtitle: L(`${nbTitle} updated by Pi Agent`, `Pi Agent 已自动更新 ${nbTitle}`),
            bodyText: doneText,
            awayFromWindow,
          });
        }
      } else if (res) {
        const infoText = L(
          "Pi Agent finished inspecting the Run Test logs. See the analysis in the Pi Agent pane.",
          "Pi Agent 已完成本次执行测试日志分析，请在右侧 Pi 会话窗口查看结论。"
        );
        setPiAutofixBanner(nbId, { kind: "info", text: infoText });
        if (activeNotebook?.id === nbId) {
          notice(infoText);
        }
      } else {
        setPiAutofixBanner(nbId, null);
      }
    }

    onFixWithPi = (job) => {
      if (!job?.id) return;
      return sendChatMessage(
        L("Analyze this Colab run error and fix the script and dependencies.", "分析这次 Colab 运行报错并修复脚本和依赖。"),
        { jobId: job.id, notebookId: job.notebook_id || activeNotebook?.id || null }
      );
    };

    function renderActiveWorkbench({ preserveValues = false } = {}) {
      renderActiveNotebookHeader();
      renderDynamicInputs(activeNotebook, { preserveValues });
      syncScriptDrawer(activeNotebook);
      renderPiAutofixBanner();
      renderJobArea();
      updateApiDrawer();
      renderChatThread();
      syncChatComposerState();
    }

    async function selectNotebook(nbId, { fetchFresh = false } = {}) {
      viewingAdaptSession = false;
      if (!isSessionBusy("__auto_adapt__")) {
        pendingAdaptSession = null;
      }
      const found = notebooks.find((item) => item.id === nbId) || null;
      const changed = activeNotebook?.id !== found?.id;
      activeNotebook = found;
      if (changed) {
        selectedJobId = null;
      }
      if (localStore && found?.id) {
        try {
          localStore.setItem("panelActiveNotebookId", found.id);
        } catch {
          // Ignore storage error
        }
      }
      renderNotebookList();
      if (found) {
        applyNotebookSpecOptions(found);
      }
      renderActiveWorkbench({ preserveValues: !changed });
      syncChatComposerState();
      if (changed && found?.id) {
        const activeJobForFound = jobsList.find((j) => j.notebook_id === found.id && isJobActive(j));
        if (activeJobForFound) {
          scheduleJobPoll(activeJobForFound.id);
        }
      }

      if (fetchFresh && found?.id) {
        const targetId = found.id;
        try {
          const data = await api(`notebooks/${encodeURIComponent(targetId)}`);
          if (data?.notebook) {
            upsertNotebook(data.notebook);
            if (activeNotebook?.id === targetId) {
              activeNotebook = data.notebook;
              renderNotebookList();
              applyNotebookSpecOptions(activeNotebook);
              renderActiveWorkbench({ preserveValues: true });
            }
          }
        } catch (err) {
          notice(L(`Failed to load Notebook: ${formatError(err)}`, `加载 Notebook 失败：${formatError(err)}`), true);
        }
      }
      if (changed && found?.id) {
        await maybeAutoRefreshDriveAuth();
      }
    }

    async function refreshNotebooks() {
      const data = await api("notebooks");
      notebooks = Array.isArray(data?.notebooks) ? data.notebooks : [];
      if (activeNotebook && notebooks.some((n) => n.id === activeNotebook.id)) {
        activeNotebook = notebooks.find((n) => n.id === activeNotebook.id);
      } else {
        const savedId = localStore ? localStore.getItem("panelActiveNotebookId") : null;
        const preferred = savedId ? notebooks.find((n) => n.id === savedId) : null;
        activeNotebook = preferred || notebooks[0] || null;
      }
      renderNotebookList();
      if (activeNotebook) {
        applyNotebookSpecOptions(activeNotebook);
      }
      renderActiveWorkbench({ preserveValues: false });
    }

    async function refreshJobs() {
      const data = await api("jobs");
      const list = Array.isArray(data?.jobs) ? data.jobs : [];
      for (const item of list) {
        observeJobStatus(item);
      }
      jobsList = list;
      renderJobArea();
      renderNotebookList();
    }

    async function tryAutoUiSession() {
      const reply = await requestJson("/api/ui-session", { method: "POST", omitAuth: true });
      if (!reply?.session) {
        throw new Error(L("Auto-unlock did not return a valid session", "自动解锁未返回有效会话"));
      }
      token = reply.session;
      sessionStorage.setItem("panelSession", token);
    }

    async function unlock({ allowAutoRecover = false } = {}) {
      try {
        await refreshNotebooks();
        $("unlock").hidden = true;
        $("controls").hidden = false;
        $("runtime-group").hidden = false;
        rememberAttempt(loginAttempt);
        await Promise.all([
          refreshSettings(),
          refreshPiStatus(),
          refreshJobs(),
          refreshRuntime(false),
          loadAccountStatus(),
          syncActivePiActivity(),
        ]);
        await maybeAutoRefreshDriveAuth();
        void refreshNetworkStatus({ force: false, silent: true });
        scheduleNetPoll();
      } catch (err) {
        if (allowAutoRecover && err.status === 401) {
          token = "";
          sessionStorage.removeItem("panelSession");
          try {
            await tryAutoUiSession();
            await unlock({ allowAutoRecover: false });
            return;
          } catch (recoverErr) {
            setLockedState(formatError(recoverErr));
            return;
          }
        }
        setLockedState(formatError(err));
      }
    }

    let bgPollTick = 0;

    function hasActiveRuntimeActivity() {
      if (getWarmRuntime(runtimeState)) return true;
      if (Number(accountInfo?.usage?.assignments_count || 0) > 0) return true;
      if (Number(accountInfo?.usage?.consumption_rate_hourly || 0) > 0) return true;
      if (Array.isArray(accountInfo?.active_assignments) && accountInfo.active_assignments.length > 0) {
        return true;
      }
      return jobsList.some((j) => isJobActive(j));
    }

    function scheduleBgPoll() {
      if (destroyed) return;
      bgPollTimer = scheduleTimeout(async () => {
        if (destroyed) return;
        try {
          if (token && !$("controls").hidden) {
            bgPollTick += 1;
            const tasks = [refreshJobs(), refreshRuntime(false)];
            const settingsPollEvery = lastDriveSyncInfo && lastDriveSyncInfo.ok === false ? 4 : 20;
            if (bgPollTick % settingsPollEvery === 0) {
              tasks.push(refreshSettings());
            }
            if (accountInfo?.connected || accountNetworkDegraded) {
              const refreshEvery = accountNetworkDegraded ? 3 : hasActiveRuntimeActivity() ? 5 : 10;
              if (bgPollTick % refreshEvery === 0) {
                tasks.push(refreshAccountQuiet());
              }
            }
            await Promise.all(tasks);
            bgPollFailCount = 0;
            if (transientConnNoticeShown) {
              transientConnNoticeShown = false;
              notice("");
            }
            renderAccountAndCuEta();
          }
        } catch (err) {
          bgPollFailCount += 1;
          if (bgPollFailCount >= 3) {
            transientConnNoticeShown = true;
            notice(
              L(
                `Lost connection to local server, reconnecting… (${formatError(err)})`,
                `与本机服务连接暂时中断，正在自动重连…（${formatError(err)}）`
              ),
              true
            );
          }
        }
        scheduleBgPoll();
      }, 3000);
    }

    // --- Event Listeners (Slice 3) ---

    if ($("btn-locale")) {
      $("btn-locale").addEventListener("click", () => {
        localeUserToggled = true;
        const next = getLocale() === "zh" ? "en" : "zh";
        applyLocale(next, { persistLocal: true, persistRemote: true, rerender: true });
      });
    }

    $("btn-settings").addEventListener("click", () => {
      setSettingsOpen($("settings-panel").hidden);
    });

    async function unlockWithPrimaryKey(rawKey) {
      const primary = String(rawKey || "").trim();
      if (!primary) {
        throw new Error(L("Please paste the API key first", "请先粘贴访问密钥"));
      }
      const { ticket } = await api("browser-ticket", "POST", undefined, primary);
      const claimed = await api("browser-claim", "POST", undefined, ticket);
      token = claimed.session;
      sessionStorage.setItem("panelSession", token);
      notice(L("Unlocked", "已解锁"));
      await unlock();
    }

    if ($("key-form")) {
      $("key-form").addEventListener("submit", async (e) => {
        e.preventDefault();
        try {
          await unlockWithPrimaryKey($("key-input")?.value || "");
          if ($("key-input")) $("key-input").value = "";
        } catch (err) {
          notice(formatError(err), true);
        }
      });
    }

    $("keyfile").addEventListener("change", async (e) => {
      try {
        const file = e.target.files[0];
        if (!file || file.size > 256) {
          throw new Error(L("Invalid key file", "无效的密钥文件"));
        }
        await unlockWithPrimaryKey(await file.text());
      } catch (err) {
        notice(formatError(err), true);
      } finally {
        $("keyfile").value = "";
      }
    });

    $("desktop").addEventListener("click", async () => {
      try {
        await requestJson("/ui/open", { method: "POST", omitAuth: true });
        notice(L("Opened in local browser", "已在本机浏览器打开"));
      } catch (err) {
        notice(formatError(err), true);
      }
    });

    $("retry-unlock").addEventListener("click", async () => {
      try {
        await tryAutoUiSession();
        notice("");
        await unlock();
      } catch (err) {
        setLockedState(formatError(err));
      }
    });

    $("detect").addEventListener("click", () => refreshAccount());

    if ($("net-live-bar")) {
      $("net-live-bar").addEventListener("click", async () => {
        await refreshNetworkStatus({ force: true, silent: false });
      });
    }

    async function startGoogleLogin() {
      const tab = window.open("about:blank", "_blank");
      if (!tab) {
        notice(L("Please allow pop-ups in your browser", "请允许浏览器弹出新标签页"), true);
        return;
      }
      tab.opener = null;
      const page = tab.document;
      if (page?.body) {
        page.title = L("Google Authorization", "Google 授权");
        const message = page.createElement("p");
        message.textContent = L("Redirecting to Google authorization…", "正在跳转 Google 授权…");
        page.body.replaceChildren(message);
      }
      $("login").disabled = true;
      $("btn-connect-google-banner").disabled = true;
      $("code").value = "";
      try {
        const reply = await api("login/start", "POST");
        if (tab.closed) {
          await api("login/cancel", "POST", { attempt: reply.attempt });
          notice(L("Authorization cancelled", "已取消授权"));
          return;
        }
        const safeUrl = validateGoogleAuthUrl(reply.url);
        if (!safeUrl || new URL(safeUrl).origin !== "https://accounts.google.com") {
          throw new Error(L("Refused to open non-Google authorization URL", "拒绝打开非 Google 官方授权地址"));
        }
        rememberAttempt(reply.attempt);
        tab.location.replace(safeUrl);
        notice(L("Complete sign-in in the new tab and paste the authorization code", "请在新标签页完成授权并粘贴授权码"));
      } catch (err) {
        const msg = formatError(err);
        if (page?.body) {
          const errEl = page.createElement("p");
          errEl.textContent = msg;
          page.body.replaceChildren(errEl);
        }
        notice(msg, true);
      } finally {
        $("login").disabled = false;
        $("btn-connect-google-banner").disabled = false;
      }
    }

    $("login").addEventListener("click", startGoogleLogin);
    $("btn-connect-google-banner").addEventListener("click", startGoogleLogin);

    $("cancel-login").addEventListener("click", async () => {
      try {
        await api("login/cancel", "POST", { attempt: loginAttempt });
        rememberAttempt("");
        $("code").value = "";
        notice(L("Authorization cancelled", "已取消授权"));
      } catch (err) {
        notice(formatError(err), true);
      }
    });

    $("code-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const code = $("code").value.trim();
      $("code").value = "";
      try {
        const res = await api("login/finish", "POST", { code, attempt: loginAttempt });
        rememberAttempt("");
        if (res?.drive_sync) {
          renderDriveSyncStatus(res.drive_sync);
        }
        notice(L("Google account connected", "已关联 Google 账号"));
        await Promise.all([refreshAccount(), refreshSettings(), refreshPiStatus(), refreshNotebooks()]);
      } catch (err) {
        notice(formatError(err), true);
        if ([401, 403, 410].includes(err.status)) {
          rememberAttempt("");
        }
      }
    });

    $("btn-drive-pull").addEventListener("click", async () => {
      $("btn-drive-pull").disabled = true;
      try {
        const res = await api("drive/pull", "POST", {});
        renderDriveSyncStatus({
          ok: res?.ok !== false,
          synced_at: res?.synced_at || null,
          error: res?.error || null,
        });
        await Promise.all([
          refreshSettings(),
          refreshPiStatus(),
          refreshNotebooks(),
          !$("pi-config-panel").hidden ? loadPiCatalog() : Promise.resolve(),
        ]);
        const nbCount = res?.pulled_notebooks ?? 0;
        notice(L(`Drive synced · ${nbCount} Notebooks`, `Drive 已同步 · Notebooks ${nbCount}`));
      } catch (err) {
        const msg = formatError(err);
        renderDriveSyncStatus({ ok: false, error: msg, code: err.code || null, detail: err.detail || null });
        if (err.code !== "drive_api_not_enabled") {
          notice(L(`Drive sync failed: ${msg}`, `同步 Drive 失败：${msg}`), true);
        }
      } finally {
        $("btn-drive-pull").disabled = false;
      }
    });

    $("settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("btn-save-settings").disabled = true;
      const dir = $("drive-cache-dir").value.trim() || DEFAULT_DRIVE_CACHE_DIR;
      const body = {
        keep_alive_seconds: Number($("setting-keep-alive").value),
        use_drive_cache: $("setting-use-drive-cache").checked,
        save_outputs_to_drive: $("setting-save-outputs-to-drive") ? $("setting-save-outputs-to-drive").checked : true,
        drive_cache_dir: dir,
        ui_locale: getLocale(),
      };
      const hfVal = $("hf-key").value.trim();
      if (hfVal) {
        body.hf_token = hfVal;
      }
      try {
        const res = await api("settings", "PUT", body);
        $("hf-key").value = "";
        if (res?.settings) {
          applyStudioSettings({ ...res.settings, updated_at: res.settings.updated_at || "saved" });
        }
        if (res?.drive_sync) {
          renderDriveSyncStatus(res.drive_sync);
        }
        savePrefs();
        if (res?.drive_sync && res.drive_sync.ok === false && res.drive_sync.error) {
          notice(
            L(
              `Settings saved locally, but Drive sync failed: ${res.drive_sync.error}`,
              `设置已保存本地，但 Drive 同步失败：${res.drive_sync.error}`
            ),
            true
          );
        } else {
          notice(L("Settings saved", "设置已保存"));
        }
      } catch (err) {
        notice(L(`Failed to save settings: ${formatError(err)}`, `保存设置失败：${formatError(err)}`), true);
      } finally {
        $("btn-save-settings").disabled = false;
      }
    });

    $("save-hf").addEventListener("click", async () => {
      const value = $("hf-key").value;
      $("hf-key").value = "";
      try {
        await api("models/token", "POST", { token: value });
        notice(L("HF token saved", "HF 令牌已保存"));
      } catch (err) {
        notice(L(`Failed to save HF token: ${formatError(err)}`, `保存 HF 令牌失败：${formatError(err)}`), true);
      }
    });

    async function persistStudioSettingsQuiet(patch) {
      if (!token) return;
      try {
        const res = await api("settings", "PUT", patch);
        if (res?.drive_sync) {
          renderDriveSyncStatus(res.drive_sync);
        }
      } catch {
        // Best-effort real-time sync; settings panel & background reconciler remain authoritative
      }
    }

    $("drive-cache-dir").addEventListener("change", () => {
      savePrefs();
      updateApiDrawer();
      const dir = $("drive-cache-dir").value.trim();
      if (dir) persistStudioSettingsQuiet({ drive_cache_dir: dir });
    });
    $("keep-alive").addEventListener("change", async () => {
      savePrefs();
      updateApiDrawer();
      const ka = Number($("keep-alive").value);
      $("warm-keep-alive").value = String(ka);
      $("setting-keep-alive").value = String(ka);
      persistStudioSettingsQuiet({ keep_alive_seconds: ka });
      const matchedWarm = getWarmRuntimeForNotebook(runtimeState, activeNotebook);
      const nbActive = Boolean(
        activeNotebook?.id &&
          jobsList.some((j) => j.notebook_id === activeNotebook.id && ["queued", "running", "cancelling"].includes(j.status))
      );
      if (matchedWarm || nbActive) {
        const kaPayload = { keep_alive_seconds: ka };
        if (matchedWarm?.endpoint) kaPayload.endpoint = matchedWarm.endpoint;
        else if (activeNotebook?.id) kaPayload.notebook_id = activeNotebook.id;
        try {
          const data = await api("runtime/keep-alive", "POST", kaPayload);
          runtimeState = data;
          renderRuntime(data);
          notice(
            ka === -1
              ? L("Keep-alive set to Always On", "已切换为一直保活")
              : ka === 0
                ? L("Current runtime released", "已释放当前服务运行时")
                : L(`Keep-alive set to ${Math.round(ka / 60)} min`, `已切换保活时间为 ${Math.round(ka / 60)} 分钟`)
          );
        } catch (err) {
          if (err.code !== "no_warm_runtime") {
            notice(L(`Failed to update keep-alive: ${formatError(err)}`, `更新保活失败：${formatError(err)}`), true);
          }
        }
      }
    });
    $("use-drive-cache").addEventListener("change", () => {
      savePrefs();
      updateApiDrawer();
      const checked = $("use-drive-cache").checked;
      $("setting-use-drive-cache").checked = checked;
      persistStudioSettingsQuiet({ use_drive_cache: checked });
    });
    if ($("setting-use-drive-cache")) {
      $("setting-use-drive-cache").addEventListener("change", () => {
        const checked = $("setting-use-drive-cache").checked;
        $("use-drive-cache").checked = checked;
        savePrefs();
        updateApiDrawer();
        persistStudioSettingsQuiet({ use_drive_cache: checked });
      });
    }
    if ($("setting-save-outputs-to-drive")) {
      $("setting-save-outputs-to-drive").addEventListener("change", () => {
        const checked = $("setting-save-outputs-to-drive").checked;
        savePrefs();
        persistStudioSettingsQuiet({ save_outputs_to_drive: checked });
      });
    }
    $("spec").addEventListener("change", async () => {
      updateApiDrawer();
      renderServiceStatus();
      if (getSelectedReuseEndpoint()) {
        // Reusing an existing GPU is a one-time launch choice; do not overwrite the Notebook's saved recommended_gpu.
        return;
      }
      const autoMode = isAutoGpuSelected();
      const spec = getCurrentSpec();
      if (token && activeNotebook?.id && (autoMode || spec?.accelerator)) {
        const targetId = activeNotebook.id;
        const patch = autoMode
          ? { recommended_gpu: "AUTO", recommended_shape: "SHAPE_STANDARD" }
          : {
              recommended_gpu: spec.accelerator,
              recommended_shape: spec.shape || "SHAPE_STANDARD",
            };
        try {
          const res = await api(`notebooks/${encodeURIComponent(targetId)}`, "PUT", patch);
          if (res?.notebook) {
            upsertNotebook(res.notebook);
            if (activeNotebook?.id === targetId) {
              activeNotebook = res.notebook;
              renderNotebookList();
              syncScriptDrawer(activeNotebook);
            }
          }
          if (res?.drive_sync) {
            renderDriveSyncStatus(res.drive_sync);
          }
        } catch {
          // Non-fatal if offline; selection still applies for current run
        }
      }
    });

    $("runtime-save-keep-alive").addEventListener("click", async () => {
      const ka = Number($("warm-keep-alive").value);
      $("runtime-save-keep-alive").disabled = true;
      try {
        const updated = await api("runtime/keep-alive", "POST", { keep_alive_seconds: ka });
        runtimeState = updated;
        $("keep-alive").value = String(ka);
        $("setting-keep-alive").value = String(ka);
        savePrefs();
        persistStudioSettingsQuiet({ keep_alive_seconds: ka });
        renderRuntime(updated, { showLive: false });
        notice(
          ka === -1
            ? L("Keep-alive set to Always On", "已切换为一直保活")
            : ka === 0
              ? L("Runtime released", "已释放运行时")
              : L(`Keep-alive updated: ${Math.round(ka / 60)} min`, `已更新保活时长：${Math.round(ka / 60)} 分钟`)
        );
      } catch (err) {
        notice(L(`Failed to update keep-alive: ${formatError(err)}`, `更新保活失败：${formatError(err)}`), true);
      } finally {
        $("runtime-save-keep-alive").disabled = false;
      }
    });

    $("runtime-live").addEventListener("click", async () => {
      $("runtime-live").disabled = true;
      try {
        await Promise.all([refreshRuntime(true), refreshAccountQuiet()]);
      } finally {
        $("runtime-live").disabled = false;
      }
    });

    $("runtime-release").addEventListener("click", async () => {
      $("runtime-release").disabled = true;
      try {
        const result = await api("runtime/release", "POST", {});
        notice(result?.message || L("Runtime released", "已释放运行时"));
        await Promise.all([refreshRuntime(false), refreshJobs(), refreshAccountQuiet()]);
      } catch (err) {
        notice(L(`Failed to release runtime: ${formatError(err)}`, `释放运行时失败：${formatError(err)}`), true);
      } finally {
        $("runtime-release").disabled = false;
      }
    });

    $("runtime-cleanup").addEventListener("click", async () => {
      $("runtime-cleanup").disabled = true;
      const box = $("runtime-cleanup-result");
      try {
        const result = await api("runtime/cleanup", "POST", {});
        const released = Array.isArray(result?.released) ? result.released : [];
        const failed = Array.isArray(result?.failed) ? result.failed : [];
        const nodes = [];

        if (released.length > 0) {
          nodes.push(makeEl("p", L(`Released ${released.length}: ${released.join(", ")}`, `已释放 ${released.length}：${released.join(", ")}`), "status-ok"));
        }
        if (failed.length > 0) {
          nodes.push(makeEl("p", L(`Failed to release ${failed.length}:`, `释放失败 ${failed.length}：`), "status-err"));
          const ul = makeEl("ul");
          for (const item of failed) {
            const ep = item?.endpoint || L("Unknown instance", "未知实例");
            const errMsg = formatErrorDetail(item?.error || item?.detail || item);
            ul.append(makeEl("li", `${ep}: ${errMsg}`, "status-err"));
          }
          nodes.push(ul);
        }
        if (released.length === 0 && failed.length === 0) {
          nodes.push(makeEl("p", L("No orphan runtimes found", "无残留运行时"), "status-ok"));
        }

        box.replaceChildren(...nodes);
        box.hidden = false;
        setSettingsOpen(true);

        if (failed.length > 0) {
          notice(
            L(
              `Partial cleanup failure: ${released.length} released, ${failed.length} failed`,
              `清理部分失败：成功 ${released.length}，失败 ${failed.length}`
            ),
            true
          );
        } else if (released.length > 0) {
          notice(L(`Cleaned up ${released.length} orphan runtime(s)`, `已清理 ${released.length} 个残留运行时`));
        } else {
          notice(L("No orphan runtimes found", "无残留运行时"));
        }
        await Promise.all([refreshRuntime(false), refreshAccountQuiet()]);
      } catch (err) {
        const msg = L(`Cleanup failed: ${formatError(err)}`, `清理残留失败：${formatError(err)}`);
        box.replaceChildren(makeEl("p", msg, "status-err"));
        box.hidden = false;
        setSettingsOpen(true);
        notice(msg, true);
      } finally {
        $("runtime-cleanup").disabled = false;
      }
    });

    $("nb-search").addEventListener("input", renderNotebookList);

    async function handleQuickFiles(files) {
      try {
        const added = await addPiAttachments(quickAttachments, files);
        if (added) renderQuickAttachments();
      } catch (err) {
        notice(formatError(err), true);
      }
    }

    if ($("btn-import-ipynb") && $("import-ipynb-input")) {
      $("btn-import-ipynb").title = L(
        "Import a shared .ipynb (or .json) task into Colab Studio",
        "导入他人分享的 .ipynb（或 .json）任务到 Colab Studio"
      );
      $("btn-import-ipynb").addEventListener("click", () => $("import-ipynb-input").click());
      $("import-ipynb-input").addEventListener("change", async (e) => {
        const files = Array.from(e.target?.files || []);
        if (files.length === 0) return;
        const btn = $("btn-import-ipynb");
        btn.disabled = true;
        const imported = [];
        const errors = [];
        let lastDriveSync = null;
        try {
          for (const file of files) {
            try {
              if (Number(file.size || 0) > 4 * 1024 * 1024) {
                throw new Error(L("File exceeds 4 MiB limit", "文件超过 4 MiB 限制"));
              }
              const rawText = typeof file.text === "function"
                ? await file.text()
                : String(file._text ?? "");
              let parsedJson;
              try {
                parsedJson = JSON.parse(rawText);
              } catch {
                throw new Error(L("Invalid JSON / .ipynb syntax", "文件内容不是有效的 JSON / .ipynb 格式"));
              }
              const res = await api("notebooks/import", "POST", parsedJson);
              const created = res?.notebook || null;
              if (created?.id) {
                upsertNotebook(created);
                imported.push(created);
              }
              if (res?.drive_sync) {
                lastDriveSync = res.drive_sync;
              }
            } catch (fileErr) {
              errors.push(`${file.name || "file"}: ${formatError(fileErr)}`);
            }
          }
          if (lastDriveSync) {
            renderDriveSyncStatus(lastDriveSync);
          }
          if (imported.length > 0) {
            const latest = imported[imported.length - 1];
            renderNotebookList();
            await selectNotebook(latest.id);
          }
          if (imported.length > 0 && errors.length === 0) {
            const msg = imported.length === 1
              ? L(`Imported "${imported[0].title}"`, `已导入任务「${imported[0].title}」`)
              : L(`Imported ${imported.length} tasks`, `已导入 ${imported.length} 个任务`);
            notice(msg);
          } else if (imported.length > 0 && errors.length > 0) {
            notice(
              L(
                `Imported ${imported.length} task(s), ${errors.length} failed: ${errors.join("; ")}`,
                `已导入 ${imported.length} 个任务，${errors.length} 个失败：${errors.join("；")}`
              ),
              true
            );
          } else if (errors.length > 0) {
            notice(L(`Import failed: ${errors.join("; ")}`, `导入任务失败：${errors.join("；")}`), true);
          }
        } finally {
          btn.disabled = false;
          $("import-ipynb-input").value = "";
        }
      });
    }

    if ($("btn-quick-attach") && $("quick-attach-input")) {
      $("btn-quick-attach").addEventListener("click", () => $("quick-attach-input").click());
      $("quick-attach-input").addEventListener("change", async (e) => {
        await handleQuickFiles(e.target.files);
        $("quick-attach-input").value = "";
      });
    }

    $("quick-input").addEventListener("paste", async (e) => {
      if (e.defaultPrevented) return;
      const files = extractFilesFromClipboard(e.clipboardData);
      if (files.length === 0) return;
      e.preventDefault();
      await handleQuickFiles(files);
    });

    if ($("quick-create-box")) {
      $("quick-create-box").addEventListener("paste", async (e) => {
        if (e.defaultPrevented) return;
        const files = extractFilesFromClipboard(e.clipboardData);
        if (files.length === 0) return;
        e.preventDefault();
        await handleQuickFiles(files);
      });
      $("quick-create-box").addEventListener("dragover", (e) => {
        e.preventDefault();
        $("quick-create-box").classList.add("drop-active");
      });
      $("quick-create-box").addEventListener("dragleave", () => {
        $("quick-create-box").classList.remove("drop-active");
      });
      $("quick-create-box").addEventListener("drop", async (e) => {
        e.preventDefault();
        $("quick-create-box").classList.remove("drop-active");
        const files = extractFilesFromClipboard(e.dataTransfer);
        if (files.length > 0) {
          await handleQuickFiles(files);
        }
      });
    }

    $("btn-auto-adapt").addEventListener("click", async () => {
      const rawInput = ($("quick-input").value || "").trim();
      const classified = rawInput ? classifyQuickInput(rawInput) : null;
      const attList = [...quickAttachments];
      if (!classified && attList.length === 0) {
        showQuickStatus(L("Enter a model URL, prompt, or attach a file", "请输入模型地址、需求或粘贴附件"), true);
        return;
      }
      const adaptKey = "__auto_adapt__";
      if (isSessionBusy(adaptKey)) return;
      const attNames = attList.map((a) => a.name).filter(Boolean);
      const labelTitle = rawInput || attNames.join(", ");
      chatErrorsByNb.delete(adaptKey);
      piActivityByNb.delete(adaptKey);
      pendingAdaptSession = {
        key: adaptKey,
        title: labelTitle,
        prompt: L(`Auto-adapt: ${labelTitle}`, `自动适配：${labelTitle}`),
      };
      viewingAdaptSession = true;
      $("btn-auto-adapt").disabled = true;
      $("btn-new-blank").disabled = true;
      showQuickStatus(L("Adapting…", "适配中…"));
      startPiActivity(L(`Auto-adapt: ${labelTitle}`, `自动适配：${labelTitle}`), adaptKey);
      try {
        const reqPayload = classified
          ? { ...classified.payload, locale: getLocale(), auto_gpu_test: isPiAutoGpuTestEnabled() }
          : { auto_adapt: true, prompt: "", locale: getLocale(), auto_gpu_test: isPiAutoGpuTestEnabled() };
        if (attList.length > 0) {
          reqPayload.attachments = attList.map(({ name, mime, base64 }) => ({ name, mime, base64 }));
        }
        const res = await api("notebooks", "POST", reqPayload);
        const nb = res?.notebook;
        if (!nb) throw new Error(L("No valid Notebook returned", "未返回有效 Notebook"));
        const wasViewingAdapt = viewingAdaptSession;
        await finishPiActivity(adaptKey, nb.id);
        pendingAdaptSession = null;
        viewingAdaptSession = false;
        if (res.cached) {
          piActivityByNb.delete(nb.id);
        }
        if (Array.isArray(res.notebooks)) {
          notebooks = res.notebooks;
        }
        upsertNotebook(nb);
        $("quick-input").value = "";
        quickAttachments = [];
        renderQuickAttachments();
        if (wasViewingAdapt || !activeNotebook) {
          await selectNotebook(nb.id, { fetchFresh: false });
        } else {
          renderNotebookList();
        }
        if (res.cached) {
          showQuickStatus(L("Cache hit — reused existing Notebook", "已命中历史缓存，直接复用"));
          notice(L("Cache hit — reused existing Notebook", "已命中历史缓存，直接复用"));
        } else {
          showQuickStatus("");
          notice(L(`Created: ${nb.title || nb.id}`, `已创建：${nb.title || nb.id}`));
        }
      } catch (err) {
        await finishPiActivity(adaptKey, adaptKey);
        const msg = formatError(err);
        showQuickStatus(msg, true);
        notice(L(`Auto-adapt failed: ${msg}`, `自动适配失败：${msg}`), true);
        chatErrorsByNb.set(adaptKey, { message: msg, code: err.code || null });
        renderChatThread();
        if (err.code === "pi_model_not_configured") {
          await setPiConfigOpen(true);
        }
      } finally {
        if (isSessionBusy(adaptKey)) {
          piRunsByKey.delete(adaptKey);
        }
        if (!hasAnyPiRun()) stopPiActivityPoll();
        syncChatComposerState();
        $("btn-auto-adapt").disabled = false;
        $("btn-new-blank").disabled = false;
      }
    });

    $("btn-new-blank").addEventListener("click", async () => {
      const rawTitle = ($("quick-input").value || "").trim();
      $("btn-new-blank").disabled = true;
      $("btn-auto-adapt").disabled = true;
      showQuickStatus("");
      try {
        const res = await api("notebooks", "POST", {
          title: rawTitle || L("Untitled Notebook", "未命名 Notebook"),
          auto_adapt: false,
        });
        const nb = res?.notebook;
        if (!nb) throw new Error(L("No valid Notebook returned", "未返回有效 Notebook"));
        upsertNotebook(nb);
        $("quick-input").value = "";
        await selectNotebook(nb.id, { fetchFresh: false });
        notice(L(`Created: ${nb.title || nb.id}`, `已新建：${nb.title || nb.id}`));
      } catch (err) {
        notice(L(`Create failed: ${formatError(err)}`, `新建失败：${formatError(err)}`), true);
      } finally {
        $("btn-new-blank").disabled = false;
        $("btn-auto-adapt").disabled = false;
      }
    });

    $("btn-delete-nb").addEventListener("click", async () => {
      if (!activeNotebook?.id) return;
      const target = activeNotebook;
      if (
        typeof window.confirm === "function" &&
        !window.confirm(L(`Delete "${target.title || target.id}"?`, `删除「${target.title || target.id}」？`))
      ) {
        return;
      }
      $("btn-delete-nb").disabled = true;
      try {
        await api(`notebooks/${encodeURIComponent(target.id)}`, "DELETE");
        notebooks = notebooks.filter((item) => item.id !== target.id);
        activeNotebook = notebooks[0] || null;
        selectedJobId = null;
        renderNotebookList();
        if (activeNotebook) {
          selectRecommendedSpec(activeNotebook.recommended_gpu, activeNotebook.recommended_shape);
        }
        renderActiveWorkbench({ preserveValues: false });
        notice(L("Notebook deleted", "已删除 Notebook"));
      } catch (err) {
        notice(L(`Delete failed: ${formatError(err)}`, `删除失败：${formatError(err)}`), true);
      } finally {
        $("btn-delete-nb").disabled = false;
      }
    });

    $("btn-global-popup-close").addEventListener("click", () => hideGlobalServicePopup());
    $("btn-global-popup-open").addEventListener("click", async () => {
      const targetId = globalPopupNotebookId;
      hideGlobalServicePopup();
      if (targetId && activeNotebook?.id !== targetId) {
        await selectNotebook(targetId, { fetchFresh: true });
      }
    });

    async function startServiceRequest(
      nbId,
      payload,
      { noticeText = null } = {}
    ) {
      const effectiveNotice =
        noticeText ||
        L(
          "Starting service and loading model (auto-queuing if GPU pool is busy)…",
          "正在启动服务并加载模型（如遇算力繁忙将自动排队）…"
        );
      if (!nbId || startingNotebookIds.has(nbId)) return null;
      startingNotebookIds.add(nbId);
      renderServiceStatus();
      updateApiDrawer();
      renderNotebookList();
      try {
        const job = await api(`notebooks/${encodeURIComponent(nbId)}/start`, "POST", payload);
        upsertJob(job);
        if (activeNotebook?.id === nbId) {
          selectedJobId = job.id;
        }
        renderJobArea();
        renderNotebookList();
        notice(effectiveNotice);
        if (["queued", "running", "cancelling"].includes(job.status)) {
          scheduleJobPoll(job.id);
        } else {
          await refreshRuntime(false);
        }
        return job;
      } catch (err) {
        notice(L(`Failed to start service: ${formatError(err)}`, `启动服务失败：${formatError(err)}`), true);
        return null;
      } finally {
        startingNotebookIds.delete(nbId);
        renderServiceStatus();
        renderNotebookList();
      }
    }

    function isDriveAuthTimeoutRecoverable(job, warm) {
      if (!job || job.status !== "failed" || job.error_code !== "drive_auth_required") return false;
      const warmMatches = Boolean(
        warm &&
          !warm.drive_mounted &&
          (!job.endpoint || !warm.endpoint || warm.endpoint === job.endpoint)
      );
      if (warmMatches) return true;
      if (job.load_only && job.finished_at) {
        const finishedMs = Date.parse(job.finished_at);
        if (Number.isFinite(finishedMs) && getNow() - finishedMs <= 30 * 60 * 1000) {
          return true;
        }
      }
      return false;
    }

    function buildDriveAuthRefreshPayload(job, warm) {
      const warmMatches = Boolean(
        warm &&
          !warm.drive_mounted &&
          (!job?.endpoint || !warm.endpoint || warm.endpoint === job.endpoint)
      );
      const rawKa = job?.keep_alive_seconds;
      const keepAlive =
        typeof rawKa === "number" && rawKa !== 0
          ? rawKa
          : warm?.always_on
            ? -1
            : typeof warm?.keep_alive_seconds === "number" && warm.keep_alive_seconds !== 0
              ? warm.keep_alive_seconds
              : -1;
      const payload = {
        keep_alive_seconds: keepAlive,
        use_drive_cache: true,
        drive_cache_dir:
          job?.drive_cache_dir ||
          $("drive-cache-dir").value.trim() ||
          DEFAULT_DRIVE_CACHE_DIR,
        async: true,
      };
      const reuseSpec = warmMatches && warm?.spec ? warm.spec : job?.spec;
      if (reuseSpec && reuseSpec.accelerator) {
        payload.spec = reuseSpec;
      } else if (isAutoGpuSelected()) {
        payload.auto_gpu = true;
        if (currentCandidateSpecs.length > 0) {
          payload.candidate_specs = currentCandidateSpecs;
        }
      } else {
        const spec = getCurrentSpec();
        if (spec) payload.spec = spec;
      }
      return payload;
    }

    async function refreshTimedOutDriveAuth(job, { manual = false } = {}) {
      if (destroyed || !token || $("controls").hidden) return false;
      if (!activeNotebook?.id || !job?.id) return false;
      if (job.notebook_id && job.notebook_id !== activeNotebook.id) return false;
      if (startingNotebookIds.has(activeNotebook.id) || driveAuthRefreshInFlight) return false;
      const nbActiveJob = jobsList.some(
        (j) => j.notebook_id === activeNotebook.id && ["queued", "running", "cancelling"].includes(j.status)
      );
      if (nbActiveJob) return false;
      const warm = getWarmRuntimeForNotebook(runtimeState, activeNotebook) || getWarmRuntime(runtimeState);
      if (!manual) {
        if (document.hidden) return false;
        if (autoRefreshedDriveAuthJobIds.has(job.id)) return false;
        if (!isDriveAuthTimeoutRecoverable(job, warm)) return false;
      }
      autoRefreshedDriveAuthJobIds.add(job.id);
      driveAuthRefreshInFlight = true;
      hideGlobalServicePopup();
      try {
        const payload = buildDriveAuthRefreshPayload(job, warm);
        const started = await startServiceRequest(activeNotebook.id, payload, {
          noticeText: manual
            ? L("Requesting a new Google Drive authorization link…", "正在重新获取 Google Drive 授权链接…")
            : L(
                "Google Drive authorization timed out — requesting a fresh auth link…",
                "检测到 Google Drive 授权已超时，正在自动重新请求授权…"
              ),
        });
        return Boolean(started);
      } finally {
        driveAuthRefreshInFlight = false;
      }
    }

    async function maybeAutoRefreshDriveAuth() {
      if (destroyed || !token || $("controls").hidden || document.hidden) return false;
      if (!activeNotebook?.id) return false;
      const latest = getJobsForActiveNotebook()[0];
      if (!latest) return false;
      if (selectedJobId && selectedJobId !== latest.id) return false;
      return refreshTimedOutDriveAuth(latest, { manual: false });
    }

    async function handlePageReturn() {
      if (destroyed || !token || $("controls").hidden || document.hidden || pageReturnInFlight) return;
      const nowMs = getNow();
      if (nowMs - lastPageReturnAt < 1000) return;
      pageReturnInFlight = true;
      lastPageReturnAt = nowMs;
      try {
        await Promise.all([refreshJobs(), refreshRuntime(false)]);
        await maybeAutoRefreshDriveAuth();
        if (nowMs - lastNetCheckAt >= NET_POLL_INTERVAL_MS) {
          void refreshNetworkStatus({ force: false, silent: true });
        }
      } catch {
        // Ignore transient network errors on background return
      } finally {
        pageReturnInFlight = false;
      }
    }

    const onVisibilityChange = () => {
      if (!document.hidden) {
        return handlePageReturn();
      }
      return undefined;
    };

    const onWindowFocus = () => {
      if (!document.hidden) {
        return handlePageReturn();
      }
      return undefined;
    };

    if (typeof document.addEventListener === "function") {
      document.addEventListener("visibilitychange", onVisibilityChange);
    }
    if (typeof window.addEventListener === "function") {
      window.addEventListener("focus", onWindowFocus);
    }

    $("btn-start-service").addEventListener("click", async () => {
      if (!activeNotebook?.id || startingNotebookIds.has(activeNotebook.id) || $("btn-start-service").disabled) return;
      const NotifCtor = window.Notification || globalThis.Notification;
      if (typeof NotifCtor === "function" && NotifCtor.permission === "default" && typeof NotifCtor.requestPermission === "function") {
        try {
          NotifCtor.requestPermission().catch(() => {});
        } catch {
          // Ignore notification permission prompt errors
        }
      }
      const autoMode = isAutoGpuSelected();
      const reuseEp = getSelectedReuseEndpoint();
      const reuseRt = reuseEp ? getSelectedReuseRuntime() : null;
      const spec = getCurrentSpec();
      const matchedWarm = getWarmRuntimeForNotebook(runtimeState, activeNotebook);
      const sameSpecAsWarm = matchedWarm
        ? reuseEp
          ? false
          : autoMode
            ? currentCandidateSpecs.some((cand) => isSameSpec(cand, matchedWarm.spec))
            : isSameSpec(spec, matchedWarm.spec)
        : false;
      if (matchedWarm && !reuseEp && !sameSpecAsWarm && typeof window.confirm === "function") {
        const curGpuLabel = formatGpuLabel(matchedWarm.gpu, matchedWarm.spec);
        const targetGpuLabel = autoMode
          ? L("Auto-rotate GPU", "自动轮询 GPU")
          : formatGpuLabel(spec?.accelerator, spec);
        if (
          !window.confirm(
            L(
              `Switch GPU from ${curGpuLabel} to ${targetGpuLabel}? This will release your current ${curGpuLabel} runtime immediately and allocate a new GPU (which may need to queue).`,
              `确认将当前运行的 ${curGpuLabel} 切换为 ${targetGpuLabel}？切换会先立即释放现有 ${curGpuLabel} 运行时，并重新申请新 GPU（可能需要排队）。`
            )
          )
        ) {
          return;
        }
      }
      const kaRaw = $("keep-alive").value;
      const kaVal = kaRaw === "" ? -1 : Number(kaRaw);
      const payload = {
        keep_alive_seconds: kaVal === 0 ? -1 : kaVal,
        use_drive_cache: $("use-drive-cache").checked,
        save_outputs_to_drive: $("setting-save-outputs-to-drive") ? $("setting-save-outputs-to-drive").checked : true,
        drive_cache_dir: $("drive-cache-dir").value.trim() || DEFAULT_DRIVE_CACHE_DIR,
        async: true,
      };
      if (reuseEp) {
        payload.reuse_endpoint = reuseEp;
        if (reuseRt?.spec) payload.spec = reuseRt.spec;
      } else if (matchedWarm && sameSpecAsWarm && matchedWarm.endpoint && matchedWarm.state === "idle") {
        // Reload Service pins strictly to this Notebook's existing live GPU endpoint
        payload.reuse_endpoint = matchedWarm.endpoint;
        if (matchedWarm.spec) payload.spec = matchedWarm.spec;
      } else if (autoMode) {
        payload.auto_gpu = true;
        if (currentCandidateSpecs.length > 0) {
          payload.candidate_specs = currentCandidateSpecs;
        }
      } else if (spec) {
        payload.spec = spec;
      }
      const loadParamValues = collectLoadParamValues(activeNotebook, collectRawFieldValues());
      if (Object.keys(loadParamValues).length > 0) {
        payload.values = loadParamValues;
      }

      const startedJob = await startServiceRequest(activeNotebook.id, payload);
      if (startedJob && activeNotebook?.id) {
        dirtyLoadParamNotebookIds.delete(activeNotebook.id);
        renderServiceStatus();
      }
    });

    $("btn-stop-service").addEventListener("click", async () => {
      $("btn-stop-service").disabled = true;
      try {
        const nbId = activeNotebook?.id || null;
        const activeJob =
          (nbId
            ? jobsList.find((j) => j.notebook_id === nbId && ["queued", "running", "cancelling"].includes(j.status))
            : null) ||
          (() => {
            const j = getDisplayedJob();
            return j && ["queued", "running", "cancelling"].includes(j.status) ? j : null;
          })();
        if (activeJob) {
          const matchedWarm = getWarmRuntimeForNotebook(runtimeState, activeNotebook);
          const keepsGpu = Boolean(matchedWarm || activeJob.endpoint);
          const updated = await api(`jobs/${encodeURIComponent(activeJob.id)}/cancel`, "POST", {});
          upsertJob(updated);
          renderJobArea();
          notice(
            keepsGpu
              ? L("Task stop requested (GPU preserved)", "已请求停止任务（GPU 将保留）")
              : L("Stop requested", "已请求停止任务")
          );
        } else {
          const matchedWarm = getWarmRuntimeForNotebook(runtimeState, activeNotebook);
          const gpuLabel = matchedWarm ? formatGpuLabel(matchedWarm.gpu, matchedWarm.spec) : "GPU";
          if (
            typeof window.confirm === "function" &&
            !window.confirm(
              L(
                `Release this Notebook's ${gpuLabel} runtime? You will need to allocate a new GPU next time.`,
                `确认释放当前 Notebook 的 ${gpuLabel} 运行时？释放后下次使用需重新申请算力。`
              )
            )
          ) {
            return;
          }
          const relBody = matchedWarm?.endpoint
            ? { endpoint: matchedWarm.endpoint, notebook_id: nbId }
            : nbId
              ? { notebook_id: nbId }
              : {};
          await api("runtime/release", "POST", relBody);
          if (nbId) dirtyLoadParamNotebookIds.delete(nbId);
          notice(L("GPU runtime released", "已释放当前 GPU 运行时"));
          await Promise.all([refreshRuntime(false), refreshJobs(), refreshAccountQuiet()]);
        }
      } catch (err) {
        notice(L(`Failed to stop service: ${formatError(err)}`, `停止服务失败：${formatError(err)}`), true);
      } finally {
        $("btn-stop-service").disabled = false;
        renderServiceStatus();
      }
    });

    function rollRandomSeedControls() {
      let rolled = false;
      for (const meta of fieldControls.values()) {
        if (!meta.isSeed) continue;
        const valStr = String(meta.el.value ?? "").trim();
        if (Boolean(meta.randomCb?.checked) || valStr === "-1") {
          meta.el.value = String(rollRandomSeed(env.crypto));
          rolled = true;
        }
      }
      if (rolled) updateApiDrawer();
    }

    const onDocumentPaste = async (e) => {
      if (destroyed || !e || e.defaultPrevented) return;
      const target = e.target || document?.activeElement || null;
      if (
        isNodeInside(target, $("chat-form")) ||
        isNodeInside(target, $("quick-create-box")) ||
        isNodeInside(target, $("script-drawer")) ||
        isNodeInside(target, $("settings-panel")) ||
        isNodeInside(target, $("pi-config-panel")) ||
        isNodeInside(target, $("unlock"))
      ) {
        return;
      }
      if (!activeNotebook || $("workbench-active")?.hidden || fileFieldsMeta.length === 0) {
        return;
      }
      const files = extractFilesFromClipboard(e.clipboardData);
      if (files.length === 0) return;
      const picked = pickTargetFileField(files, target);
      if (!picked) {
        e.preventDefault();
        notice(
          L(
            "Clipboard file type does not match any input on this Notebook",
            "剪贴板中的文件类型与当前 Notebook 的输入控件不匹配"
          ),
          true
        );
        return;
      }
      e.preventDefault();
      await picked.meta.attachFiles(picked.files, { source: "paste" });
    };
    if (typeof document.addEventListener === "function") {
      document.addEventListener("paste", onDocumentPaste);
    }

    $("run-form").addEventListener("dragover", (e) => {
      if (fileFieldsMeta.length === 0) return;
      const types = Array.from(e.dataTransfer?.types || []);
      if (types.length > 0 && !types.includes("Files")) return;
      e.preventDefault();
      $("run-form").classList.add("drop-active");
    });

    $("run-form").addEventListener("dragleave", () => {
      $("run-form").classList.remove("drop-active");
    });

    $("run-form").addEventListener("drop", async (e) => {
      $("run-form").classList.remove("drop-active");
      if (fileFieldsMeta.length === 0) return;
      const dropped = extractFilesFromClipboard(e.dataTransfer);
      if (dropped.length === 0) return;
      e.preventDefault();
      const picked = pickTargetFileField(dropped, e.target);
      if (!picked) {
        notice(
          L(
            "Dropped file type does not match any input on this Notebook",
            "拖入的文件类型与当前 Notebook 的输入控件不匹配"
          ),
          true
        );
        return;
      }
      await picked.meta.attachFiles(picked.files, { source: "drop" });
    });

    $("run-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!activeNotebook?.id) return;
      rollRandomSeedControls();
      const matchedWarm = getWarmRuntimeForNotebook(runtimeState, activeNotebook);
      const matchesWarm = Boolean(matchedWarm);
      const autoMode = isAutoGpuSelected();
      const reuseEp = getSelectedReuseEndpoint();
      const reuseRt = reuseEp ? getSelectedReuseRuntime() : null;
      const spec = getCurrentSpec();
      const kaRaw = $("keep-alive").value;
      let payload;
      try {
        if (matchesWarm && !reuseEp) {
          // Service is already warm & ready: send PURE business inputs only so backend
          // calls the already-loaded GPU runtime directly without re-mounting Drive or reloading!
          payload = buildNotebookRunPayload(activeNotebook, {
            rawValues: collectRawFieldValues(),
            filesByField,
            async: true,
          });
          delete payload.spec;
          delete payload.keep_alive_seconds;
          delete payload.use_drive_cache;
          delete payload.drive_cache_dir;
        } else {
          payload = buildNotebookRunPayload(activeNotebook, {
            rawValues: collectRawFieldValues(),
            filesByField,
            spec: reuseEp ? (reuseRt?.spec || spec) : spec,
            keepAliveSeconds: kaRaw === "" ? 1800 : Number(kaRaw),
            useDriveCache: $("use-drive-cache").checked,
            driveCacheDir: $("drive-cache-dir").value.trim() || DEFAULT_DRIVE_CACHE_DIR,
            async: true,
          });
          payload.save_outputs_to_drive = $("setting-save-outputs-to-drive")
            ? $("setting-save-outputs-to-drive").checked
            : true;
          if (reuseEp) {
            payload.reuse_endpoint = reuseEp;
          } else if (autoMode) {
            payload.auto_gpu = true;
            if (currentCandidateSpecs.length > 0) {
              payload.candidate_specs = currentCandidateSpecs;
            }
          }
        }
      } catch (err) {
        notice(formatError(err), true);
        return;
      }

      $("btn-run").disabled = true;
      const targetNbId = activeNotebook.id;
      setPiAutofixBanner(targetNbId, null);
      try {
        const job = await api(`notebooks/${encodeURIComponent(targetNbId)}/run`, "POST", payload);
        if (!job?.notebook_id) job.notebook_id = targetNbId;
        if (job?.id) userInitiatedRunJobIds.add(job.id);
        upsertJob(job);
        selectedJobId = job.id;
        renderJobArea();
        notice("");
        if (["queued", "running", "cancelling"].includes(job.status)) {
          scheduleJobPoll(job.id);
        } else {
          await refreshRuntime(false);
        }
      } catch (err) {
        notice(L(`Run failed: ${formatError(err)}`, `提交运行失败：${formatError(err)}`), true);
      } finally {
        renderServiceStatus();
      }
    });

    if ($("btn-clear-jobs")) {
      $("btn-clear-jobs").addEventListener("click", async () => {
        if (!activeNotebook?.id) return;
        const targetNbId = activeNotebook.id;
        $("btn-clear-jobs").disabled = true;
        try {
          const res = await api(`jobs?notebook_id=${encodeURIComponent(targetNbId)}`, "DELETE");
          const deletedIds = new Set(Array.isArray(res?.deleted_ids) ? res.deleted_ids : []);
          if (deletedIds.size > 0) {
            jobsList = jobsList.filter((j) => !deletedIds.has(j.id));
            for (const jid of deletedIds) knownJobStatuses.delete(jid);
            if (selectedJobId && deletedIds.has(selectedJobId)) {
              selectedJobId = null;
            }
          } else {
            jobsList = jobsList.filter(
              (j) =>
                j.notebook_id !== targetNbId ||
                ["queued", "running", "cancelling"].includes(j.status) ||
                j.resource_state === "cleanup_pending"
            );
            selectedJobId = null;
          }
          renderJobArea();
          renderNotebookList();
          const count = Number(res?.deleted ?? deletedIds.size);
          const driveFail = res?.drive_cleanup && res.drive_cleanup.ok === false && !res.drive_cleanup.skipped;
          if (driveFail) {
            notice(
              L(
                `Cleared ${count} local run(s), but Google Drive cleanup failed: ${res.drive_cleanup.error || "unknown error"}`,
                `已清空 ${count} 条本地记录，但清理 Google Drive 产物失败：${res.drive_cleanup.error || "未知错误"}`
              ),
              true
            );
          } else {
            const driveCount = Number(res?.drive_cleanup?.deleted || 0);
            notice(
              driveCount > 0
                ? L(
                    `Cleared ${count} run record(s) and ${driveCount} Google Drive output folder(s)`,
                    `已清空 ${count} 条运行记录及 ${driveCount} 个 Google Drive 产物目录`
                  )
                : L(`Cleared ${count} run record(s)`, `已清空 ${count} 条运行记录`)
            );
          }
        } catch (err) {
          notice(L(`Failed to clear run history: ${formatError(err)}`, `清空运行记录失败：${formatError(err)}`), true);
        } finally {
          renderJobArea();
        }
      });
    }

    $("btn-cancel").addEventListener("click", async () => {
      const job = getDisplayedJob();
      if (!job?.id) return;
      $("btn-cancel").disabled = true;
      try {
        const updated = await api(`jobs/${encodeURIComponent(job.id)}/cancel`, "POST");
        if (updated?.id) {
          upsertJob({ ...job, ...updated });
        }
        renderJobArea();
        notice(L("Stop requested", "已请求停止任务"));
        await Promise.all([refreshRuntime(false), refreshAccountQuiet()]);
      } catch (err) {
        notice(L(`Stop failed: ${formatError(err)}`, `停止任务失败：${formatError(err)}`), true);
      } finally {
        $("btn-cancel").disabled = false;
      }
    });

    if ($("nb-title")) {
      $("nb-title").addEventListener("click", () => {
        beginInlineTitleEdit();
      });
      $("nb-title").addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " " || e.key === "F2") {
          e.preventDefault();
          beginInlineTitleEdit();
        }
      });
    }

    if ($("nb-title-input")) {
      $("nb-title-input").addEventListener("keydown", (e) => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === "Enter") {
          e.preventDefault();
          void commitInlineTitleEdit();
        } else if (e.key === "Escape") {
          e.preventDefault();
          exitInlineTitleEdit();
        }
      });
      $("nb-title-input").addEventListener("blur", () => {
        if (nbTitleEditingId && !nbTitleSaving) {
          void commitInlineTitleEdit();
        }
      });
    }

    $("script-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (!activeNotebook?.id) return;
      const targetId = activeNotebook.id;
      const rawMinVram = $("edit-min-vram") ? $("edit-min-vram").value.trim() : "";
      const body = {
        title: $("edit-title").value.trim() || activeNotebook.title || L("Untitled Notebook", "未命名 Notebook"),
        kind: $("edit-kind").value || "custom",
        model: $("edit-model").value.trim(),
        runner: $("edit-runner").value || "auto",
        recommended_gpu: $("edit-recommended-gpu").value || "",
        min_vram_gb: rawMinVram === "" ? null : Number(rawMinVram),
        extra_packages: parseExtraPackages($("edit-extra-packages").value),
        trust_remote_code: $("edit-trust-remote-code").checked,
        load_code: $("edit-load-code").value,
        run_code: $("edit-run-code").value,
      };
      if ($("edit-preview-html")) {
        const nextPreview = $("edit-preview-html").value;
        const prevPreview = (activeNotebook.ui_schema && activeNotebook.ui_schema.preview_html) || "";
        if (nextPreview !== prevPreview) {
          body.ui_schema = {
            ...(activeNotebook.ui_schema || {}),
            preview_html: nextPreview,
          };
        }
      }
      $("btn-save-script").disabled = true;
      try {
        const res = await api(`notebooks/${encodeURIComponent(targetId)}`, "PUT", body);
        const updated = res?.notebook || { ...activeNotebook, ...body };
        upsertNotebook(updated);
        if (activeNotebook?.id === targetId) {
          activeNotebook = updated;
          renderNotebookList();
          applyNotebookSpecOptions(updated);
          renderActiveWorkbench({ preserveValues: true });
        }
        notice(L("Changes saved", "已保存修改"));
      } catch (err) {
        notice(L(`Save failed: ${formatError(err)}`, `保存失败：${formatError(err)}`), true);
      } finally {
        $("btn-save-script").disabled = false;
      }
    });

    $("copy-curl").addEventListener("click", () => copyText($("snippet-curl").textContent, "curl"));
    $("copy-python").addEventListener("click", () => copyText($("snippet-python").textContent, "Python"));

    if ($("pi-auto-diagnose")) {
      $("pi-auto-diagnose").addEventListener("change", () => {
        piAutoDiagnoseUserToggled = true;
        const enabled = isPiAutoDiagnoseEnabled();
        syncPiAutoGpuTestTooltip();
        savePrefs();
        persistStudioSettingsQuiet({ pi_auto_diagnose: enabled });
      });
    }

    if ($("pi-auto-gpu-test")) {
      $("pi-auto-gpu-test").addEventListener("change", () => {
        piAutoGpuTestUserToggled = true;
        const enabled = isPiAutoGpuTestEnabled();
        syncPiAutoGpuTestTooltip();
        savePrefs();
        persistStudioSettingsQuiet({ pi_auto_gpu_test: enabled });
      });
    }

    $("btn-pi-config").addEventListener("click", () => {
      return setPiConfigOpen($("pi-config-panel").hidden);
    });

    $("btn-open-pi-config").addEventListener("click", () => {
      return setPiConfigOpen(true);
    });

    $("pi-provider").addEventListener("change", syncPiProviderFields);
    if ($("pi-model")) {
      $("pi-model").addEventListener("change", syncPiModelLimitFields);
    }
    if ($("pi-model-custom")) {
      $("pi-model-custom").addEventListener("input", syncPiModelLimitFields);
    }
    if ($("pi-context-window")) {
      $("pi-context-window").addEventListener("input", () => updatePiLimitsHint(getSelectedPiModelInfo().model));
    }
    if ($("pi-max-tokens")) {
      $("pi-max-tokens").addEventListener("input", () => updatePiLimitsHint(getSelectedPiModelInfo().model));
    }
    if ($("btn-pi-reset-limits")) {
      $("btn-pi-reset-limits").addEventListener("click", async () => {
        const { provider, model, modelId } = getSelectedPiModelInfo();
        const defCtx = typeof model?.default_context_window === "number" ? model.default_context_window : model?.context_window ?? null;
        const defMax = typeof model?.default_max_tokens === "number" ? model.default_max_tokens : model?.max_tokens ?? null;
        if ($("pi-context-window")) $("pi-context-window").value = defCtx !== null ? String(defCtx) : "";
        if ($("pi-max-tokens")) $("pi-max-tokens").value = defMax !== null ? String(defMax) : "";
        updatePiLimitsHint(model);
        if (model?.has_override && provider?.id && modelId) {
          $("btn-pi-reset-limits").disabled = true;
          try {
            const res = await api("pi/config", "PUT", {
              default_provider: provider.id,
              default_model: modelId,
              context_window: null,
              max_tokens: null,
            });
            applyPiConfigResponse(res);
            notice(L("Model context & output limits reset to default", "已恢复该模型的默认上下文与输出预算"));
          } catch (err) {
            notice(L(`Failed to reset limits: ${formatError(err)}`, `恢复默认限制失败：${formatError(err)}`), true);
          } finally {
            $("btn-pi-reset-limits").disabled = false;
          }
        }
      });
    }

    $("pi-config-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const provider = $("pi-provider").value;
      const customModel = ($("pi-model-custom").value || "").trim();
      const model = customModel || $("pi-model").value;
      const thinking = $("pi-thinking").value || "medium";
      const rawTimeout = ($("pi-timeout")?.value ?? "").trim();
      const timeoutSec = rawTimeout === "" ? 0 : Number(rawTimeout);
      const rawCtxWin = ($("pi-context-window")?.value ?? "").trim();
      const rawMaxTok = ($("pi-max-tokens")?.value ?? "").trim();
      const apiKey = ($("pi-api-key").value || "").trim();

      if (!provider || !model) {
        notice(L("Please select a provider and model", "请选择提供商和模型"), true);
        return;
      }
      if (!Number.isFinite(timeoutSec) || timeoutSec < 0 || timeoutSec > 86400) {
        notice(L("Timeout must be between 0 and 86400 seconds (0 = unlimited)", "超时时间须在 0 到 86400 秒之间（0 表示不限时）"), true);
        return;
      }
      let ctxWinVal = undefined;
      if (rawCtxWin !== "") {
        const n = Number(rawCtxWin);
        if (!Number.isFinite(n) || n < 1024 || n > 10000000) {
          notice(L("Context window must be between 1,024 and 10,000,000 tokens", "上下文长度须在 1,024 到 10,000,000 tokens 之间"), true);
          return;
        }
        ctxWinVal = Math.round(n);
      }
      let maxTokVal = undefined;
      if (rawMaxTok !== "") {
        const n = Number(rawMaxTok);
        if (!Number.isFinite(n) || n < 256 || n > 2000000) {
          notice(L("Max output tokens must be between 256 and 2,000,000", "输出预算须在 256 到 2,000,000 tokens 之间"), true);
          return;
        }
        maxTokVal = Math.round(n);
      }
      if (ctxWinVal !== undefined && maxTokVal !== undefined && maxTokVal > ctxWinVal) {
        notice(L("Max output tokens cannot exceed context window", "输出预算不能大于上下文长度"), true);
        return;
      }

      const selectedModelInfo = getSelectedPiModelInfo().model;
      const body = {
        default_provider: provider,
        default_model: model,
        default_thinking_level: thinking,
        chat_timeout_seconds: Math.round(timeoutSec),
      };
      if (ctxWinVal !== undefined) {
        body.context_window = ctxWinVal;
      } else if (selectedModelInfo?.has_override) {
        body.context_window = null;
      }
      if (maxTokVal !== undefined) {
        body.max_tokens = maxTokVal;
      } else if (selectedModelInfo?.has_override) {
        body.max_tokens = null;
      }
      if (apiKey) {
        body.provider_auth = { provider, api_key: apiKey };
      }

      $("btn-pi-save-config").disabled = true;
      try {
        const res = await api("pi/config", "PUT", body);
        $("pi-api-key").value = "";
        applyPiConfigResponse(res);
        if (res?.drive_sync && res.drive_sync.ok === false && res.drive_sync.error) {
          notice(
            L(
              `Pi config saved locally, but Drive sync failed: ${res.drive_sync.error}`,
              `Pi 配置已保存，但 Drive 同步失败：${res.drive_sync.error}`
            ),
            true
          );
        } else {
          notice(L("Pi config saved", "Pi 配置已保存"));
        }
      } catch (err) {
        notice(L(`Failed to save Pi config: ${formatError(err)}`, `保存 Pi 配置失败：${formatError(err)}`), true);
      } finally {
        $("btn-pi-save-config").disabled = false;
      }
    });

    $("btn-pi-clear-key").addEventListener("click", async () => {
      const provider = $("pi-provider").value;
      if (!provider) return;
      $("btn-pi-clear-key").disabled = true;
      try {
        const res = await api("pi/config", "PUT", {
          provider_auth: { provider, api_key: "" },
        });
        $("pi-api-key").value = "";
        applyPiConfigResponse(res);
        notice(L("API key cleared", "已清除密钥"));
      } catch (err) {
        notice(L(`Failed to clear key: ${formatError(err)}`, `清除密钥失败：${formatError(err)}`), true);
      } finally {
        syncPiProviderFields();
      }
    });

    $("pi-custom-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const id = ($("pi-custom-id").value || "").trim();
      const name = ($("pi-custom-name").value || "").trim();
      const baseUrl = ($("pi-custom-base-url").value || "").trim();
      const apiType = $("pi-custom-api").value || "openai-completions";
      const apiKey = ($("pi-custom-api-key").value || "").trim();
      const rawCustomCtx = ($("pi-custom-context-window")?.value ?? "").trim();
      const rawCustomMax = ($("pi-custom-max-tokens")?.value ?? "").trim();
      let customCtx = null;
      let customMax = null;
      if (rawCustomCtx !== "") {
        const n = Number(rawCustomCtx);
        if (!Number.isFinite(n) || n < 1024 || n > 10000000) {
          notice(L("Context window must be between 1,024 and 10,000,000 tokens", "上下文长度须在 1,024 到 10,000,000 tokens 之间"), true);
          return;
        }
        customCtx = Math.round(n);
      }
      if (rawCustomMax !== "") {
        const n = Number(rawCustomMax);
        if (!Number.isFinite(n) || n < 256 || n > 2000000) {
          notice(L("Max output tokens must be between 256 and 2,000,000", "输出预算须在 256 到 2,000,000 tokens 之间"), true);
          return;
        }
        customMax = Math.round(n);
      }
      if ((customCtx ?? 128000) < (customMax ?? 16384)) {
        notice(L("Max output tokens cannot exceed context window", "输出预算不能大于上下文长度"), true);
        return;
      }
      const models = parseCustomModelsInput($("pi-custom-models").value, {
        contextWindow: customCtx,
        maxTokens: customMax,
      });

      if (!id || !baseUrl || models.length === 0) {
        notice(L("Please enter Provider ID, Base URL, and models", "请填写提供商 ID、Base URL 和模型列表"), true);
        return;
      }

      const customProvider = { id, name: name || id, baseUrl, api: apiType, models };
      if (apiKey) customProvider.apiKey = apiKey;

      $("btn-pi-save-custom").disabled = true;
      try {
        const res = await api("pi/config", "PUT", { custom_provider: customProvider });
        $("pi-custom-id").value = "";
        $("pi-custom-name").value = "";
        $("pi-custom-base-url").value = "";
        $("pi-custom-api-key").value = "";
        $("pi-custom-api-key").placeholder = L("Enter API Key", "输入 API Key");
        $("pi-custom-models").value = "";
        if ($("pi-custom-context-window")) $("pi-custom-context-window").value = "";
        if ($("pi-custom-max-tokens")) $("pi-custom-max-tokens").value = "";
        applyPiConfigResponse(res);
        notice(L(`Saved custom provider: ${id}`, `已保存自定义提供商：${id}`));
      } catch (err) {
        notice(L(`Failed to save custom provider: ${formatError(err)}`, `保存自定义提供商失败：${formatError(err)}`), true);
      } finally {
        $("btn-pi-save-custom").disabled = false;
      }
    });

    async function handleChatFiles(files) {
      try {
        const added = await addPiAttachments(chatAttachments, files);
        if (added) renderChatAttachments();
      } catch (err) {
        notice(formatError(err), true);
      }
    }

    if ($("btn-chat-attach") && $("chat-attach-input")) {
      $("btn-chat-attach").addEventListener("click", () => $("chat-attach-input").click());
      $("chat-attach-input").addEventListener("change", async (e) => {
        await handleChatFiles(e.target.files);
        $("chat-attach-input").value = "";
      });
    }

    $("chat-input").addEventListener("paste", async (e) => {
      if (e.defaultPrevented) return;
      const files = extractFilesFromClipboard(e.clipboardData);
      if (files.length === 0) return;
      e.preventDefault();
      await handleChatFiles(files);
    });

    $("chat-form").addEventListener("paste", async (e) => {
      if (e.defaultPrevented) return;
      const files = extractFilesFromClipboard(e.clipboardData);
      if (files.length === 0) return;
      e.preventDefault();
      await handleChatFiles(files);
    });

    $("chat-form").addEventListener("dragover", (e) => {
      e.preventDefault();
      $("chat-form").classList.add("drop-active");
    });

    $("chat-form").addEventListener("dragleave", () => {
      $("chat-form").classList.remove("drop-active");
    });

    $("chat-form").addEventListener("drop", async (e) => {
      e.preventDefault();
      $("chat-form").classList.remove("drop-active");
      const files = extractFilesFromClipboard(e.dataTransfer);
      if (files.length > 0) {
        await handleChatFiles(files);
      }
    });

    async function submitChatInput() {
      const text = $("chat-input").value.trim();
      const attList = [...chatAttachments];
      if (!text && attList.length === 0) return;
      const curKey = getCurrentChatSessionKey();
      if (isSessionBusy(curKey)) {
        $("chat-input").value = "";
        chatAttachments = [];
        renderChatAttachments();
        await steerChatMessage(text, { attachments: attList });
        return;
      }
      $("chat-input").value = "";
      chatAttachments = [];
      renderChatAttachments();
      await sendChatMessage(text, { attachments: attList });
    }

    if ($("btn-chat-stop")) {
      $("btn-chat-stop").addEventListener("click", async () => {
        const curKey = getCurrentChatSessionKey();
        const curRun = getPiRun(curKey);
        if (!curRun?.running || curRun.aborting) return;
        curRun.aborting = true;
        syncChatComposerState();
        try {
          const nbId = getPiSessionTargetNotebookId(curKey);
          const res = await api("pi/abort", "POST", { notebook_id: nbId, locale: getLocale() });
          if (res && res.aborted === false && res.running === false) {
            piRunsByKey.delete(curKey);
            if (curKey === "__auto_adapt__") {
              pendingAdaptSession = null;
              viewingAdaptSession = false;
            }
            if (!hasAnyPiRun()) stopPiActivityPoll();
            renderNotebookList();
            renderChatThread();
            syncChatComposerState();
            notice(L("Pi Agent already stopped", "Pi Agent 已停止"));
          } else {
            notice(L("Stopping Pi Agent…", "正在停止 Pi Agent…"));
          }
        } catch (err) {
          curRun.aborting = false;
          syncChatComposerState();
          notice(L(`Failed to stop Pi: ${formatError(err)}`, `停止 Pi 失败：${formatError(err)}`), true);
        }
      });
    }

    $("chat-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      await submitChatInput();
    });

    $("chat-input").addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        return submitChatInput();
      }
    });

    $("btn-chat-reset").addEventListener("click", async () => {
      const resetKey = getCurrentChatSessionKey();
      if (isSessionBusy(resetKey)) return;
      piActivityByNb.delete(resetKey);
      if (!activeNotebook?.id || viewingAdaptSession) {
        globalChatHistory = [];
        chatErrorsByNb.delete("__global__");
        renderChatThread();
        notice(L("Conversation cleared", "已清空对话"));
        return;
      }
      const targetId = activeNotebook.id;
      const resetBtn = $("btn-chat-reset");
      if (resetBtn) resetBtn.disabled = true;
      try {
        const res = await api(`notebooks/${encodeURIComponent(targetId)}/chat/reset`, "POST", {});
        chatErrorsByNb.delete(targetId);
        if (res?.notebook) {
          upsertNotebook(res.notebook);
          if (activeNotebook?.id === targetId) {
            activeNotebook = res.notebook;
          }
        } else if (activeNotebook?.id === targetId) {
          activeNotebook = { ...activeNotebook, chat_history: [] };
          upsertNotebook(activeNotebook);
        }
        renderChatThread();
        notice(L("Conversation cleared", "已清空对话"));
      } catch (err) {
        notice(L(`Failed to clear conversation: ${formatError(err)}`, `清空对话失败：${formatError(err)}`), true);
      } finally {
        syncChatComposerState();
      }
    });

    function getChipPrompt(kind) {
      const prompts = {
        adapt: L(
          "Read the model documentation and adapt the scripts, dependencies, and visual input controls.",
          "读取当前模型文档并自动适配脚本、依赖与可视化输入控件。"
        ),
        controls: L(
          "Add more complete visual input controls matching the script parameters.",
          "根据脚本参数补充更完整的可视化输入控件。"
        ),
        train: L(
          "Convert this Notebook into a training/fine-tuning script and emit live step & loss metrics via emit_hud.",
          "改造为训练/微调脚本，并使用 emit_hud 输出实时步数与 loss 指标。"
        ),
        fix: L(
          "Analyze the latest failed job logs and fix the scripts and dependencies.",
          "分析最近一次失败日志并修复脚本与依赖。"
        ),
      };
      return prompts[kind] || "";
    }

    for (const chip of $("chat-chips").querySelectorAll("button")) {
      chip.addEventListener("click", async () => {
        const kind = chip.getAttribute("data-chip");
        const prompt = getChipPrompt(kind);
        if (!prompt) return;
        if (kind === "fix") {
          const failedJob = getJobsForActiveNotebook().find((j) => j.status === "failed") || getDisplayedJob();
          await sendChatMessage(prompt, { jobId: failedJob?.id || null });
          return;
        }
        await sendChatMessage(prompt, { fetchModelDocs: kind === "adapt" });
      });
    }

    async function boot() {
      const ticket = (location.hash || "").slice(1);
      if (location.hash) {
        history.replaceState(null, "", location.pathname);
      }

      applyStaticI18n();
      loadPrefs();
      populateSpecOptions(DEFAULT_GPU_SPECS);

      try {
        const health = await requestJson("/health", { omitAuth: true });
        $("build").textContent = health.build || "";
        $("key-path").textContent = health.key_file || "";
        if (health.key_file) healthKeyFile = health.key_file;
        healthAuthEnabled = health.auth_enabled !== false;
        healthRequiresKey = Boolean(health.requires_key);
        if (healthRequiresKey) {
          if ($("desktop")) $("desktop").hidden = true;
          if ($("retry-unlock")) $("retry-unlock").hidden = true;
        }
      } catch (err) {
        notice(L(`Failed to reach local server: ${formatError(err)}`, `读取服务状态失败：${formatError(err)}`), true);
      }

      const hadCachedToken = Boolean(token && !ticket);
      if (ticket) {
        try {
          const claimed = await api("browser-claim", "POST", undefined, ticket);
          token = claimed.session;
          sessionStorage.setItem("panelSession", token);
        } catch (err) {
          setLockedState(formatError(err));
          scheduleBgPoll();
          return;
        }
      } else if (!token) {
        if (healthRequiresKey) {
          setLockedState(
            L(
              "LAN access requires the Studio API key to unlock",
              "局域网访问请粘贴本机 API 密钥解锁（位于 .local-inference-key）"
            )
          );
          scheduleBgPoll();
          return;
        }
        try {
          await tryAutoUiSession();
        } catch (err) {
          setLockedState(formatError(err));
          scheduleBgPoll();
          return;
        }
      }

      if (token) {
        await unlock({ allowAutoRecover: hadCachedToken });
      } else {
        setLockedState();
      }
      scheduleBgPoll();
    }

    function destroy() {
      destroyed = true;
      if (typeof document.removeEventListener === "function") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
        document.removeEventListener("paste", onDocumentPaste);
      }
      if (typeof window.removeEventListener === "function") {
        window.removeEventListener("focus", onWindowFocus);
        window.removeEventListener("message", onPreviewMessage);
      }
      for (const ctrl of previewServiceAborts.values()) {
        try {
          ctrl.abort();
        } catch {}
      }
      previewServiceAborts.clear();
      closePreviewFrameSockets("");
      previewFrames.clear();
      stopJobPoll();
      stopNetPoll();
      stopPiActivityPoll();
      if (bgPollTimer !== null) {
        cancelTimeout(bgPollTimer);
        bgPollTimer = null;
      }
    }

    return { boot, destroy };
  }

  return {
    createPanelApp,
    classifyQuickInput,
    validateGoogleAuthUrl,
    isSafeArtifactUrl,
    mergeHudMetrics,
    formatWarmRuntimeSummary,
    getWarmRuntime,
    getWarmRuntimes,
    formatGpuLabel,
    formatBytes,
    getEffectiveInputFields,
    validateAttachmentBounds,
    buildNotebookRunPayload,
    generateNotebookApiSnippets,
    detectNotebookServiceInfo,
    parseCustomModelsInput,
    getSpecVramGb,
    getNotebookMinVramGb,
    formatCuBalance,
    formatCuRemainingTime,
    detectJobRunIssues,
    isSeedField,
    rollRandomSeed,
    getLocale,
    setLocale,
    normalizeLocale,
  };
});
