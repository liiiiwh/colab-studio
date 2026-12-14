"""Behavior-driven tests for runners.py."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import runners


def _parse_colab_result(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith("COLAB_RESULT "):
            return json.loads(line.removeprefix("COLAB_RESULT "))
    raise AssertionError(f"No COLAB_RESULT line found in stdout:\n{stdout}")


def _exec_script(script: str, ns: dict, filename: str = "<script>") -> tuple[str, dict]:
    code = compile(script, filename, "exec")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, ns)
    out = buf.getvalue()
    return out, _parse_colab_result(out)


def _cleanup_ns(ns: dict) -> None:
    art_dir = ns.get("_PANEL_ARTIFACT_DIR")
    if isinstance(art_dir, str) and os.path.isdir(art_dir):
        shutil.rmtree(art_dir, ignore_errors=True)
    state = ns.get("_PANEL_STATE")
    if isinstance(state, dict):
        log_path = state.get("log_path")
        if isinstance(log_path, str) and os.path.isfile(log_path):
            try:
                os.remove(log_path)
            except OSError:
                pass


def _make_fake_torch(*, cuda_available: bool = True, gpu_name: str = "NVIDIA L4", bf16: bool = True):
    mod = types.ModuleType("torch")
    mod.float16 = "float16"
    mod.bfloat16 = "bfloat16"
    mod.empty_cache_calls = 0
    mod.inference_mode_entries = 0

    class _InferenceMode:
        def __enter__(self):
            mod.inference_mode_entries += 1
            return self

        def __exit__(self, *args):
            return False

    cuda = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: gpu_name,
        is_bf16_supported=lambda: bf16,
    )

    def _empty_cache():
        mod.empty_cache_calls += 1

    cuda.empty_cache = _empty_cache
    mod.cuda = cuda
    mod.inference_mode = _InferenceMode
    return mod


def _make_fake_transformers(*, pipeline_fn=None, config_arch=None, causal_lm_cls=None, tokenizer_cls=None):
    mod = types.ModuleType("transformers")
    pipelines_mod = types.ModuleType("transformers.pipelines")
    calls = []
    mod.calls = calls

    def _default_pipeline(*args, **kwargs):
        calls.append(("pipeline", args, kwargs))
        task = kwargs.get("task") or "text-generation"
        pipe = types.SimpleNamespace(
            task=task,
            tokenizer=types.SimpleNamespace(encode=lambda text, add_special_tokens=False: text.split()),
        )
        return pipe

    mod.pipeline = pipeline_fn or _default_pipeline

    class _FakeConfig:
        model_type = "llama"
        architectures = config_arch if config_arch is not None else ["LlamaForCausalLM"]

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(("AutoConfig.from_pretrained", args, kwargs))
            return _FakeConfig()

    class _FakeFactory:
        _model_mapping = types.SimpleNamespace(_model_mapping={"llama": ("LlamaForCausalLM",)})

    pipelines_mod.SUPPORTED_TASKS = {
        "text-generation": {"pt": (_FakeFactory,)},
    }
    mod.AutoConfig = _FakeAutoConfig

    class _FakeTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(("AutoTokenizer.from_pretrained", args, kwargs))
            return types.SimpleNamespace(
                encode=lambda text, add_special_tokens=False: text.split(),
                decode=lambda ids, skip_special_tokens=True: "decoded text",
            )

    class _FakeCausalLM:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(("AutoModelForCausalLM.from_pretrained", args, kwargs))
            return types.SimpleNamespace(device="cuda:0")

    mod.AutoTokenizer = tokenizer_cls or _FakeTokenizer
    mod.AutoModelForCausalLM = causal_lm_cls or _FakeCausalLM
    return mod, pipelines_mod


@contextlib.contextmanager
def _drive_path_sandbox():
    """Map /content/drive/MyDrive paths onto a real temp directory for local execution tests."""
    with tempfile.TemporaryDirectory() as tmp:
        real_makedirs = os.makedirs
        real_isdir = os.path.isdir
        real_isfile = os.path.isfile
        real_exists = os.path.exists
        real_listdir = os.listdir

        def _remap(path):
            if isinstance(path, str) and (
                path == "/content/drive/MyDrive"
                or path.startswith("/content/drive/MyDrive/")
            ):
                return tmp + path.removeprefix("/content/drive/MyDrive")
            return path

        with (
            mock.patch("os.makedirs", side_effect=lambda p, *a, **kw: real_makedirs(_remap(p), *a, **kw)),
            mock.patch("os.path.isdir", side_effect=lambda p: real_isdir(_remap(p))),
            mock.patch("os.path.isfile", side_effect=lambda p: real_isfile(_remap(p))),
            mock.patch("os.path.exists", side_effect=lambda p: real_exists(_remap(p))),
            mock.patch("os.listdir", side_effect=lambda p=".": real_listdir(_remap(p))),
        ):
            yield tmp


class TestRunnerResolution(unittest.TestCase):
    def test_constants_define_supported_runners_and_default_drive_cache(self):
        self.assertEqual(
            runners.SUPPORTED_RUNNERS,
            ("transformers", "sglang", "ultralytics", "diffusers", "custom"),
        )
        self.assertEqual(
            runners.VALID_RUNNER_INPUTS,
            ("auto", "transformers", "sglang", "ultralytics", "diffusers", "custom"),
        )
        self.assertEqual(
            runners.DEFAULT_DRIVE_CACHE_DIR,
            "/content/drive/MyDrive/colab-inference-cache",
        )

    def test_resolve_runner_returns_explicit_runner_verbatim(self):
        for name in runners.SUPPORTED_RUNNERS:
            with self.subTest(runner=name):
                self.assertEqual(
                    runners.resolve_runner(name, {"suggested_runner": "diffusers"}),
                    name,
                )

    def test_resolve_runner_auto_prefers_custom_when_custom_code_present(self):
        self.assertEqual(
            runners.resolve_runner(
                "auto",
                {"suggested_runner": "diffusers"},
                has_custom_code=True,
            ),
            "custom",
        )

    def test_resolve_runner_auto_uses_valid_suggested_runner(self):
        self.assertEqual(
            runners.resolve_runner("auto", {"suggested_runner": "ultralytics"}),
            "ultralytics",
        )
        self.assertEqual(
            runners.resolve_runner("auto", {"suggested_runner": "diffusers"}),
            "diffusers",
        )

    def test_resolve_runner_auto_falls_back_to_transformers_when_missing_or_invalid(self):
        self.assertEqual(runners.resolve_runner("auto", {}), "transformers")
        self.assertEqual(
            runners.resolve_runner("auto", {"suggested_runner": "unknown"}),
            "transformers",
        )
        self.assertEqual(
            runners.resolve_runner("auto", {"suggested_runner": "auto"}),
            "transformers",
        )

    def test_resolve_runner_rejects_unknown_or_non_string_runner(self):
        for bad in ("vllm", "", "TRANSFORMERS", None, 123):
            with self.subTest(requested=bad):
                with self.assertRaises(ValueError) as ctx:
                    runners.resolve_runner(bad, {})
                self.assertIn("auto", str(ctx.exception))


class TestDriveCacheValidation(unittest.TestCase):
    def test_validate_drive_cache_dir_defaults_none_and_empty_to_default(self):
        self.assertEqual(
            runners.validate_drive_cache_dir(None),
            runners.DEFAULT_DRIVE_CACHE_DIR,
        )
        self.assertEqual(
            runners.validate_drive_cache_dir(""),
            runners.DEFAULT_DRIVE_CACHE_DIR,
        )
        self.assertEqual(
            runners.validate_drive_cache_dir("   "),
            runners.DEFAULT_DRIVE_CACHE_DIR,
        )

    def test_validate_drive_cache_dir_normalizes_valid_paths_inside_mydrive(self):
        self.assertEqual(
            runners.validate_drive_cache_dir("/content/drive/MyDrive/my-cache/"),
            "/content/drive/MyDrive/my-cache",
        )
        self.assertEqual(
            runners.validate_drive_cache_dir("/content/drive/MyDrive//team/models/"),
            "/content/drive/MyDrive/team/models",
        )
        self.assertEqual(
            runners.validate_drive_cache_dir("/content/drive/MyDrive"),
            "/content/drive/MyDrive",
        )
        self.assertEqual(
            runners.validate_drive_cache_dir("/content/drive/MyDrive/AI Cache (1)"),
            "/content/drive/MyDrive/AI Cache (1)",
        )

    def test_validate_drive_cache_dir_rejects_traversal_outside_mydrive_and_unsafe_chars(self):
        invalid_paths = [
            "/tmp/cache",
            "relative/cache",
            "/content/drive/MyDriveEvil/cache",
            "/content/drive/MyDrive/..",
            "/content/drive/MyDrive/../OtherDrive",
            "/content/drive/MyDrive/a/../../etc",
            "//content/drive/MyDrive/cache",
            "/content/drive/MyDrive/cache\nrm -rf /",
            "/content/drive/MyDrive/cache\rnext",
            "/content/drive/MyDrive/cache\x00null",
            "/content/drive/MyDrive/cache\ttab",
            "/content/drive/MyDrive/cache'quote",
            '/content/drive/MyDrive/cache"quote',
            "/content/drive/MyDrive/cache`tick`",
            "/content/drive/MyDrive/cache\\backslash",
            "/content/drive/MyDrive/cache;id",
            "/content/drive/MyDrive/cache$HOME",
            123,
        ]
        for bad in invalid_paths:
            with self.subTest(path=bad):
                with self.assertRaises(ValueError):
                    runners.validate_drive_cache_dir(bad)

    def test_drive_cache_subdirs_returns_unified_layout_for_validated_root(self):
        dirs = runners.drive_cache_subdirs("/content/drive/MyDrive/my-cache/")
        self.assertEqual(
            dirs,
            {
                "root": "/content/drive/MyDrive/my-cache",
                "hf": "/content/drive/MyDrive/my-cache/hf",
                "wheels": "/content/drive/MyDrive/my-cache/wheels",
                "ultralytics": "/content/drive/MyDrive/my-cache/ultralytics",
                "torch": "/content/drive/MyDrive/my-cache/torch",
                "notebooks": "/content/drive/MyDrive/my-cache/notebooks",
                "outputs": "/content/drive/MyDrive/my-cache/outputs",
                "datasets": "/content/drive/MyDrive/my-cache/datasets",
            },
        )

    def test_drive_cache_subdirs_rejects_invalid_root(self):
        with self.assertRaises(ValueError):
            runners.drive_cache_subdirs("/tmp/not-mydrive")


class TestExtraPackageValidation(unittest.TestCase):
    def test_validate_extra_packages_defaults_none_and_empty_to_empty_list(self):
        self.assertEqual(runners.validate_extra_packages(None), [])
        self.assertEqual(runners.validate_extra_packages([]), [])
        self.assertEqual(runners.validate_extra_packages(["", "   "]), [])

    def test_validate_extra_packages_accepts_valid_pip_requirement_specs(self):
        specs = [
            " qwen-vl-utils ",
            "tiktoken",
            "sglang[all]",
            "imageio[ffmpeg,pyav]",
            "transformers==4.57.6",
            "accelerate>=1,<2",
            "bitsandbytes~=0.43.1",
            "scipy!=1.12.*,>=1.10",
            "torch>=2.1.0+cu121",
        ]
        self.assertEqual(
            runners.validate_extra_packages(specs),
            [s.strip() for s in specs],
        )

    def test_validate_extra_packages_enforces_max_20_non_empty_entries(self):
        twenty = [f"pkg{i}" for i in range(20)]
        self.assertEqual(runners.validate_extra_packages(twenty), twenty)
        twenty_one = [f"pkg{i}" for i in range(21)]
        with self.assertRaises(ValueError):
            runners.validate_extra_packages(twenty_one)

    def test_validate_extra_packages_rejects_shell_metacharacters_flags_and_bad_types(self):
        bad_entries = [
            "pkg;rm -rf /",
            "pkg&&id",
            "pkg&id",
            "pkg|cat",
            "pkg$HOME",
            "pkg$(id)",
            "pkg`id`",
            "pkg(1)",
            "pkg>/tmp/pwn",
            "pkg > /tmp/pwn",
            "pkg</etc/passwd",
            "pkg>file",
            "pkg<file",
            "pkg\nid",
            "pkg\rid",
            "pkg\\bar",
            "--index-url=https://evil.example/simple",
            "--extra-index-url",
            "-e",
            "-e .",
            "-r requirements.txt",
            "pkg --index-url https://evil.example",
            "pkg==1.0; python_version>'3.8'",
            "/etc/passwd",
            ".hidden",
        ]
        for bad in bad_entries:
            with self.subTest(entry=bad):
                with self.assertRaises(ValueError):
                    runners.validate_extra_packages([bad])

        for bad_container in ("tiktoken", 123, {"pkg": 1}, [123], [None]):
            with self.subTest(container=bad_container):
                with self.assertRaises(ValueError):
                    runners.validate_extra_packages(bad_container)


class TestLoadScriptCoreAndTransformers(unittest.TestCase):
    def _base_selection(self, **overrides):
        sel = {
            "repo": "org/demo-llm",
            "revision": "a" * 40,
            "kind": "text-generation",
            "source": "huggingface",
        }
        sel.update(overrides)
        return sel

    def test_build_load_script_rejects_invalid_arguments(self):
        sel = self._base_selection()
        with self.assertRaises(ValueError):
            runners.build_load_script("auto", selection=sel)
        with self.assertRaises(ValueError):
            runners.build_load_script("unknown", selection=sel)
        with self.assertRaises(ValueError):
            runners.build_load_script("transformers", selection={})
        with self.assertRaises(ValueError):
            runners.build_load_script(
                "transformers",
                selection=sel,
                use_drive_cache=True,
                drive_cache_dir="/tmp/escape",
            )
        with self.assertRaises(ValueError):
            runners.build_load_script(
                "transformers",
                selection=sel,
                extra_packages=["--index-url=https://evil.example"],
            )
        with self.assertRaises(ValueError):
            runners.build_load_script(
                "custom",
                selection=sel,
                custom_load_code="x" * (128 * 1024 + 1),
            )

    def test_transformers_cold_load_uses_auto_dtype_device_map_and_no_forced_safetensors(self):
        script = runners.build_load_script(
            "transformers",
            selection=self._base_selection(),
            trust_remote_code=True,
        )
        fake_torch = _make_fake_torch(gpu_name="NVIDIA L4")
        fake_tf, fake_tf_pipes = _make_fake_transformers()
        sub_calls = []

        def _fake_find_spec(name, *args, **kwargs):
            return object() if name in ("transformers", "accelerate", "sentencepiece", "hf_transfer") else None

        ns = {}
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", side_effect=_fake_find_spec),
            mock.patch("subprocess.run", side_effect=lambda cmd, **kw: sub_calls.append(cmd)),
        ):
            _, result = _exec_script(script, ns, "<load>")
            self.assertEqual(os.environ.get("HF_HUB_ENABLE_HF_TRANSFER"), "1")

        self.assertEqual(sub_calls, [])
        self.assertEqual(
            result,
            {
                "gpu": "NVIDIA L4",
                "task": "text-generation",
                "runner": "transformers",
                "cache_source": "hub",
                "installed_packages": [],
            },
        )
        pipe_calls = [c for c in fake_tf.calls if c[0] == "pipeline"]
        self.assertEqual(len(pipe_calls), 1)
        kwargs = pipe_calls[0][2]
        self.assertEqual(kwargs["torch_dtype"], "auto")
        self.assertEqual(kwargs["device_map"], "auto")
        self.assertTrue(kwargs["trust_remote_code"])
        self.assertNotIn("use_safetensors", kwargs.get("model_kwargs") or {})
        self.assertEqual(kwargs["token"], False)

    def test_on_demand_installer_installs_only_missing_and_falls_back_from_uv_to_pip(self):
        script = runners.build_load_script(
            "transformers",
            selection=self._base_selection(),
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
            extra_packages=["qwen-vl-utils", "tiktoken>=0.7"],
        )
        fake_torch = _make_fake_torch()
        fake_tf, fake_tf_pipes = _make_fake_transformers()
        ran_cmds = []

        def _fake_find_spec(name, *args, **kwargs):
            # transformers & accelerate already installed; sentencepiece, qwen_vl_utils, hf_transfer missing
            return object() if name in ("transformers", "accelerate") else None

        def _fake_run(cmd, **kwargs):
            ran_cmds.append(list(cmd))
            if cmd[0].endswith("uv"):
                raise subprocess.CalledProcessError(1, cmd, stderr="uv unavailable")
            if "hf_transfer" in cmd:
                raise subprocess.CalledProcessError(1, cmd, stderr="no wheel")
            return types.SimpleNamespace(returncode=0)

        ns = {}
        with (
            _drive_path_sandbox() as tmp_drive,
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", side_effect=_fake_find_spec),
            mock.patch("importlib.metadata.distribution", side_effect=Exception("not found")),
            mock.patch("shutil.which", return_value="/usr/local/bin/uv"),
            mock.patch("subprocess.run", side_effect=_fake_run),
        ):
            stdout, result = _exec_script(script, ns, "<load>")
            self.assertEqual(os.environ["COLAB_DRIVE_CACHE"], "/content/drive/MyDrive/my-cache")
            self.assertEqual(os.environ["HF_HOME"], "/content/drive/MyDrive/my-cache/hf")
            self.assertEqual(os.environ["HUGGINGFACE_HUB_CACHE"], "/content/drive/MyDrive/my-cache/hf")
            self.assertEqual(os.environ["UV_CACHE_DIR"], "/content/drive/MyDrive/my-cache/wheels")
            self.assertEqual(os.environ["PIP_CACHE_DIR"], "/content/drive/MyDrive/my-cache/wheels")
            self.assertEqual(os.environ["YOLO_CONFIG_DIR"], "/content/drive/MyDrive/my-cache/ultralytics")
            self.assertEqual(os.environ["TORCH_HOME"], "/content/drive/MyDrive/my-cache/torch")
            # hf_transfer failed to install -> disabled so huggingface_hub does not crash
            self.assertEqual(os.environ["HF_HUB_ENABLE_HF_TRANSFER"], "0")
            for sub in ("hf", "wheels", "ultralytics", "torch"):
                self.assertTrue(os.path.isdir(os.path.join(tmp_drive, "my-cache", sub)))

        # uv was tried first with --system and --cache-dir, then pip fallback ran with --cache-dir
        uv_main = [c for c in ran_cmds if c[0].endswith("uv") and "sentencepiece" in c]
        pip_main = [c for c in ran_cmds if c[:3] == [sys.executable, "-m", "pip"] and "sentencepiece" in c]
        self.assertEqual(len(uv_main), 1)
        self.assertIn("--system", uv_main[0])
        self.assertIn("/content/drive/MyDrive/my-cache/wheels", uv_main[0])
        self.assertNotIn("transformers", uv_main[0])
        self.assertNotIn("accelerate", uv_main[0])
        self.assertIn("qwen-vl-utils", uv_main[0])
        self.assertIn("tiktoken>=0.7", uv_main[0])
        self.assertEqual(len(pip_main), 1)
        self.assertIn("/content/drive/MyDrive/my-cache/wheels", pip_main[0])
        self.assertIn("hf_transfer", stdout)
        self.assertEqual(result["installed_packages"], ["sentencepiece", "qwen-vl-utils", "tiktoken>=0.7"])

    def test_drive_cache_detects_preexisting_cached_model_as_drive_source(self):
        script = runners.build_load_script(
            "transformers",
            selection=self._base_selection(repo="org/cached-llm"),
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
        )
        fake_torch = _make_fake_torch()
        fake_tf, fake_tf_pipes = _make_fake_transformers()

        ns = {}
        with (
            _drive_path_sandbox() as tmp_drive,
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            snap_dir = os.path.join(tmp_drive, "my-cache", "hf", "models--org--cached-llm", "snapshots", "a" * 40)
            os.makedirs(snap_dir, exist_ok=True)
            _, result = _exec_script(script, ns, "<load>")

        self.assertEqual(result["cache_source"], "drive")
        pipe_kw = fake_tf.calls[0][2]
        self.assertEqual(pipe_kw["model_kwargs"]["cache_dir"], "/content/drive/MyDrive/my-cache/hf")

    def test_warm_memory_hit_skips_reload_and_key_change_triggers_unload_and_reload(self):
        script1 = runners.build_load_script("transformers", selection=self._base_selection(repo="org/m1"))
        script2 = runners.build_load_script("transformers", selection=self._base_selection(repo="org/m2"))
        fake_torch = _make_fake_torch()
        fake_tf, fake_tf_pipes = _make_fake_transformers()

        ns = {}
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            _, first = _exec_script(script1, ns, "<load1>")
            _, second = _exec_script(script1, ns, "<load1_warm>")
            _, third = _exec_script(script2, ns, "<load2>")

        self.assertEqual(first["cache_source"], "hub")
        self.assertEqual(second["cache_source"], "memory")
        self.assertEqual(second["installed_packages"], [])
        self.assertEqual(third["cache_source"], "hub")
        pipe_calls = [c for c in fake_tf.calls if c[0] == "pipeline"]
        self.assertEqual(len(pipe_calls), 2)
        self.assertGreaterEqual(fake_torch.empty_cache_calls, 1)

    def test_transformers_detects_task_via_autoconfig_and_falls_back_to_causal_lm(self):
        script = runners.build_load_script(
            "transformers",
            selection=self._base_selection(kind=None),
        )
        fake_torch = _make_fake_torch()

        def _failing_pipeline(*args, **kwargs):
            raise KeyError("Unknown task custom-causal")

        fake_tf, fake_tf_pipes = _make_fake_transformers(pipeline_fn=_failing_pipeline)
        ns = {}
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            stdout, result = _exec_script(script, ns, "<load>")

        self.assertEqual(result["task"], "text-generation")
        self.assertEqual(ns["_PANEL_STATE"]["mode"], "causal_lm")
        self.assertIn("AutoModelForCausalLM", stdout)
        self.assertTrue(any(c[0] == "AutoConfig.from_pretrained" for c in fake_tf.calls))
        self.assertTrue(any(c[0] == "AutoModelForCausalLM.from_pretrained" for c in fake_tf.calls))

    def test_hf_token_is_scrubbed_on_both_success_and_failure(self):
        script = runners.build_load_script(
            "transformers",
            selection=self._base_selection(),
            has_hf_token=True,
        )
        fake_torch = _make_fake_torch()
        seen_tokens = []

        def _capture_pipeline(*args, **kwargs):
            seen_tokens.append(kwargs.get("token"))
            return types.SimpleNamespace(task="text-generation")

        fake_tf, fake_tf_pipes = _make_fake_transformers(pipeline_fn=_capture_pipeline)
        ns = {"hf_read": "hf_secret_token_12345"}
        with (
            mock.patch.dict(os.environ, {"HF_TOKEN": "hf_env_leak"}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            _exec_script(script, ns, "<load_ok>")
            self.assertNotIn("hf_read", ns)
            self.assertNotIn("HF_TOKEN", ns)
            self.assertNotIn("HF_TOKEN", os.environ)
        self.assertEqual(seen_tokens, ["hf_secret_token_12345"])

        # Failure path must ALSO scrub hf_read and HF_TOKEN
        def _boom_pipeline(*args, **kwargs):
            raise RuntimeError("boom during load")

        fake_tf_err, fake_tf_pipes_err = _make_fake_transformers(pipeline_fn=_boom_pipeline)
        ns_err = {"hf_read": "hf_secret_token_fail"}
        with (
            mock.patch.dict(os.environ, {"HF_TOKEN": "hf_env_fail"}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf_err, "transformers.pipelines": fake_tf_pipes_err}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom during load"):
                exec(compile(script, "<load_err>", "exec"), ns_err)
            self.assertNotIn("hf_read", ns_err)
            self.assertNotIn("HF_TOKEN", ns_err)
            self.assertNotIn("HF_TOKEN", os.environ)

    def test_transformers_load_fails_clearly_when_cuda_unavailable(self):
        script = runners.build_load_script("transformers", selection=self._base_selection())
        fake_torch = _make_fake_torch(cuda_available=False)
        fake_tf, fake_tf_pipes = _make_fake_transformers()
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                exec(compile(script, "<load_nogpu>", "exec"), {})

    def test_transformers_load_parameters_passthrough_overrides_defaults_guards_token_and_affects_cache_key(self):
        script_a = runners.build_load_script(
            "transformers",
            selection=self._base_selection(),
            load_parameters={
                "torch_dtype": "float16",
                "device_map": "balanced",
                "attn_implementation": "sdpa",
                "token": "hf_should_never_override",
                "model_kwargs": {"low_cpu_mem_usage": True, "token": "hf_nested_ignored"},
            },
            use_drive_cache=True,
            has_hf_token=True,
        )
        script_b = runners.build_load_script(
            "transformers",
            selection=self._base_selection(),
            load_parameters={"torch_dtype": "bfloat16"},
            use_drive_cache=True,
            has_hf_token=True,
        )
        fake_torch = _make_fake_torch()
        fake_tf, fake_tf_pipes = _make_fake_transformers()

        ns = {"hf_read": "hf_real_token"}
        with (
            _drive_path_sandbox(),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_tf, "transformers.pipelines": fake_tf_pipes}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            _, r1 = _exec_script(script_a, ns, "<load_a>")
            ns["hf_read"] = "hf_real_token"
            _, r2 = _exec_script(script_a, ns, "<load_a_warm>")
            ns["hf_read"] = "hf_real_token"
            _, r3 = _exec_script(script_b, ns, "<load_b>")

        self.assertEqual(r1["cache_source"], "hub")
        self.assertEqual(r2["cache_source"], "memory")
        self.assertEqual(r3["cache_source"], "hub")
        pipe_calls = [c[2] for c in fake_tf.calls if c[0] == "pipeline"]
        self.assertEqual(len(pipe_calls), 2)
        self.assertEqual(pipe_calls[0]["torch_dtype"], "float16")
        self.assertEqual(pipe_calls[0]["device_map"], "balanced")
        self.assertEqual(pipe_calls[0]["attn_implementation"], "sdpa")
        self.assertEqual(pipe_calls[0]["token"], "hf_real_token")
        self.assertEqual(
            pipe_calls[0]["model_kwargs"],
            {"cache_dir": runners.DEFAULT_DRIVE_CACHE_DIR + "/hf", "low_cpu_mem_usage": True},
        )
        self.assertEqual(pipe_calls[1]["torch_dtype"], "bfloat16")


class TestOtherRunnerLoadScripts(unittest.TestCase):
    def test_sglang_load_launches_server_passes_flags_token_checks_health_and_restarts_on_dead_health(self):
        sha = "b" * 40
        script = runners.build_load_script(
            "sglang",
            selection={"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": sha, "kind": "text-generation"},
            trust_remote_code=True,
            has_hf_token=True,
            load_parameters={
                "mem_fraction_static": 0.85,
                "enable_metrics": True,
                "disable_radix_cache": False,
                "lora_paths": ["a=path1", "b=path2"],
                "extra_args": ["--quantization", "fp8"],
            },
        )
        fake_torch = _make_fake_torch(gpu_name="NVIDIA A100")
        spawned = []
        health_states = [200, 200, 500, 200]

        class _FakeProc:
            def __init__(self, cmd, env, log_handle):
                self.cmd = cmd
                self.env = env
                self.log_handle = log_handle
                self.returncode = None
                self.terminated = False

            def poll(self):
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = 0

            def kill(self):
                self.returncode = -9

            def wait(self, timeout=None):
                self.returncode = 0 if self.returncode is None else self.returncode
                return self.returncode

        def _fake_popen(cmd, **kwargs):
            p = _FakeProc(list(cmd), dict(kwargs.get("env") or {}), kwargs.get("stderr"))
            spawned.append(p)
            return p

        def _fake_urlopen(url, timeout=None):
            status = health_states.pop(0)
            if status != 200:
                raise OSError("connection refused")
            resp = mock.MagicMock()
            resp.status = 200
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        ns = {"hf_read": "hf_sglang_secret"}
        self.addCleanup(_cleanup_ns, ns)
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch("subprocess.Popen", side_effect=_fake_popen),
            mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen),
            mock.patch("time.sleep", return_value=None),
        ):
            _, r1 = _exec_script(script, ns, "<sglang_load_1>")
            self.assertNotIn("hf_read", ns)
            self.assertNotIn("HF_TOKEN", os.environ)
            # Second load -> health returns 200 -> memory hit, no new Popen
            ns["hf_read"] = "hf_sglang_secret"
            _, r2 = _exec_script(script, ns, "<sglang_load_warm>")
            # Third load -> health check fails (500/exc) -> terminates old proc & restarts!
            ns["hf_read"] = "hf_sglang_secret"
            _, r3 = _exec_script(script, ns, "<sglang_load_recover>")

        self.assertEqual(r1["runner"], "sglang")
        self.assertEqual(r1["cache_source"], "hub")
        self.assertEqual(r2["cache_source"], "memory")
        self.assertEqual(r3["cache_source"], "hub")
        self.assertEqual(len(spawned), 2)
        self.assertTrue(spawned[0].terminated)

        cmd = spawned[0].cmd
        self.assertEqual(cmd[:3], [sys.executable, "-m", "sglang.launch_server"])
        self.assertIn("--model-path", cmd)
        self.assertIn("Qwen/Qwen2.5-7B-Instruct", cmd)
        self.assertIn("--host", cmd)
        self.assertIn("127.0.0.1", cmd)
        self.assertIn("--port", cmd)
        self.assertIn("30000", cmd)
        self.assertIn("--trust-remote-code", cmd)
        self.assertIn("--revision", cmd)
        self.assertIn(sha, cmd)
        self.assertIn("--mem-fraction-static", cmd)
        self.assertIn("0.85", cmd)
        self.assertIn("--enable-metrics", cmd)
        self.assertNotIn("--disable-radix-cache", cmd)
        self.assertEqual(cmd.count("--lora-paths"), 2)
        self.assertIn("--quantization", cmd)
        self.assertIn("fp8", cmd)
        self.assertEqual(spawned[0].env.get("HF_TOKEN"), "hf_sglang_secret")

    def test_sglang_load_fails_fast_with_stderr_tail_when_server_exits_early(self):
        script = runners.build_load_script(
            "sglang",
            selection={"repo": "org/bad-model", "revision": None, "kind": "text-generation"},
        )
        fake_torch = _make_fake_torch()

        class _DeadProc:
            returncode = 1

            def __init__(self, log_file):
                if log_file is not None:
                    log_file.write(b"CUDA OOM: failed to allocate KV cache\n")
                    log_file.flush()

            def poll(self):
                return self.returncode

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return self.returncode

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch("subprocess.Popen", side_effect=lambda cmd, **kw: _DeadProc(kw.get("stderr"))),
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA OOM"):
                exec(compile(script, "<sglang_dead>", "exec"), {})

    def test_sglang_load_rejects_unsafe_load_parameter_flag_names_and_extra_args(self):
        sel = {"repo": "org/m", "revision": None}
        with self.assertRaises(ValueError):
            runners.build_load_script("sglang", selection=sel, load_parameters={"bad key": 1})
        with self.assertRaises(ValueError):
            runners.build_load_script("sglang", selection=sel, load_parameters={"extra_args": ["not-a-flag"]})
        with self.assertRaises(ValueError):
            runners.build_load_script("sglang", selection=sel, load_parameters={"extra_args": ["--ok\nbad"]})
        for reserved in ({"host": "0.0.0.0"}, {"port": 9999}, {"model_path": "evil/repo"}, {"extra_args": ["--port=9999"]}):
            with self.subTest(reserved=reserved):
                with self.assertRaises(ValueError):
                    runners.build_load_script("sglang", selection=sel, load_parameters=reserved)

    def test_ultralytics_load_handles_huggingface_pt_and_official_drive_cached_weight(self):
        fake_torch = _make_fake_torch()
        yolo_calls = []

        class _FakeYOLO:
            def __init__(self, weight, **kwargs):
                yolo_calls.append((weight, kwargs))
                self.task = "detect"

        fake_ultra = types.ModuleType("ultralytics")
        fake_ultra.YOLO = _FakeYOLO

        hf_calls = []
        fake_hf = types.ModuleType("huggingface_hub")

        class _FakeHfApi:
            def list_repo_files(self, **kwargs):
                hf_calls.append(("list_repo_files", kwargs))
                return ["README.md", "weights/best.pt"]

        def _fake_download(**kwargs):
            hf_calls.append(("hf_hub_download", kwargs))
            return "/content/drive/MyDrive/my-cache/hf/weights-best.pt"

        fake_hf.HfApi = _FakeHfApi
        fake_hf.hf_hub_download = _fake_download

        # 1. Hugging Face .pt source
        hf_script = runners.build_load_script(
            "ultralytics",
            selection={"repo": "org/yolo-custom", "revision": "c" * 40, "source": "huggingface"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
            has_hf_token=True,
            load_parameters={"task": "segment", "verbose": False},
        )
        ns = {"hf_read": "hf_yolo_tok"}
        with (
            _drive_path_sandbox(),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "ultralytics": fake_ultra, "huggingface_hub": fake_hf}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            _, r_hf = _exec_script(hf_script, ns, "<yolo_hf>")
            self.assertNotIn("hf_read", ns)

        self.assertEqual(r_hf["runner"], "ultralytics")
        self.assertEqual(hf_calls[1][1]["filename"], "weights/best.pt")
        self.assertEqual(hf_calls[1][1]["token"], "hf_yolo_tok")
        self.assertEqual(hf_calls[1][1]["cache_dir"], "/content/drive/MyDrive/my-cache/hf")
        self.assertEqual(yolo_calls[0], ("/content/drive/MyDrive/my-cache/hf/weights-best.pt", {"task": "segment", "verbose": False}))

        # 2. Official weight with pre-existing Drive cache file
        official_script = runners.build_load_script(
            "ultralytics",
            selection={"repo": "yolo11n.pt", "revision": None, "source": "ultralytics"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
        )
        with (
            _drive_path_sandbox() as tmp_drive,
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "ultralytics": fake_ultra}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            ultra_dir = os.path.join(tmp_drive, "my-cache", "ultralytics")
            os.makedirs(ultra_dir, exist_ok=True)
            with open(os.path.join(ultra_dir, "yolo11n.pt"), "wb") as f:
                f.write(b"fake-pt")
            _, r_off = _exec_script(official_script, {}, "<yolo_official>")

        self.assertEqual(r_off["cache_source"], "drive")
        self.assertEqual(yolo_calls[1][0], "/content/drive/MyDrive/my-cache/ultralytics/yolo11n.pt")

    def test_diffusers_load_installs_video_deps_passes_load_parameters_and_moves_to_cuda(self):
        script = runners.build_load_script(
            "diffusers",
            selection={"repo": "org/text2video", "revision": "d" * 40, "kind": "text-to-video"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
            load_parameters={"variant": "fp16", "custom_option": "enabled"},
        )
        fake_torch = _make_fake_torch(bf16=False)
        diff_calls = []

        class _FakePipe:
            def __init__(self):
                self.moved_to = None

            def to(self, device):
                self.moved_to = device
                return self

        class _FakeDiffusionPipeline:
            @staticmethod
            def from_pretrained(model_name, **kwargs):
                diff_calls.append((model_name, kwargs))
                return _FakePipe()

        fake_diff = types.ModuleType("diffusers")
        fake_diff.DiffusionPipeline = _FakeDiffusionPipeline
        installed_cmds = []

        def _fake_find_spec(name, *args, **kwargs):
            return None if name in ("imageio", "imageio_ffmpeg") else object()

        ns = {}
        with (
            _drive_path_sandbox(),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch, "diffusers": fake_diff}),
            mock.patch("importlib.util.find_spec", side_effect=_fake_find_spec),
            mock.patch("shutil.which", return_value=None),
            mock.patch("subprocess.run", side_effect=lambda cmd, **kw: installed_cmds.append(list(cmd))),
        ):
            _, result = _exec_script(script, ns, "<diffusers_load>")

        self.assertEqual(result["runner"], "diffusers")
        self.assertEqual(result["installed_packages"], ["imageio", "imageio-ffmpeg"])
        self.assertEqual(diff_calls[0][0], "org/text2video")
        self.assertEqual(diff_calls[0][1]["cache_dir"], "/content/drive/MyDrive/my-cache/hf")
        self.assertEqual(diff_calls[0][1]["torch_dtype"], "float16")
        self.assertEqual(diff_calls[0][1]["variant"], "fp16")
        self.assertEqual(diff_calls[0][1]["custom_option"], "enabled")
        self.assertEqual(ns["_PANEL_STATE"]["pipeline"].moved_to, "cuda")

    def test_custom_load_exposes_expected_variables_persists_state_and_allows_empty_code(self):
        code = (
            "STATE['seen'] = {\n"
            "    'model': MODEL_NAME,\n"
            "    'rev': REVISION,\n"
            "    'tok': HF_TOKEN,\n"
            "    'cache': CACHE_DIR,\n"
            "    'root': DRIVE_CACHE_ROOT,\n"
            "    'params': PARAMETERS,\n"
            "    'load_params': LOAD_PARAMETERS,\n"
            "}\n"
        )
        script = runners.build_load_script(
            "custom",
            selection={"repo": "org/minimax-h3", "revision": "e" * 40, "kind": "custom-video"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
            has_hf_token=True,
            custom_load_code=code,
            parameters={"fps": 24},
            load_parameters={"dtype": "bf16"},
        )
        fake_torch = _make_fake_torch(gpu_name="NVIDIA H100")
        ns = {"hf_read": "hf_custom_tok"}
        with (
            _drive_path_sandbox(),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
            mock.patch("importlib.util.find_spec", return_value=object()),
        ):
            _, result = _exec_script(script, ns, "<custom_load>")
            self.assertNotIn("hf_read", ns)
            self.assertNotIn("HF_TOKEN", ns)

        self.assertEqual(result["runner"], "custom")
        self.assertEqual(result["gpu"], "NVIDIA H100")
        self.assertEqual(
            ns["_PANEL_STATE"]["state"]["seen"],
            {
                "model": "org/minimax-h3",
                "rev": "e" * 40,
                "tok": "hf_custom_tok",
                "cache": "/content/drive/MyDrive/my-cache/hf",
                "root": "/content/drive/MyDrive/my-cache",
                "params": {"fps": 24},
                "load_params": {"dtype": "bf16"},
            },
        )

        # Empty custom_load_code is also allowed
        empty_script = runners.build_load_script("custom", selection={"repo": "custom-only"}, custom_load_code="")
        ns_empty = {}
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            _, res_empty = _exec_script(empty_script, ns_empty, "<custom_empty>")
        self.assertEqual(res_empty["runner"], "custom")
        self.assertEqual(ns_empty["_PANEL_STATE"]["state"], {})


def _make_fake_pil():
    pil_pkg = types.ModuleType("PIL")
    image_mod = types.ModuleType("PIL.Image")

    class _FakeImage:
        def __init__(self, data=b"PNGDATA", mode="RGB"):
            self.data = data
            self.mode = mode
            self.saved_paths = []

        def convert(self, mode):
            return _FakeImage(self.data, mode)

        def save(self, fp, format=None):
            payload = b"\x89PNG\r\n\x1a\n" + (self.data if isinstance(self.data, bytes) else b"IMG")
            if isinstance(fp, str):
                self.saved_paths.append(fp)
                with open(fp, "wb") as f:
                    f.write(payload)
            else:
                fp.write(payload)

    def _open(fp):
        if isinstance(fp, str):
            with open(fp, "rb") as f:
                return _FakeImage(f.read())
        return _FakeImage(fp.read())

    def _fromarray(arr):
        return _FakeImage(b"ARRAY_IMG")

    image_mod.Image = _FakeImage
    image_mod.open = _open
    image_mod.fromarray = _fromarray
    pil_pkg.Image = image_mod
    return pil_pkg, image_mod


class TestInferScripts(unittest.TestCase):
    def test_build_infer_script_validates_arguments(self):
        with self.assertRaises(ValueError):
            runners.build_infer_script("auto", payload={})
        with self.assertRaises(ValueError):
            runners.build_infer_script("transformers", payload="not-a-dict")
        with self.assertRaises(ValueError):
            runners.build_infer_script("transformers", payload={}, staged_files="bad")
        with self.assertRaises(ValueError):
            runners.build_infer_script("custom", payload={}, custom_infer_code="   ")

    def test_transformers_infer_passes_arbitrary_parameters_chat_messages_vlm_image_and_counts_tokens(self):
        import base64

        fake_torch = _make_fake_torch()
        fake_pil, fake_pil_img = _make_fake_pil()
        seen = []

        def _fake_pipe(value, **options):
            seen.append((value, options))
            return [
                {
                    "generated_text": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello world from gpu"},
                    ]
                }
            ]

        _fake_pipe.task = "image-text-to-text"
        _fake_pipe.tokenizer = types.SimpleNamespace(
            encode=lambda text, add_special_tokens=False: text.split()
        )

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "cat.png")
            with open(img_path, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nFAKEPNG")

            script = runners.build_infer_script(
                "transformers",
                payload={
                    "prompt": "Describe this cat",
                    "parameters": {
                        "max_new_tokens": 64,
                        "do_sample": False,
                        "future_engine_knob": {"nested": True},
                    },
                },
                staged_files=[{"path": img_path, "name": "cat.png", "mime": "image/png"}],
            )
            ns = {
                "_PANEL_STATE": {
                    "runner": "transformers",
                    "mode": "pipeline",
                    "pipeline": _fake_pipe,
                    "task": "image-text-to-text",
                    "model_name": "org/vlm",
                }
            }
            self.addCleanup(_cleanup_ns, ns)
            with mock.patch.dict(sys.modules, {"torch": fake_torch, "PIL": fake_pil, "PIL.Image": fake_pil_img}):
                _, res = _exec_script(script, ns, "<tf_infer>")

        self.assertEqual(res, {"done": True, "tokens": 4})
        self.assertEqual(fake_torch.inference_mode_entries, 1)
        self.assertEqual(ns["_PANEL_OUTPUT"]["text"], "hello world from gpu")
        self.assertEqual(ns["_PANEL_OUTPUT"]["tokens"], 4)
        # Arbitrary engine parameters passed straight through untouched
        self.assertEqual(
            seen[0][1],
            {"max_new_tokens": 64, "do_sample": False, "future_engine_knob": {"nested": True}},
        )
        # VLM prompt+image structured into multimodal chat message
        self.assertEqual(seen[0][0][0]["role"], "user")
        self.assertEqual(seen[0][0][0]["content"][0]["type"], "image")
        self.assertEqual(seen[0][0][0]["content"][1], {"type": "text", "text": "Describe this cat"})

        # Also verify legacy image_base64 + audio staged file + causal_lm fallback mode
        b64_img = base64.b64encode(b"\x89PNG\r\n\x1a\nLEGACY").decode("ascii")
        script_legacy = runners.build_infer_script(
            "transformers",
            payload={"prompt": "Look", "image_base64": b64_img, "parameters": {"temperature": 0.1}},
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "PIL": fake_pil, "PIL.Image": fake_pil_img}):
            _exec_script(script_legacy, ns, "<tf_infer_b64>")
        self.assertEqual(seen[1][1], {"temperature": 0.1})

    def test_sglang_infer_forwards_all_parameters_converts_images_and_raises_on_http_error(self):
        import urllib.error

        captured_reqs = []

        def _fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            captured_reqs.append((req.full_url, body))
            reply = {
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "A tabby cat"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            }
            resp = mock.MagicMock()
            resp.status = 200
            resp.read.return_value = json.dumps(reply).encode("utf-8")
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "photo.jpg")
            with open(img_path, "wb") as f:
                f.write(b"\xff\xd8\xffJPEGDATA")

            script = runners.build_infer_script(
                "sglang",
                payload={
                    "messages": [{"role": "user", "content": "What is in this image?"}],
                    "parameters": {
                        "temperature": 0.3,
                        "top_k": 50,
                        "guided_json": {"type": "object"},
                        "chat_template_kwargs": {"enable_thinking": True},
                    },
                },
                staged_files=[{"path": img_path, "name": "photo.jpg", "mime": "image/jpeg"}],
            )
            ns = {
                "_PANEL_STATE": {
                    "runner": "sglang",
                    "url": "http://127.0.0.1:30000",
                    "model_name": "Qwen/Qwen2.5-VL-7B",
                }
            }
            self.addCleanup(_cleanup_ns, ns)
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                _, res = _exec_script(script, ns, "<sglang_infer>")

            # HTTP != 200 raises a clear error
            def _http_500(req, timeout=None):
                raise urllib.error.HTTPError(
                    req.full_url, 500, "Internal Server Error", {}, io.BytesIO(b'{"error":"engine boom"}')
                )

            with mock.patch("urllib.request.urlopen", side_effect=_http_500):
                with self.assertRaisesRegex(RuntimeError, "500"):
                    exec(compile(script, "<sglang_err>", "exec"), ns)

        self.assertEqual(res, {"done": True, "tokens": 3})
        self.assertEqual(ns["_PANEL_OUTPUT"]["text"], "A tabby cat")
        self.assertEqual(ns["_PANEL_OUTPUT"]["tokens"], 3)
        self.assertEqual(ns["_PANEL_OUTPUT"]["value"]["id"], "chatcmpl-1")
        url, sent = captured_reqs[0]
        self.assertEqual(url, "http://127.0.0.1:30000/v1/chat/completions")
        # Transparent pass-through of arbitrary SGLang/OpenAI parameters
        self.assertEqual(sent["temperature"], 0.3)
        self.assertEqual(sent["top_k"], 50)
        self.assertEqual(sent["guided_json"], {"type": "object"})
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": True})
        content_blocks = sent["messages"][0]["content"]
        self.assertEqual(content_blocks[0], {"type": "text", "text": "What is in this image?"})
        self.assertEqual(content_blocks[1]["type"], "image_url")
        self.assertTrue(content_blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

        # Prompt + non-chat completion params route to /v1/completions with params untouched
        comp_reqs = []

        def _fake_comp_urlopen(req, timeout=None):
            comp_reqs.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            reply = {
                "choices": [{"text": "    return a + b"}],
                "usage": {"completion_tokens": 5},
            }
            resp = mock.MagicMock()
            resp.status = 200
            resp.read.return_value = json.dumps(reply).encode("utf-8")
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        comp_script = runners.build_infer_script(
            "sglang",
            payload={
                "prompt": "def add(a, b):\n",
                "parameters": {"suffix": "\nprint(add(1, 2))", "max_tokens": 32, "min_p": 0.05},
            },
        )
        with mock.patch("urllib.request.urlopen", side_effect=_fake_comp_urlopen):
            _, comp_res = _exec_script(comp_script, ns, "<sglang_comp>")
        self.assertEqual(comp_res, {"done": True, "tokens": 5})
        self.assertEqual(comp_reqs[0][0], "http://127.0.0.1:30000/v1/completions")
        self.assertEqual(comp_reqs[0][1]["suffix"], "\nprint(add(1, 2))")
        self.assertEqual(comp_reqs[0][1]["min_p"], 0.05)
        self.assertEqual(ns["_PANEL_OUTPUT"]["text"], "    return a + b")

    def test_ultralytics_infer_extracts_boxes_passes_parameters_and_saves_annotated_png(self):
        fake_pil, fake_pil_img = _make_fake_pil()
        predict_calls = []

        class _FakeArray:
            def __init__(self, values):
                self._v = values

            def tolist(self):
                return list(self._v)

        class _FakeBox:
            def __init__(self, cls_id, conf, xyxy):
                self.cls = [cls_id]
                self.conf = [conf]
                self.xyxy = [_FakeArray(xyxy)]

        class _FakeResult:
            names = {0: "person", 16: "dog"}
            boxes = [
                _FakeBox(0, 0.94, [10.0, 20.0, 100.0, 200.0]),
                _FakeBox(16, 0.87, [120.0, 50.0, 220.0, 180.0]),
            ]

            def plot(self):
                return fake_pil_img.Image(b"ANNOTATED")

        class _FakeModel:
            names = {0: "person", 16: "dog"}

            def predict(self, source, **options):
                predict_calls.append((source, options))
                return [_FakeResult()]

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "street.jpg")
            with open(img_path, "wb") as f:
                f.write(b"FAKEJPG")

            script = runners.build_infer_script(
                "ultralytics",
                payload={"parameters": {"conf": 0.35, "iou": 0.5, "agnostic_nms": True}},
                staged_files=[{"path": img_path, "name": "street.jpg", "mime": "image/jpeg"}],
            )
            ns = {"_PANEL_STATE": {"runner": "ultralytics", "model": _FakeModel(), "task": "detect"}}
            self.addCleanup(_cleanup_ns, ns)
            with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_pil_img}):
                _, res = _exec_script(script, ns, "<yolo_infer>")

            self.assertEqual(res, {"done": True, "tokens": None})
            self.assertEqual(predict_calls, [(img_path, {"conf": 0.35, "iou": 0.5, "agnostic_nms": True})])
            out = ns["_PANEL_OUTPUT"]
            self.assertEqual(
                out["value"]["boxes"],
                [
                    {"class_id": 0, "label": "person", "confidence": 0.94, "xyxy": [10.0, 20.0, 100.0, 200.0]},
                    {"class_id": 16, "label": "dog", "confidence": 0.87, "xyxy": [120.0, 50.0, 220.0, 180.0]},
                ],
            )
            self.assertEqual(len(out["artifacts"]), 1)
            art = out["artifacts"][0]
            self.assertEqual(art["name"], "annotated.png")
            self.assertEqual(art["mime"], "image/png")
            self.assertEqual(art["kind"], "image")
            self.assertTrue(os.path.isfile(art["path"]))

    def test_diffusers_infer_saves_image_and_video_artifacts_with_passthrough_parameters(self):
        fake_torch = _make_fake_torch()
        fake_pil, fake_pil_img = _make_fake_pil()
        pipe_calls = []

        # 1. Image generation
        def _img_pipe(**kwargs):
            pipe_calls.append(kwargs)
            return types.SimpleNamespace(images=[fake_pil_img.Image(b"GEN_IMG")])

        img_script = runners.build_infer_script(
            "diffusers",
            payload={
                "prompt": "A neon skyline",
                "parameters": {"num_inference_steps": 25, "guidance_scale": 6.5, "custom_sched_arg": 7},
            },
        )
        ns_img = {"_PANEL_STATE": {"runner": "diffusers", "pipeline": _img_pipe, "task": "text-to-image"}}
        self.addCleanup(_cleanup_ns, ns_img)
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "PIL": fake_pil, "PIL.Image": fake_pil_img}):
            _, r_img = _exec_script(img_script, ns_img, "<diff_img>")

        self.assertEqual(r_img, {"done": True, "tokens": None})
        self.assertEqual(
            pipe_calls[0],
            {"prompt": "A neon skyline", "num_inference_steps": 25, "guidance_scale": 6.5, "custom_sched_arg": 7},
        )
        art_img = ns_img["_PANEL_OUTPUT"]["artifacts"][0]
        self.assertEqual(art_img["name"], "output.png")
        self.assertEqual(art_img["mime"], "image/png")
        self.assertTrue(os.path.isfile(art_img["path"]))

        # 2. Video generation
        fake_diff_utils = types.ModuleType("diffusers.utils")

        def _fake_export_to_video(frames, output_video_path, fps=8):
            with open(output_video_path, "wb") as f:
                f.write(b"FTYPMP4VIDEO")
            return output_video_path

        fake_diff_utils.export_to_video = _fake_export_to_video
        fake_diff_pkg = types.ModuleType("diffusers")
        fake_diff_pkg.utils = fake_diff_utils

        def _vid_pipe(**kwargs):
            pipe_calls.append(kwargs)
            return types.SimpleNamespace(frames=[[b"f1", b"f2", b"f3"]])

        vid_script = runners.build_infer_script(
            "diffusers",
            payload={"prompt": "Ocean waves", "parameters": {"num_frames": 16, "fps": 12}},
        )
        ns_vid = {"_PANEL_STATE": {"runner": "diffusers", "pipeline": _vid_pipe, "task": "text-to-video"}}
        self.addCleanup(_cleanup_ns, ns_vid)
        with mock.patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "PIL": fake_pil,
                "PIL.Image": fake_pil_img,
                "diffusers": fake_diff_pkg,
                "diffusers.utils": fake_diff_utils,
            },
        ):
            _, r_vid = _exec_script(vid_script, ns_vid, "<diff_vid>")

        self.assertEqual(r_vid, {"done": True, "tokens": None})
        art_vid = ns_vid["_PANEL_OUTPUT"]["artifacts"][0]
        self.assertEqual(art_vid["name"], "output.mp4")
        self.assertEqual(art_vid["mime"], "video/mp4")
        self.assertEqual(art_vid["kind"], "video")
        self.assertTrue(os.path.isfile(art_vid["path"]))

    def test_custom_infer_exposes_context_and_collects_result_and_artifacts(self):
        custom_code = (
            "import os\n"
            "out_file = os.path.join(ARTIFACT_DIR, 'clip.mp4')\n"
            "with open(out_file, 'wb') as f:\n"
            "    f.write(b'CUSTOM_VIDEO')\n"
            "add_artifact(out_file)\n"
            "RESULT = {'echo_prompt': PAYLOAD['prompt'], 'param': PARAMETERS['seed'], 'state': STATE['loaded'], 'files': len(INPUT_FILES)}\n"
        )
        script = runners.build_infer_script(
            "custom",
            payload={"prompt": "make clip", "parameters": {"seed": 42}},
            staged_files=[{"path": "/tmp/in.png", "name": "in.png", "mime": "image/png"}],
            custom_infer_code=custom_code,
        )
        ns = {"_PANEL_STATE": {"runner": "custom", "state": {"loaded": True}, "task": "custom"}}
        _, res = _exec_script(script, ns, "<custom_infer>")

        self.assertEqual(res, {"done": True, "tokens": None})
        out = ns["_PANEL_OUTPUT"]
        self.assertEqual(
            out["value"],
            {"echo_prompt": "make clip", "param": 42, "state": True, "files": 1},
        )
        self.assertEqual(len(out["artifacts"]), 1)
        self.assertEqual(out["artifacts"][0]["name"], "clip.mp4")
        self.assertEqual(out["artifacts"][0]["mime"], "video/mp4")
        self.assertEqual(out["artifacts"][0]["kind"], "video")
        _cleanup_ns(ns)

    def test_transformers_infer_supports_causal_lm_mode_audio_and_openai_image_url_messages(self):
        import base64

        fake_torch = _make_fake_torch()
        fake_pil, fake_pil_img = _make_fake_pil()

        # 1. causal_lm fallback mode
        gen_calls = []

        class _FakeTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return "CHAT:" + msgs[-1]["content"]

            def __call__(self, prompt, return_tensors="pt"):
                return {"input_ids": [[10, 20, 30]]}

            def decode(self, ids, skip_special_tokens=True):
                return "generated reply"

        class _FakeModel:
            device = "cuda:0"

            def generate(self, **kwargs):
                gen_calls.append(kwargs)
                return [[10, 20, 30, 40, 41]]

        ns_lm = {
            "_PANEL_STATE": {
                "runner": "transformers",
                "mode": "causal_lm",
                "model": _FakeModel(),
                "tokenizer": _FakeTok(),
                "task": "text-generation",
            }
        }
        self.addCleanup(_cleanup_ns, ns_lm)
        lm_script = runners.build_infer_script(
            "transformers",
            payload={
                "messages": [{"role": "user", "content": "hi"}],
                "parameters": {"max_new_tokens": 16, "repetition_penalty": 1.1},
            },
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _, res_lm = _exec_script(lm_script, ns_lm, "<tf_causal_lm>")
        self.assertEqual(res_lm, {"done": True, "tokens": 2})
        self.assertEqual(ns_lm["_PANEL_OUTPUT"]["text"], "generated reply")
        self.assertEqual(gen_calls[0]["repetition_penalty"], 1.1)

        # 2. Audio file + OpenAI image_url data URI in messages
        pipe_seen = []

        def _audio_or_msg_pipe(value, **opts):
            pipe_seen.append((value, opts))
            return {"text": "transcribed audio"}

        _audio_or_msg_pipe.task = "automatic-speech-recognition"
        ns_pipe = {"_PANEL_STATE": {"runner": "transformers", "mode": "pipeline", "pipeline": _audio_or_msg_pipe}}
        self.addCleanup(_cleanup_ns, ns_pipe)
        audio_script = runners.build_infer_script(
            "transformers",
            payload={"parameters": {"return_timestamps": True}},
            staged_files=[{"path": "/tmp/sample.wav", "name": "sample.wav", "mime": "audio/wav"}],
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            _exec_script(audio_script, ns_pipe, "<tf_audio>")
        self.assertEqual(pipe_seen[0], ("/tmp/sample.wav", {"return_timestamps": True}))
        self.assertEqual(ns_pipe["_PANEL_OUTPUT"]["text"], "transcribed audio")

        b64_png = base64.b64encode(b"\x89PNG\r\n\x1a\nDATA").decode("ascii")
        vlm_script = runners.build_infer_script(
            "transformers",
            payload={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ]
            },
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "PIL": fake_pil, "PIL.Image": fake_pil_img}):
            _exec_script(vlm_script, ns_pipe, "<tf_vlm_datauri>")
        converted_block = pipe_seen[1][0][0]["content"][0]
        self.assertEqual(converted_block["type"], "image")
        self.assertIsInstance(converted_block["image"], fake_pil_img.Image)

    def test_infer_raises_clear_error_when_runner_not_loaded_or_ultralytics_missing_media(self):
        script = runners.build_infer_script("transformers", payload={"prompt": "hi"})
        with self.assertRaisesRegex(RuntimeError, "not loaded"):
            exec(compile(script, "<unloaded>", "exec"), {})

        fake_pil, fake_pil_img = _make_fake_pil()
        yolo_script = runners.build_infer_script("ultralytics", payload={})
        ns_yolo = {"_PANEL_STATE": {"runner": "ultralytics", "model": object(), "task": "detect"}}
        self.addCleanup(_cleanup_ns, ns_yolo)
        with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_pil_img}):
            with self.assertRaisesRegex(ValueError, "image or video"):
                exec(compile(yolo_script, "<yolo_nomedia>", "exec"), ns_yolo)


class TestReturnScriptAndEndToEnd(unittest.TestCase):
    def test_build_return_script_validates_byte_limits(self):
        for bad in (0, -1, True, False, "1024", None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runners.build_return_script(max_json_bytes=bad)
                with self.assertRaises(ValueError):
                    runners.build_return_script(max_artifact_bytes=bad)

    def test_return_script_serializes_pil_tensors_bytes_and_base64_artifacts(self):
        import base64

        fake_pil, fake_pil_img = _make_fake_pil()

        class _FakeTensor:
            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return [[1, 2], [3, 4]]

        with tempfile.TemporaryDirectory() as tmp:
            art_path = os.path.join(tmp, "out.mp4")
            with open(art_path, "wb") as f:
                f.write(b"MP4BYTES")

            ns = {
                "_PANEL_OUTPUT": {
                    "text": "summary",
                    "value": {
                        "img": fake_pil_img.Image(b"PILPAYLOAD"),
                        "tensor": _FakeTensor(),
                        "raw": b"\x00\x01\x02",
                    },
                    "tokens": 11,
                    "artifacts": [
                        {"path": art_path, "name": "out.mp4", "mime": "video/mp4", "kind": "video"}
                    ],
                }
            }
            script = runners.build_return_script()
            with mock.patch.dict(sys.modules, {"PIL": fake_pil, "PIL.Image": fake_pil_img}):
                _, result = _exec_script(script, ns, "<return>")

        self.assertEqual(result["text"], "summary")
        self.assertEqual(result["tokens"], 11)
        self.assertEqual(result["value"]["tensor"], [[1, 2], [3, 4]])
        self.assertEqual(result["value"]["img"]["mime"], "image/png")
        self.assertTrue(base64.b64decode(result["value"]["img"]["base64"]).endswith(b"PILPAYLOAD"))
        self.assertEqual(base64.b64decode(result["value"]["raw"]["base64"]), b"\x00\x01\x02")
        self.assertEqual(
            result["artifacts"],
            [
                {
                    "name": "out.mp4",
                    "mime": "video/mp4",
                    "kind": "video",
                    "base64": base64.b64encode(b"MP4BYTES").decode("ascii"),
                }
            ],
        )

    def test_return_script_enforces_json_limit_artifact_limit_missing_output_and_nan(self):
        with self.assertRaisesRegex(RuntimeError, "output"):
            exec(compile(runners.build_return_script(), "<ret_missing>", "exec"), {})

        # JSON size limit
        ns_big_json = {"_PANEL_OUTPUT": {"text": "x" * 200, "value": {"blob": "y" * 200}, "tokens": None, "artifacts": []}}
        with self.assertRaisesRegex(ValueError, "limit"):
            exec(compile(runners.build_return_script(max_json_bytes=64), "<ret_json_cap>", "exec"), ns_big_json)

        # NaN rejected
        ns_nan = {"_PANEL_OUTPUT": {"text": "nan", "value": {"score": float("nan")}, "tokens": None, "artifacts": []}}
        with self.assertRaises(ValueError):
            exec(compile(runners.build_return_script(), "<ret_nan>", "exec"), ns_nan)

        # Artifact size limit
        with tempfile.TemporaryDirectory() as tmp:
            big_art = os.path.join(tmp, "huge.bin")
            with open(big_art, "wb") as f:
                f.write(b"A" * 128)
            ns_big_art = {
                "_PANEL_OUTPUT": {
                    "text": "ok",
                    "value": {},
                    "tokens": None,
                    "artifacts": [{"path": big_art, "name": "huge.bin", "mime": "application/octet-stream", "kind": "file"}],
                }
            }
            with self.assertRaisesRegex(ValueError, "limit"):
                exec(compile(runners.build_return_script(max_artifact_bytes=64), "<ret_art_cap>", "exec"), ns_big_art)

    def test_end_to_end_load_infer_return_in_shared_kernel_namespace(self):
        import base64

        fake_torch = _make_fake_torch(gpu_name="NVIDIA L4")
        load_script = runners.build_load_script(
            "custom",
            selection={"repo": "org/custom-h3", "revision": None, "kind": "text-to-video"},
            custom_load_code="STATE['prefix'] = 'H3:' + LOAD_PARAMETERS['variant']",
            load_parameters={"variant": "turbo"},
        )
        infer_script = runners.build_infer_script(
            "custom",
            payload={"prompt": "sunrise", "parameters": {"steps": 12}},
            custom_infer_code=(
                "import os\n"
                "p = os.path.join(ARTIFACT_DIR, 'render.png')\n"
                "with open(p, 'wb') as f:\n"
                "    f.write(b'PNG_OUT')\n"
                "add_artifact(p, mime='image/png')\n"
                "RESULT = f\"{STATE['prefix']}:{PAYLOAD['prompt']}:{PARAMETERS['steps']}\"\n"
            ),
        )
        return_script = runners.build_return_script()

        ns = {}
        self.addCleanup(_cleanup_ns, ns)
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            _, load_res = _exec_script(load_script, ns, "<e2e_load>")
            _, infer_res = _exec_script(infer_script, ns, "<e2e_infer>")
            _, ret_res = _exec_script(return_script, ns, "<e2e_return>")

        self.assertEqual(load_res["runner"], "custom")
        self.assertEqual(infer_res, {"done": True, "tokens": None})
        self.assertEqual(ret_res["text"], "H3:turbo:sunrise:12")
        self.assertEqual(ret_res["value"], "H3:turbo:sunrise:12")
        self.assertEqual(len(ret_res["artifacts"]), 1)
        self.assertEqual(base64.b64decode(ret_res["artifacts"][0]["base64"]), b"PNG_OUT")

    def test_custom_runner_exposes_emit_hud_and_unified_drive_output_mirroring(self):
        from pathlib import Path

        fake_torch = _make_fake_torch(gpu_name="NVIDIA H100")
        with _drive_path_sandbox() as drive_tmp:
            real_copy2 = shutil.copy2

            def _remap_path(p):
                if isinstance(p, str) and (
                    p == "/content/drive/MyDrive" or p.startswith("/content/drive/MyDrive/")
                ):
                    return drive_tmp + p.removeprefix("/content/drive/MyDrive")
                return p

            load_script = runners.build_load_script(
                "custom",
                selection={"repo": "org/train-lora", "revision": None, "kind": "training"},
                use_drive_cache=True,
                drive_cache_dir="/content/drive/MyDrive/studio",
                custom_load_code=(
                    "emit_hud({'stage': 'load', 'datasets': DRIVE_DATASETS_DIR})\n"
                    "STATE['nb_dir'] = DRIVE_NOTEBOOKS_DIR\n"
                ),
            )
            infer_script = runners.build_infer_script(
                "custom",
                payload={"_job_id": "abcdef0123456789abcdef0123456789", "parameters": {"epochs": 3}},
                custom_infer_code=(
                    "import os\n"
                    "emit_hud({'epoch': 1, 'loss': 0.42})\n"
                    "p = os.path.join(ARTIFACT_DIR, 'ckpt.bin')\n"
                    "with open(p, 'wb') as f:\n"
                    "    f.write(b'CKPT_DATA')\n"
                    "add_artifact(p, mime='application/octet-stream')\n"
                    "RESULT = {'drive_out': DRIVE_OUTPUT_DIR, 'nb_dir': STATE['nb_dir']}\n"
                ),
            )
            return_script = runners.build_return_script()
            ns = {}
            self.addCleanup(_cleanup_ns, ns)
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch}),
                mock.patch("shutil.copy2", side_effect=lambda s, d, *a, **kw: real_copy2(_remap_path(s), _remap_path(d), *a, **kw)),
            ):
                load_out, _ = _exec_script(load_script, ns, "<hud_load>")
                infer_out, _ = _exec_script(infer_script, ns, "<hud_infer>")
                _, ret_res = _exec_script(return_script, ns, "<hud_return>")

            self.assertIn('COLAB_HUD {"stage": "load", "datasets": "/content/drive/MyDrive/studio/datasets"}', load_out)
            self.assertIn('COLAB_HUD {"epoch": 1, "loss": 0.42}', infer_out)
            expected_drive_out = "/content/drive/MyDrive/studio/outputs/abcdef0123456789abcdef0123456789"
            self.assertEqual(ret_res["value"]["drive_out"], expected_drive_out)
            self.assertEqual(ret_res["value"]["nb_dir"], "/content/drive/MyDrive/studio/notebooks")
            self.assertEqual(ret_res["drive_output_dir"], expected_drive_out)
            mirrored = Path(drive_tmp) / "studio" / "outputs" / "abcdef0123456789abcdef0123456789" / "ckpt.bin"
            self.assertTrue(mirrored.is_file())
            self.assertEqual(mirrored.read_bytes(), b"CKPT_DATA")

    def test_runners_module_imports_only_python_stdlib(self):
        import ast
        from pathlib import Path

        tree = ast.parse(Path(runners.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {"colab_backend", "hub", "jobs", "kernel_step"}
        self.assertTrue(imported.isdisjoint(forbidden), f"Forbidden sibling imports: {imported & forbidden}")
        non_stdlib = imported - sys.stdlib_module_names
        self.assertEqual(non_stdlib, set(), f"Non-stdlib imports found: {non_stdlib}")

    def test_drive_safetensors_shim_stages_from_drive_and_sets_fast_non_vault_hf_env(self):
        script = runners.build_load_script(
            "custom",
            selection={"repo": "org/demo", "kind": "custom"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
            custom_load_code=(
                "import safetensors.torch as st_torch\n"
                "STATE['loaded'] = st_torch.load_file('/content/drive/MyDrive/my-cache/hf/model.safetensors')\n"
            ),
        )
        self.assertIn("--link-mode=copy", script)
        self.assertIn("HF_HUB_DISABLE_IMPLICIT_TOKEN", script)
        self.assertIn("HF_XET_HIGH_PERFORMANCE", script)
        self.assertIn("_install_drive_safetensors_shim", script)

        fake_torch = _make_fake_torch()
        seen_paths = []
        fake_st = types.ModuleType("safetensors")
        fake_st_torch = types.ModuleType("safetensors.torch")

        def _fake_safe_open(path, framework="pt", device="cpu"):
            seen_paths.append(("safe_open", path))
            return {}

        def _fake_load_file(path, device="cpu"):
            seen_paths.append(("load_file", path))
            if str(path).startswith("/content/drive/"):
                raise OSError("mmap unsupported on FUSE")
            return {"ok": True, "path": path}

        fake_st.safe_open = _fake_safe_open
        fake_st_torch.safe_open = _fake_safe_open
        fake_st_torch.load_file = _fake_load_file
        fake_st_torch.load = lambda raw: {"bytes_len": len(raw)}
        fake_st.torch = fake_st_torch

        ns = {}
        real_stat = os.stat
        real_open = open
        real_realpath = os.path.realpath
        with _drive_path_sandbox() as tmp_drive:
            def _remap(p):
                if isinstance(p, str) and p.startswith("/content/drive/MyDrive"):
                    return tmp_drive + p[len("/content/drive/MyDrive"):]
                return p

            hf_dir = os.path.join(tmp_drive, "my-cache", "hf")
            os.makedirs(hf_dir, exist_ok=True)
            with real_open(os.path.join(hf_dir, "model.safetensors"), "wb") as f:
                f.write(b"FAKE_SAFETENSORS_DATA")

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch},
                ),
                mock.patch("importlib.util.find_spec", return_value=object()),
                mock.patch("os.path.realpath", side_effect=lambda p: p if isinstance(p, str) and p.startswith("/content/drive/MyDrive") else real_realpath(p)),
                mock.patch("os.stat", side_effect=lambda p, *a, **kw: real_stat(_remap(p), *a, **kw)),
                mock.patch("builtins.open", side_effect=lambda p, *a, **kw: real_open(_remap(p), *a, **kw)),
            ):
                _, res = _exec_script(script, ns, "<drive_st_shim>")
                self.assertEqual(os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN"), "1")
                self.assertEqual(os.environ.get("HF_XET_HIGH_PERFORMANCE"), "1")
                self.assertEqual(os.environ.get("HF_HUB_DISABLE_SYMLINKS"), "1")
                self.assertEqual(os.environ.get("HF_HUB_DISABLE_SHARED_BLOBS"), "1")

        self.assertEqual(res["runner"], "custom")
        self.assertEqual(len(seen_paths), 1)
        self.assertEqual(seen_paths[0][0], "load_file")
        self.assertTrue(
            seen_paths[0][1].startswith("/tmp/colab-drive-stage/"),
            f"expected Drive safetensors file to be staged to local SSD, got {seen_paths[0][1]}",
        )
        # Clean up staged temp file
        try:
            os.remove(seen_paths[0][1])
        except OSError:
            pass

    def test_drive_first_hf_shim_prefers_drive_offline_and_falls_back_only_on_miss(self):
        script = runners.build_load_script(
            "custom",
            selection={"repo": "org/model", "kind": "custom"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/my-cache",
            custom_load_code=(
                "import huggingface_hub\n"
                "STATE['hit'] = huggingface_hub.hf_hub_download('org/model', 'weights.gguf', cache_dir=CACHE_DIR)\n"
                "STATE['miss'] = huggingface_hub.hf_hub_download('org/model', 'missing.gguf', cache_dir=CACHE_DIR)\n"
                "STATE['snap1'] = huggingface_hub.snapshot_download('org/base', cache_dir=CACHE_DIR)\n"
                "STATE['snap2'] = huggingface_hub.snapshot_download('org/base', cache_dir=CACHE_DIR)\n"
            ),
        )
        fake_torch = _make_fake_torch()
        hf_calls = []
        snap_calls = []

        with _drive_path_sandbox() as tmp_drive:
            hf_dir = os.path.join(tmp_drive, "my-cache", "hf")
            cached_gguf = os.path.join(hf_dir, "models--org--model", "snapshots", "rev1", "weights.gguf")
            missing_gguf = os.path.join(hf_dir, "models--org--model", "snapshots", "rev1", "missing.gguf")
            base_snap = os.path.join(hf_dir, "models--org--base", "snapshots", "rev1")
            os.makedirs(os.path.dirname(cached_gguf), exist_ok=True)
            os.makedirs(base_snap, exist_ok=True)
            with open(cached_gguf, "wb") as f:
                f.write(b"GGUF_WEIGHTS" * 1000)

            def _remap(p):
                if isinstance(p, str) and p.startswith("/content/drive/MyDrive"):
                    return tmp_drive + p[len("/content/drive/MyDrive"):]
                return p

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hfd = types.ModuleType("huggingface_hub.file_download")
            fake_snap_mod = types.ModuleType("huggingface_hub._snapshot_download")

            def _fake_hf_dl(repo_id, filename, **kwargs):
                hf_calls.append((repo_id, filename, bool(kwargs.get("local_files_only"))))
                if filename == "weights.gguf":
                    return "/content/drive/MyDrive/my-cache/hf/models--org--model/snapshots/rev1/weights.gguf"
                if kwargs.get("local_files_only"):
                    raise FileNotFoundError("not in local cache")
                with open(missing_gguf, "wb") as f:
                    f.write(b"DOWNLOADED_NOW")
                return "/content/drive/MyDrive/my-cache/hf/models--org--model/snapshots/rev1/missing.gguf"

            def _fake_snap_dl(repo_id, **kwargs):
                snap_calls.append((repo_id, bool(kwargs.get("local_files_only"))))
                return "/content/drive/MyDrive/my-cache/hf/models--org--base/snapshots/rev1"

            fake_hf.hf_hub_download = _fake_hf_dl
            fake_hfd.hf_hub_download = _fake_hf_dl
            fake_hf.snapshot_download = _fake_snap_dl
            fake_snap_mod.snapshot_download = _fake_snap_dl

            real_open = open
            real_getsize = os.path.getsize
            real_isfile = os.path.isfile
            real_isdir = os.path.isdir
            real_listdir = os.listdir
            real_walk = os.walk
            ns = {}
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "huggingface_hub": fake_hf,
                        "huggingface_hub.file_download": fake_hfd,
                        "huggingface_hub._snapshot_download": fake_snap_mod,
                    },
                ),
                mock.patch("importlib.util.find_spec", return_value=object()),
                mock.patch("builtins.open", side_effect=lambda p, *a, **kw: real_open(_remap(p), *a, **kw)),
                mock.patch("os.path.getsize", side_effect=lambda p: real_getsize(_remap(p))),
                mock.patch("os.path.isfile", side_effect=lambda p: real_isfile(_remap(p))),
                mock.patch("os.path.isdir", side_effect=lambda p: real_isdir(_remap(p))),
                mock.patch("os.listdir", side_effect=lambda p=".": real_listdir(_remap(p))),
                mock.patch("os.walk", side_effect=lambda p, *a, **kw: real_walk(_remap(p), *a, **kw)),
            ):
                stdout, res = _exec_script(script, ns, "<drive_first_shim>")

        self.assertEqual(res["cache_source"], "drive")
        # weights.gguf hit Drive offline with ZERO online fallback call!
        self.assertEqual(
            hf_calls,
            [
                ("org/model", "weights.gguf", True),
                ("org/model", "missing.gguf", True),
                ("org/model", "missing.gguf", False),
            ],
        )
        # snapshot_download: 1st call checked offline (no complete marker) -> verified/downloaded online & wrote marker;
        # 2nd call hit offline ONLY with ZERO online network request!
        self.assertEqual(
            snap_calls,
            [
                ("org/base", True),
                ("org/base", False),
                ("org/base", True),
            ],
        )
        self.assertIn("Cache hit in Google Drive: org/model/weights.gguf", stdout)
        self.assertIn("org/model/missing.gguf not cached in Google Drive", stdout)
        self.assertIn("Complete model cache hit in Google Drive: org/base", stdout)

    def test_drive_api_mode_pulls_and_pushes_via_drive_api_to_local_nvme_without_fuse_or_token_leak(self):
        script = runners.build_load_script(
            "custom",
            selection={"repo": "org/tiny", "kind": "custom"},
            use_drive_cache=True,
            drive_cache_dir="/content/drive/MyDrive/api-cache-test",
            custom_load_code=(
                "import huggingface_hub, os\n"
                "assert CACHE_DIR.startswith('/tmp/colab-drive-cache-'), CACHE_DIR\n"
                # Explicitly pass local_files_only=False just like transformers & diffusers do!
                "STATE['p'] = huggingface_hub.hf_hub_download('org/tiny', 'w.gguf', cache_dir=CACHE_DIR, local_files_only=False)\n"
            ),
        )
        local_dirs = runners.local_drive_cache_subdirs("/content/drive/MyDrive/api-cache-test")
        # Clean up any prior run
        shutil.rmtree(local_dirs["root"], ignore_errors=True)
        try:
            # In-memory fake Google Drive v3 API backing store
            drive_folders = {}  # (parent_id, name) -> id
            drive_files = {}    # file_id -> {"parent": ..., "name": ..., "bytes": b"..."}
            upload_sessions = {}
            seq = {"n": 0}

            def _new_id(prefix):
                seq["n"] += 1
                return f"{prefix}-{seq['n']}"

            class FakeResp:
                def __init__(self, status_code=200, payload=None, raw_bytes=b"", headers=None):
                    self.status_code = status_code
                    self.ok = 200 <= status_code < 300
                    self._payload = payload
                    self._raw = raw_bytes if raw_bytes else (json.dumps(payload).encode("utf-8") if payload is not None else b"")
                    self.headers = headers or {}
                    self.text = self._raw.decode("utf-8", errors="ignore")

                def json(self):
                    return self._payload if self._payload is not None else json.loads(self._raw.decode("utf-8"))

                def iter_content(self, chunk_size=1024):
                    for i in range(0, len(self._raw), chunk_size):
                        yield self._raw[i : i + chunk_size]

            class FakeSession:
                def __init__(self):
                    self.headers = {}

                def request(self, method, url, params=None, headers=None, json=None, data=None, stream=False, timeout=None):
                    params = params or {}
                    headers = headers or {}
                    if url.startswith("https://upload.session/"):
                        sid = url.rsplit("/", 1)[-1]
                        meta = upload_sessions[sid]
                        buf = bytes(data or b"")
                        fid = meta.get("existing_id") or _new_id("file")
                        drive_files[fid] = {"parent": meta["parent"], "name": meta["name"], "bytes": buf}
                        return FakeResp(200, {"id": fid, "size": str(len(buf))})
                    if url.startswith("https://www.googleapis.com/upload/drive/v3/files"):
                        import json as _j
                        meta_in = _j.loads(data.decode("utf-8"))
                        existing_id = url.rsplit("/", 1)[-1] if method == "PATCH" else None
                        parent = (meta_in.get("parents") or [drive_files[existing_id]["parent"]])[0]
                        sid = _new_id("up")
                        upload_sessions[sid] = {"parent": parent, "name": meta_in["name"], "existing_id": existing_id}
                        return FakeResp(200, {}, headers={"Location": f"https://upload.session/{sid}"})
                    if method == "POST" and url == "https://www.googleapis.com/drive/v3/files":
                        parent = json["parents"][0]
                        name = json["name"]
                        fid = _new_id("dir")
                        drive_folders[(parent, name)] = fid
                        return FakeResp(200, {"id": fid, "name": name})
                    if method == "GET" and url == "https://www.googleapis.com/drive/v3/files":
                        q = params.get("q", "")
                        import re as _re
                        m_parent = _re.search(r"'([^']+)' in parents", q)
                        m_name = _re.search(r"name = '([^']+)'", q)
                        parent = m_parent.group(1) if m_parent else None
                        name = m_name.group(1) if m_name else None
                        is_folder = "application/vnd.google-apps.folder" in q
                        if is_folder:
                            fid = drive_folders.get((parent, name))
                            return FakeResp(200, {"files": [{"id": fid, "name": name}] if fid else []})
                        matches = [
                            {"id": fid, "name": info["name"], "size": str(len(info["bytes"]))}
                            for fid, info in drive_files.items()
                            if info["parent"] == parent and (name is None or info["name"] == name)
                        ]
                        return FakeResp(200, {"files": matches})
                    if method == "GET" and url.startswith("https://www.googleapis.com/drive/v3/files/"):
                        fid = url.rsplit("/", 1)[-1]
                        return FakeResp(200, raw_bytes=drive_files[fid]["bytes"])
                    raise AssertionError(f"Unexpected request {method} {url}")

            fake_requests = types.ModuleType("requests")
            fake_requests.Session = FakeSession
            fake_requests.RequestException = OSError

            hf_online_downloads = []

            def _make_fake_hf():
                mod = types.ModuleType("huggingface_hub")
                fd = types.ModuleType("huggingface_hub.file_download")

                def _hf_dl(repo_id, filename, cache_dir=None, local_files_only=False, **kw):
                    repo_dir = os.path.join(cache_dir, "models--" + repo_id.replace("/", "--"))
                    ref_path = os.path.join(repo_dir, "refs", "main")
                    if local_files_only:
                        if not os.path.isfile(ref_path):
                            raise FileNotFoundError("no ref")
                        with open(ref_path) as _rf_read:
                            rev = _rf_read.read().strip()
                        p = os.path.join(repo_dir, "snapshots", rev, filename)
                        if not os.path.isfile(p):
                            raise FileNotFoundError("no file")
                        return p
                    hf_online_downloads.append((repo_id, filename))
                    os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
                    with open(ref_path, "w") as rf:
                        rf.write("rev999")
                    p = os.path.join(repo_dir, "snapshots", "rev999", filename)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    with open(p, "wb") as wf:
                        wf.write(b"MODEL_BYTES_FROM_HF_123456")
                    return p

                mod.hf_hub_download = _hf_dl
                fd.hf_hub_download = _hf_dl
                return mod, fd

            fake_torch = _make_fake_torch()
            auth_payload = json.dumps({"access_token": "ya29.test_api_tok", "quota_project": "proj-test"})

            # Run 1 (Cold VM): misses Drive -> downloads from HF -> backs up to Google Drive API!
            fake_hf1, fake_hfd1 = _make_fake_hf()
            ns1 = {"_drive_api_auth_json": auth_payload}
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch, "requests": fake_requests, "huggingface_hub": fake_hf1, "huggingface_hub.file_download": fake_hfd1}),
                mock.patch("importlib.util.find_spec", return_value=object()),
            ):
                out1, res1 = _exec_script(script, ns1, "<drive_api_run1>")
            self.assertEqual(res1["cache_source"], "hub")
            self.assertEqual(hf_online_downloads, [("org/tiny", "w.gguf")])
            self.assertNotIn("_drive_api_auth_json", ns1, "Drive token must be scrubbed after load")
            self.assertIn("Google Drive backup complete: org/tiny", out1)

            # Wipe Colab local NVMe completely (simulates a BRAND NEW Colab VM!)
            shutil.rmtree(local_dirs["root"], ignore_errors=True)

            # Run 2 (Brand new VM, ZERO OAuth popup): pulls straight from Google Drive API -> ZERO HF downloads!
            fake_hf2, fake_hfd2 = _make_fake_hf()
            ns2 = {"_drive_api_auth_json": auth_payload}
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch, "requests": fake_requests, "huggingface_hub": fake_hf2, "huggingface_hub.file_download": fake_hfd2}),
                mock.patch("importlib.util.find_spec", return_value=object()),
            ):
                out2, res2 = _exec_script(script, ns2, "<drive_api_run2>")
            self.assertEqual(res2["cache_source"], "drive")
            self.assertEqual(hf_online_downloads, [("org/tiny", "w.gguf")], "Run 2 on new VM must NOT re-download from HF!")
            self.assertTrue(os.path.isfile(ns2["_PANEL_STATE"]["state"]["p"]))
            with open(ns2["_PANEL_STATE"]["state"]["p"], "rb") as _vf:
                self.assertEqual(_vf.read(), b"MODEL_BYTES_FROM_HF_123456")
            self.assertNotIn("_drive_api_auth_json", ns2)
        finally:
            shutil.rmtree(local_dirs["root"], ignore_errors=True)

    def test_custom_runner_exposes_drive_output_dir_and_return_recursively_uploads_nested_training_checkpoints(self):
        drive_dir = "/content/drive/MyDrive/colab-train-out-test"
        local_dirs = runners.local_drive_cache_subdirs(drive_dir)
        shutil.rmtree(local_dirs["root"], ignore_errors=True)
        try:
            load_script = runners.build_load_script(
                "custom",
                selection={"repo": "org/base-llm", "revision": "rev123"},
                use_drive_cache=True,
                drive_cache_dir=drive_dir,
                custom_load_code=(
                    "STATE['load_vars'] = {\n"
                    "    'out': DRIVE_OUTPUT_DIR,\n"
                    "    'outs': DRIVE_OUTPUTS_DIR,\n"
                    "    'cache': CACHE_DIR,\n"
                    "}\n"
                ),
            )
            infer_script = runners.build_infer_script(
                "custom",
                payload={"_job_id": "aabbccdd01", "parameters": {"epochs": 1}, "load_parameters": {"lora_r": 8}},
                custom_infer_code=(
                    "import os\n"
                    "ckpt = os.path.join(DRIVE_OUTPUT_DIR, 'lora_adapter')\n"
                    "os.makedirs(ckpt, exist_ok=True)\n"
                    "with open(os.path.join(ckpt, 'adapter_config.json'), 'w') as f: f.write('{\"r\": 8}')\n"
                    "with open(os.path.join(ckpt, 'adapter_model.bin'), 'wb') as f: f.write(b'WEIGHTS_DATA')\n"
                    "with open(os.path.join(DRIVE_OUTPUT_DIR, 'summary.json'), 'w') as f: f.write('{\"loss\": 0.12}')\n"
                    "with open(os.path.join(DRIVE_OUTPUT_DIR, '.ignored.tmp'), 'w') as f: f.write('skip')\n"
                    "RESULT = {\n"
                    "    'model': MODEL_NAME,\n"
                    "    'rev': REVISION,\n"
                    "    'cache': CACHE_DIR,\n"
                    "    'lp': LOAD_PARAMETERS,\n"
                    "    'out': DRIVE_OUTPUT_DIR,\n"
                    "}\n"
                ),
            )
            ret_script = runners.build_return_script()

            drive_folders = {("root", "outputs"): "outputs-fid"}
            uploaded_records = {}
            upload_sessions = {}
            seq = {"n": 0}

            def _next(prefix):
                seq["n"] += 1
                return f"{prefix}-{seq['n']}"

            class _Resp:
                def __init__(self, status_code=200, payload=None, headers=None):
                    self.status_code = status_code
                    self.ok = 200 <= status_code < 300
                    self._payload = payload or {}
                    self.headers = headers or {}
                    self.text = json.dumps(self._payload)

                def json(self):
                    return self._payload

            class _Sess:
                def __init__(self):
                    self.headers = {}

                def request(self, method, url, params=None, headers=None, json=None, data=None, stream=False, timeout=None):
                    if method == "GET":
                        return self.get(url, params=params, timeout=timeout)
                    if method == "POST":
                        return self.post(url, params=params, headers=headers, json=json, data=data, timeout=timeout)
                    if method == "PUT":
                        return self.put(url, headers=headers, data=data, timeout=timeout)
                    raise AssertionError(f"Unexpected {method} {url}")

                def get(self, url, params=None, timeout=None):
                    q = (params or {}).get("q", "")
                    import re as _re
                    mp = _re.search(r"'([^']+)' in parents", q)
                    mn = _re.search(r"name = '([^']+)'", q)
                    fid = drive_folders.get((mp.group(1), mn.group(1))) if (mp and mn) else None
                    return _Resp(200, {"files": [{"id": fid}] if fid else []})

                def post(self, url, params=None, headers=None, json=None, data=None, timeout=None):
                    if url == "https://www.googleapis.com/drive/v3/files":
                        parent = json["parents"][0]
                        name = json["name"]
                        fid = _next("dir")
                        drive_folders[(parent, name)] = fid
                        return _Resp(200, {"id": fid})
                    if url == "https://www.googleapis.com/upload/drive/v3/files":
                        import json as _j
                        meta = _j.loads(data.decode("utf-8"))
                        sid = _next("up")
                        upload_sessions[sid] = {
                            "parent": meta["parents"][0],
                            "name": meta["name"],
                            "buf": bytearray(),
                            "content_ranges": [],
                        }
                        return _Resp(200, {}, headers={"Location": f"https://upload.session/{sid}"})
                    raise AssertionError(f"Unexpected POST {url}")

                def put(self, url, headers=None, data=None, timeout=None):
                    sid = url.rsplit("/", 1)[-1]
                    s = upload_sessions[sid]
                    s["buf"].extend(data or b"")
                    if headers and "Content-Range" in headers:
                        s["content_ranges"].append(headers["Content-Range"])
                    fid = _next("file")
                    uploaded_records[(s["parent"], s["name"])] = {
                        "bytes": bytes(s["buf"]),
                        "ranges": list(s["content_ranges"]),
                    }
                    return _Resp(200, {"id": fid})

            fake_requests = types.ModuleType("requests")
            fake_requests.Session = _Sess
            fake_requests.RequestException = OSError
            fake_torch = _make_fake_torch()
            auth_payload = json.dumps({"access_token": "ya29.ret_tok", "quota_project": "proj-1"})
            ns = {
                "_PANEL_DRIVE_META": {
                    "mode": "drive_api",
                    "local_subdirs": local_dirs,
                    "display_root": drive_dir,
                    "outputs_folder_id": "outputs-fid",
                },
                "_drive_api_auth_json": auth_payload,
            }
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch, "requests": fake_requests}),
                mock.patch("importlib.util.find_spec", return_value=object()),
            ):
                _exec_script(load_script, ns, "<custom_train_load>")
                self.assertEqual(ns["_PANEL_STATE"]["state"]["load_vars"]["out"], local_dirs["outputs"])
                self.assertEqual(ns["_PANEL_STATE"]["state"]["load_vars"]["outs"], local_dirs["outputs"])

                _exec_script(infer_script, ns, "<custom_train_infer>")
                ns["_drive_api_auth_json"] = auth_payload
                ret_out, ret_res = _exec_script(ret_script, ns, "<custom_train_return>")

            self.assertEqual(ret_res["value"]["model"], "org/base-llm")
            self.assertEqual(ret_res["value"]["rev"], "rev123")
            self.assertEqual(ret_res["value"]["cache"], local_dirs["hf"])
            self.assertEqual(ret_res["value"]["lp"], {"lora_r": 8})
            self.assertEqual(ret_res["drive_output_dir"], f"{drive_dir}/outputs/aabbccdd01")
            self.assertIn("Synced 3 output file(s) to Google Drive", ret_out)

            # Verify nested lora_adapter subfolder & files uploaded with Content-Range while .ignored.tmp skipped
            outputs_fid = ns["_PANEL_STATE"]["drive_meta"]["outputs_folder_id"]
            job_fid = drive_folders[(outputs_fid, "aabbccdd01")]
            lora_fid = drive_folders[(job_fid, "lora_adapter")]
            self.assertEqual(uploaded_records[(job_fid, "summary.json")]["bytes"], b'{"loss": 0.12}')
            self.assertEqual(uploaded_records[(lora_fid, "adapter_config.json")]["bytes"], b'{"r": 8}')
            self.assertEqual(uploaded_records[(lora_fid, "adapter_model.bin")]["bytes"], b"WEIGHTS_DATA")
            self.assertTrue(uploaded_records[(lora_fid, "adapter_model.bin")]["ranges"][0].startswith("bytes 0-11/12"))
            self.assertNotIn((job_fid, ".ignored.tmp"), uploaded_records)
        finally:
            shutil.rmtree(local_dirs["root"], ignore_errors=True)

    def test_drive_api_resumes_from_paginated_drive_folder_without_manifest_and_avoids_reupload(self):
        drive_dir = "/content/drive/MyDrive/api-resume-test"
        local_dirs = runners.local_drive_cache_subdirs(drive_dir)
        shutil.rmtree(local_dirs["root"], ignore_errors=True)
        try:
            drive_folders = {
                ("root", "api-resume-test"): "dir-root",
                ("dir-root", "hf-cache"): "dir-hf",
                ("dir-root", "ultralytics"): "dir-ul",
                ("dir-root", "outputs"): "dir-out",
                ("dir-hf", "models--org--big"): "dir-repo",
            }
            # Simulate prior interrupted upload: a.bin (matching size) and c.bin (truncated mismatch) on Drive, NO _manifest.json!
            drive_files = {
                "file-existing-a": {"parent": "dir-repo", "name": "snapshots__rev1__a.bin", "bytes": b"A" * 16},
                "file-stale-c": {"parent": "dir-repo", "name": "snapshots__rev1__c.bin", "bytes": b"OLD"},
            }
            upload_sessions = {}
            upload_events = []
            seq = {"n": 0}

            def _new_id(prefix):
                seq["n"] += 1
                return f"{prefix}-{seq['n']}"

            class FakeResp:
                def __init__(self, status_code=200, payload=None, raw_bytes=b"", headers=None):
                    self.status_code = status_code
                    self.ok = 200 <= status_code < 300
                    self._payload = payload
                    self._raw = raw_bytes if raw_bytes else (json.dumps(payload).encode("utf-8") if payload is not None else b"")
                    self.headers = headers or {}
                    self.text = self._raw.decode("utf-8", errors="ignore")

                def json(self):
                    return self._payload if self._payload is not None else json.loads(self._raw.decode("utf-8"))

                def iter_content(self, chunk_size=1024):
                    for i in range(0, len(self._raw), chunk_size):
                        yield self._raw[i : i + chunk_size]

            class FakeSession:
                def __init__(self):
                    self.headers = {}

                def request(self, method, url, params=None, headers=None, json=None, data=None, stream=False, timeout=None):
                    params = params or {}
                    if url.startswith("https://upload.session/"):
                        sid = url.rsplit("/", 1)[-1]
                        meta = upload_sessions[sid]
                        buf = bytes(data or b"")
                        fid = meta.get("existing_id") or _new_id("file")
                        drive_files[fid] = {"parent": meta["parent"], "name": meta["name"], "bytes": buf}
                        upload_events.append((meta["method"], meta["name"], fid, len(buf)))
                        return FakeResp(200, {"id": fid, "size": str(len(buf))})
                    if url.startswith("https://www.googleapis.com/upload/drive/v3/files"):
                        import json as _j
                        meta_in = _j.loads(data.decode("utf-8"))
                        existing_id = url.rsplit("/", 1)[-1] if method == "PATCH" else None
                        parent = (meta_in.get("parents") or [drive_files[existing_id]["parent"]])[0]
                        sid = _new_id("up")
                        upload_sessions[sid] = {"parent": parent, "name": meta_in["name"], "existing_id": existing_id, "method": method}
                        return FakeResp(200, {}, headers={"Location": f"https://upload.session/{sid}"})
                    if method == "POST" and url == "https://www.googleapis.com/drive/v3/files":
                        fid = _new_id("dir")
                        drive_folders[(json["parents"][0], json["name"])] = fid
                        return FakeResp(200, {"id": fid, "name": json["name"]})
                    if method == "GET" and url == "https://www.googleapis.com/drive/v3/files":
                        import re as _re
                        q = params.get("q", "")
                        parent = _re.search(r"'([^']+)' in parents", q).group(1)
                        m_name = _re.search(r"name = '([^']+)'", q)
                        name = m_name.group(1) if m_name else None
                        if "application/vnd.google-apps.folder" in q:
                            fid = drive_folders.get((parent, name))
                            return FakeResp(200, {"files": [{"id": fid, "name": name}] if fid else []})
                        matches = [
                            {"id": fid, "name": info["name"], "size": str(len(info["bytes"]))}
                            for fid, info in drive_files.items()
                            if info["parent"] == parent and (name is None or info["name"] == name)
                        ]
                        # Paginate 1 item per page when listing folder files to exercise pageToken loop
                        if name is None and len(matches) > 1:
                            idx = int(params.get("pageToken", "0"))
                            page = matches[idx : idx + 1]
                            nxt = str(idx + 1) if idx + 1 < len(matches) else None
                            body = {"files": page}
                            if nxt:
                                body["nextPageToken"] = nxt
                            return FakeResp(200, body)
                        return FakeResp(200, {"files": matches})
                    if method == "GET" and url.startswith("https://www.googleapis.com/drive/v3/files/"):
                        fid = url.rsplit("/", 1)[-1]
                        return FakeResp(200, raw_bytes=drive_files[fid]["bytes"])
                    raise AssertionError(f"Unexpected request {method} {url}")

            fake_requests = types.ModuleType("requests")
            fake_requests.Session = FakeSession
            fake_requests.RequestException = OSError

            script = runners.build_load_script(
                "custom",
                selection={"repo": "org/big", "kind": "custom"},
                use_drive_cache=True,
                drive_cache_dir=drive_dir,
                custom_load_code=(
                    "import os\n"
                    "repo_dir = os.path.join(CACHE_DIR, 'models--org--big')\n"
                    "os.makedirs(os.path.join(repo_dir, 'refs'), exist_ok=True)\n"
                    "os.makedirs(os.path.join(repo_dir, 'snapshots', 'rev1'), exist_ok=True)\n"
                    "with open(os.path.join(repo_dir, 'refs', 'main'), 'w') as _f: _f.write('rev1')\n"
                    "with open(os.path.join(repo_dir, 'snapshots', 'rev1', 'a.bin'), 'wb') as _f: _f.write(b'A' * 16)\n"
                    "with open(os.path.join(repo_dir, 'snapshots', 'rev1', 'b.bin'), 'wb') as _f: _f.write(b'B' * 12)\n"
                    "with open(os.path.join(repo_dir, 'snapshots', 'rev1', 'c.bin'), 'wb') as _f: _f.write(b'C' * 20)\n"
                ),
            )
            fake_torch = _make_fake_torch()
            auth_payload = json.dumps({"access_token": "ya29.resume_tok", "quota_project": "proj-1"})
            ns = {"_drive_api_auth_json": auth_payload}
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.dict(sys.modules, {"torch": fake_torch, "requests": fake_requests}),
                mock.patch("importlib.util.find_spec", return_value=object()),
            ):
                out, _ = _exec_script(script, ns, "<drive_resume>")

            self.assertIn("Resumed existing files on Drive: org/big", out)
            uploaded_names = [e[1] for e in upload_events]
            # a.bin matched size on Drive -> skipped completely!
            self.assertNotIn("snapshots__rev1__a.bin", uploaded_names)
            # b.bin uploaded fresh via POST
            self.assertIn(("POST", "snapshots__rev1__b.bin", 12), [(m, n, sz) for m, n, _fid, sz in upload_events])
            # c.bin existed with wrong size -> overwritten in-place via PATCH on file-stale-c
            self.assertIn(("PATCH", "snapshots__rev1__c.bin", "file-stale-c", 20), upload_events)
            # _manifest.json persisted with all 3 snapshot files including adopted a.bin!
            mf_raw = next(v["bytes"] for v in drive_files.values() if v["name"] == "_manifest.json")
            mf = json.loads(mf_raw.decode("utf-8"))
            self.assertEqual(mf["files"]["snapshots/rev1/a.bin"]["file_id"], "file-existing-a")
            self.assertIn("snapshots/rev1/b.bin", mf["files"])
            self.assertEqual(mf["files"]["snapshots/rev1/c.bin"]["file_id"], "file-stale-c")
        finally:
            shutil.rmtree(local_dirs["root"], ignore_errors=True)

    def test_drive_api_partial_cache_avoids_blobs_crash_and_bg_sync_is_nonblocking(self):
        import threading

        drive_dir = "/content/drive/MyDrive/api-partial-bg-test"
        local_dirs = runners.local_drive_cache_subdirs(drive_dir)
        shutil.rmtree(local_dirs["root"], ignore_errors=True)
        try:
            rev = "a" * 40
            drive_folders = {
                ("root", "api-partial-bg-test"): "dir-root",
                ("dir-root", "hf-cache"): "dir-hf",
                ("dir-root", "ultralytics"): "dir-ul",
                ("dir-root", "outputs"): "dir-out",
                ("dir-hf", "models--org--huge"): "dir-repo",
            }
            partial_manifest = {
                "version": 1,
                "repo_id": "org/huge",
                "complete_markers": [],
                "files": {
                    "refs/main": {"file_id": "f-ref", "size": len(rev)},
                    f"snapshots/{rev}/part1.safetensors": {"file_id": "f-p1", "size": 24},
                },
            }
            drive_files = {
                "f-mf": {"parent": "dir-repo", "name": "_manifest.json", "bytes": json.dumps(partial_manifest).encode("utf-8")},
                "f-ref": {"parent": "dir-repo", "name": "refs__main", "bytes": rev.encode("utf-8")},
                "f-p1": {"parent": "dir-repo", "name": f"snapshots__{rev}__part1.safetensors", "bytes": b"1" * 24},
            }
            upload_sessions = {}
            bg_done_event = threading.Event()
            seq = {"n": 0}

            def _new_id(prefix):
                seq["n"] += 1
                return f"{prefix}-{seq['n']}"

            class FakeResp:
                def __init__(self, status_code=200, payload=None, raw_bytes=b"", headers=None):
                    self.status_code = status_code
                    self.ok = 200 <= status_code < 300
                    self._payload = payload
                    self._raw = raw_bytes if raw_bytes else (json.dumps(payload).encode("utf-8") if payload is not None else b"")
                    self.headers = headers or {}
                    self.text = self._raw.decode("utf-8", errors="ignore")

                def json(self):
                    return self._payload if self._payload is not None else json.loads(self._raw.decode("utf-8"))

                def iter_content(self, chunk_size=1024):
                    for i in range(0, len(self._raw), chunk_size):
                        yield self._raw[i : i + chunk_size]

            class FakeSession:
                def __init__(self):
                    self.headers = {}

                def request(self, method, url, params=None, headers=None, json=None, data=None, stream=False, timeout=None):
                    params = params or {}
                    if url.startswith("https://upload.session/"):
                        sid = url.rsplit("/", 1)[-1]
                        meta = upload_sessions[sid]
                        buf = bytes(data or b"")
                        fid = meta.get("existing_id") or _new_id("file")
                        drive_files[fid] = {"parent": meta["parent"], "name": meta["name"], "bytes": buf}
                        if meta["name"] == "_manifest.json":
                            parsed = json_mod.loads(buf.decode("utf-8"))
                            if f"snapshots/{rev}/part2.safetensors" in parsed.get("files", {}):
                                bg_done_event.set()
                        return FakeResp(200, {"id": fid, "size": str(len(buf))})
                    if url.startswith("https://www.googleapis.com/upload/drive/v3/files"):
                        meta_in = json_mod.loads(data.decode("utf-8"))
                        existing_id = url.rsplit("/", 1)[-1] if method == "PATCH" else None
                        parent = (meta_in.get("parents") or [drive_files[existing_id]["parent"]])[0]
                        sid = _new_id("up")
                        upload_sessions[sid] = {"parent": parent, "name": meta_in["name"], "existing_id": existing_id}
                        return FakeResp(200, {}, headers={"Location": f"https://upload.session/{sid}"})
                    if method == "POST" and url == "https://www.googleapis.com/drive/v3/files":
                        fid = _new_id("dir")
                        drive_folders[(json["parents"][0], json["name"])] = fid
                        return FakeResp(200, {"id": fid, "name": json["name"]})
                    if method == "GET" and url == "https://www.googleapis.com/drive/v3/files":
                        import re as _re
                        q = params.get("q", "")
                        parent = _re.search(r"'([^']+)' in parents", q).group(1)
                        m_name = _re.search(r"name = '([^']+)'", q)
                        name = m_name.group(1) if m_name else None
                        if "application/vnd.google-apps.folder" in q:
                            fid = drive_folders.get((parent, name))
                            return FakeResp(200, {"files": [{"id": fid, "name": name}] if fid else []})
                        matches = [
                            {"id": fid, "name": info["name"], "size": str(len(info["bytes"]))}
                            for fid, info in drive_files.items()
                            if info["parent"] == parent and (name is None or info["name"] == name)
                        ]
                        return FakeResp(200, {"files": matches})
                    if method == "GET" and url.startswith("https://www.googleapis.com/drive/v3/files/"):
                        fid = url.rsplit("/", 1)[-1]
                        return FakeResp(200, raw_bytes=drive_files[fid]["bytes"])
                    raise AssertionError(f"Unexpected request {method} {url}")

            json_mod = json
            fake_requests = types.ModuleType("requests")
            fake_requests.Session = FakeSession
            fake_requests.RequestException = OSError

            hf_online = []
            fake_hf = types.ModuleType("huggingface_hub")
            fake_hfd = types.ModuleType("huggingface_hub.file_download")
            fake_snap = types.ModuleType("huggingface_hub._snapshot_download")

            def _orig_hf_dl(repo_id, filename, cache_dir=None, local_files_only=False, revision=None, **kw):
                if local_files_only:
                    # Simulate missing blobs/ failure if shim ever forces local_files_only without blobs!
                    raise FileNotFoundError("blobs/deadbeef missing")
                hf_online.append((repo_id, filename))
                cdir = cache_dir or os.environ["HUGGINGFACE_HUB_CACHE"]
                target_rev = revision or rev
                repo_dir = os.path.join(cdir, "models--" + repo_id.replace("/", "--"))
                snap = os.path.join(repo_dir, "snapshots", target_rev)
                os.makedirs(snap, exist_ok=True)
                os.makedirs(os.path.join(repo_dir, "refs"), exist_ok=True)
                with open(os.path.join(repo_dir, "refs", "main"), "w") as rf:
                    rf.write(target_rev)
                p = os.path.join(snap, filename)
                with open(p, "wb") as wf:
                    wf.write(b"2" * 32)
                return p

            def _orig_snap_dl(repo_id, cache_dir=None, local_files_only=False, **kw):
                if local_files_only:
                    raise FileNotFoundError("not complete")
                # Real huggingface_hub._snapshot_download calls its module-level hf_hub_download per file!
                p1 = fake_snap.hf_hub_download(repo_id, "part1.safetensors", cache_dir=cache_dir, revision=rev)
                p2 = fake_snap.hf_hub_download(repo_id, "part2.safetensors", cache_dir=cache_dir, revision=rev)
                return os.path.dirname(p1), p1, p2

            fake_hf.hf_hub_download = _orig_hf_dl
            fake_hf.snapshot_download = _orig_snap_dl
            fake_hfd.hf_hub_download = _orig_hf_dl
            fake_snap.hf_hub_download = _orig_hf_dl
            fake_snap.snapshot_download = _orig_snap_dl

            script = runners.build_load_script(
                "custom",
                selection={"repo": "org/huge", "kind": "custom"},
                use_drive_cache=True,
                drive_cache_dir=drive_dir,
                custom_load_code=(
                    "import huggingface_hub\n"
                    "snap_dir, p1, p2 = huggingface_hub.snapshot_download('org/huge', cache_dir=CACHE_DIR)\n"
                    "with open(p1, 'rb') as _f: STATE['p1'] = _f.read().decode()\n"
                    "with open(p2, 'rb') as _f: STATE['p2'] = _f.read().decode()\n"
                ),
            )
            fake_torch = _make_fake_torch()
            auth_payload = json.dumps({"access_token": "ya29.partial_tok", "quota_project": "proj-1"})
            ns = {"_drive_api_auth_json": auth_payload}
            with (
                mock.patch.dict(os.environ, {"COLAB_DRIVE_BG_SYNC_MIN_BYTES": "10"}, clear=False),
                mock.patch.dict(
                    sys.modules,
                    {
                        "torch": fake_torch,
                        "requests": fake_requests,
                        "huggingface_hub": fake_hf,
                        "huggingface_hub.file_download": fake_hfd,
                        "huggingface_hub._snapshot_download": fake_snap,
                    },
                ),
                mock.patch("importlib.util.find_spec", return_value=object()),
            ):
                out, res = _exec_script(script, ns, "<drive_partial_bg>")
                self.assertTrue(bg_done_event.wait(timeout=5.0), "Background Drive sync should finish uploading part2")

            # part1 pulled from Drive (NEVER hit HF online, NEVER crashed on blobs/), only part2 hit HF online!
            self.assertEqual(hf_online, [("org/huge", "part2.safetensors")])
            self.assertEqual(ns["_PANEL_STATE"]["state"]["p1"], "1" * 24)
            self.assertEqual(ns["_PANEL_STATE"]["state"]["p2"], "2" * 32)
            self.assertEqual(res["cache_source"], "drive")
            self.assertIn("moved to background thread", out)
            self.assertNotIn("_drive_api_auth_json", ns)
            # Manifest updated by background sync thread with complete_markers
            mf = json.loads(drive_files["f-mf"]["bytes"].decode("utf-8"))
            self.assertIn(f"snapshots/{rev}/part2.safetensors", mf["files"])
            self.assertTrue(len(mf["complete_markers"]) >= 1)
        finally:
            shutil.rmtree(local_dirs["root"], ignore_errors=True)
        # Verify zh locale builds localized Drive logs as well
        zh_ret = runners.build_return_script(locale="zh")
        self.assertIn("_is_zh = True", zh_ret)
        zh_load = runners.build_load_script(
            "custom",
            selection={"repo": "org/huge", "kind": "custom"},
            use_drive_cache=True,
            custom_load_code="STATE['ok'] = True",
            locale="zh",
        )
        self.assertIn("_is_zh = True", zh_load)

    def test_emit_hud_accepts_both_dict_and_keyword_args_in_load_and_infer(self):
        fake_torch = _make_fake_torch()
        load_script = runners.build_load_script(
            "custom",
            selection={"repo": "org/demo", "kind": "custom"},
            custom_load_code=(
                "emit_hud(status='Loading', step=1)\n"
                "emit_hud({'stage': 'Load'}, vram_gb=12.5)\n"
                "STATE['ok'] = True\n"
            ),
        )
        ns = {}
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            load_out, _ = _exec_script(load_script, ns, "<load_hud_kw>")
        self.assertIn('"status": "Loading"', load_out)
        self.assertIn('"step": 1', load_out)
        self.assertIn('"vram_gb": 12.5', load_out)

        infer_script = runners.build_infer_script(
            "custom",
            payload={"prompt": "go"},
            custom_infer_code=(
                "emit_hud(seed=4242, stage='Denoise')\n"
                "emit_hud({'step': '8/8'})\n"
                "RESULT = 'done'\n"
            ),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            infer_out, _ = _exec_script(infer_script, ns, "<infer_hud_kw>")
        self.assertIn('"seed": 4242', infer_out)
        self.assertIn('"stage": "Denoise"', infer_out)
        self.assertIn('"step": "8/8"', infer_out)

    def test_save_outputs_to_drive_uploads_artifacts_even_when_weight_cache_disabled(self):
        fake_torch = _make_fake_torch()
        uploaded = []

        class _FakeResp:
            def __init__(self, status_code=200, json_data=None, headers=None):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._json = json_data or {}
                self.headers = headers or {}

            def json(self):
                return self._json

        class _FakeSession:
            def __init__(self):
                self.headers = {}
                self._seq = 0

            def get(self, url, params=None, timeout=None):
                return _FakeResp(200, {"files": []})

            def post(self, url, params=None, json=None, headers=None, data=None, timeout=None):
                self._seq += 1
                if "upload/drive/v3/files" in url:
                    return _FakeResp(200, {}, headers={"Location": f"https://upload.example/{self._seq}"})
                return _FakeResp(200, {"id": f"dir-{self._seq}"})

            def put(self, url, headers=None, data=None, timeout=None):
                uploaded.append((url, data))
                return _FakeResp(200, {"id": "up-1"})

        fake_requests = types.SimpleNamespace(Session=_FakeSession)
        ns = {}
        load_script = runners.build_load_script(
            "custom",
            selection={"repo": "org/fast-hf", "kind": "custom"},
            use_drive_cache=False,
            custom_load_code="STATE['ok'] = True\n",
        )
        infer_script = runners.build_infer_script(
            "custom",
            payload={"prompt": "hi", "_job_id": "abcd1234", "_save_outputs_to_drive": True},
            custom_infer_code=(
                "import os\n"
                "p = os.path.join(ARTIFACT_DIR, 'pic.png')\n"
                "with open(p, 'wb') as _f: _f.write(b'PNGDATA')\n"
                "add_artifact(p, name='pic.png', mime='image/png')\n"
                "RESULT = 'ok'\n"
            ),
        )
        return_script = runners.build_return_script(
            save_outputs_to_drive=True,
            drive_cache_dir="/content/drive/MyDrive/colab-inference-cache",
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "requests": fake_requests}):
            _exec_script(load_script, ns, "<load_no_cache>")
            self.assertIsNone(ns["_PANEL_STATE"].get("cache_dirs"))
            _exec_script(infer_script, ns, "<infer_out_only>")
            ns["_drive_api_auth_json"] = json.dumps({"access_token": "tok-1", "quota_project": "qp"})
            ret_out, ret_res = _exec_script(return_script, ns, "<return_out_only>")
        self.assertEqual(len(uploaded), 1)
        self.assertEqual(uploaded[0][1], b"PNGDATA")
        self.assertIn("Synced 1 output file(s) to Google Drive", ret_out)
        self.assertEqual(ret_res["drive_output_dir"], "/content/drive/MyDrive/colab-inference-cache/outputs/abcd1234")


if __name__ == "__main__":
    unittest.main()
