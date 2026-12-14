"""Behavior tests for hub.py (proxy trust_env, runner detection, direct weights, error causes)."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hub


def _fake_response(payload, status=200):
    raw = json.dumps(payload).encode()
    resp = MagicMock()
    resp.is_redirect = False
    resp.status_code = status
    resp.ok = 200 <= status < 300
    resp.iter_content.return_value = [raw]
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class HubBehaviorTests(unittest.TestCase):
    def test_get_respects_system_proxy_and_preserves_redacted_network_error(self):
        fake_session = MagicMock()
        fake_session.__enter__.return_value = fake_session
        fake_session.__exit__.return_value = False
        fake_session.get.side_effect = hub.requests.ConnectionError("proxy failed hf_ABCDEF123456789")

        with patch.object(hub.requests, "Session", return_value=fake_session):
            with self.assertRaises(hub.HubError) as exc:
                hub.get("https://huggingface.co/api/models/Qwen/Qwen3-8B")

        self.assertTrue(fake_session.trust_env)
        self.assertEqual(exc.exception.status, 503)
        self.assertIsNotNone(exc.exception.detail)
        self.assertIn("proxy failed", exc.exception.detail)
        self.assertNotIn("hf_ABCDEF123456789", exc.exception.detail)

    def test_inspect_model_detects_diffusers_ultralytics_and_transformers_runners(self):
        sha = "a" * 40
        cases = [
            (
                "black-forest-labs/FLUX.1-schnell",
                {"id": "black-forest-labs/FLUX.1-schnell", "sha": sha, "library_name": "diffusers", "pipeline_tag": "text-to-image"},
                "diffusers",
            ),
            (
                "Wan-AI/Wan2.1-T2V-1.3B",
                {"id": "Wan-AI/Wan2.1-T2V-1.3B", "sha": sha, "siblings": [{"rfilename": "model_index.json"}], "pipeline_tag": "text-to-video"},
                "diffusers",
            ),
            (
                "Ultralytics/YOLO11",
                {"id": "Ultralytics/YOLO11", "sha": sha, "library_name": "ultralytics", "siblings": [{"rfilename": "yolo11n.pt"}]},
                "ultralytics",
            ),
            (
                "Qwen/Qwen3-8B",
                {"id": "Qwen/Qwen3-8B", "sha": sha, "pipeline_tag": "text-generation", "config": {"architectures": ["Qwen3ForCausalLM"]}},
                "transformers",
            ),
        ]
        for repo, metadata, expected_runner in cases:
            with self.subTest(repo=repo), patch.object(hub, "get", return_value=_fake_response(metadata)):
                info = hub.inspect_model(repo)
                self.assertEqual(info["repo"], repo)
                self.assertEqual(info["revision"], sha)
                self.assertEqual(info["suggested_runner"], expected_runner)
                self.assertEqual(info["source"], "huggingface")

    def test_resolve_model_target_accepts_direct_yolo_weights_and_custom_labels_without_hf_call(self):
        with patch.object(hub, "get", side_effect=AssertionError("should not contact HF")):
            yolo = hub.resolve_model_target("yolo11n.pt", runner="auto")
            self.assertEqual(yolo["repo"], "yolo11n.pt")
            self.assertEqual(yolo["suggested_runner"], "ultralytics")
            self.assertEqual(yolo["source"], "direct")
            self.assertFalse(yolo["restricted"])

            custom = hub.resolve_model_target("my-h3-pipeline", runner="custom")
            self.assertEqual(custom["repo"], "my-h3-pipeline")
            self.assertEqual(custom["suggested_runner"], "custom")
            self.assertEqual(custom["source"], "direct")

    def test_inspect_model_warns_and_suggests_custom_for_single_file_lora_adapter_repos(self):
        sha = "b" * 40
        metadata = {
            "id": "lightx2v/Minimax-H3-Turbo-Fusion",
            "sha": sha,
            "library_name": "diffusion-single-file",
            "tags": ["diffusion-single-file", "lora", "comfyui", "base_model:adapter:MiniMaxAI/MiniMax-H3"],
            "siblings": [{"rfilename": "README.md"}, {"rfilename": "weights.safetensors"}],
        }
        with patch.object(hub, "get", return_value=_fake_response(metadata)):
            info = hub.inspect_model("lightx2v/Minimax-H3-Turbo-Fusion")
        self.assertEqual(info["suggested_runner"], "custom")
        self.assertTrue(info.get("warning"))
        self.assertIn("custom", info["warning"])

    def test_fetch_repo_docs_collects_metadata_readme_config_and_linked_github_readme(self):
        sha = "c" * 40
        metadata = {
            "id": "lightx2v/Minimax-H3-Turbo-Fusion",
            "sha": sha,
            "library_name": "diffusion-single-file",
            "tags": ["lora", "video"],
            "siblings": [
                {"rfilename": "README.md"},
                {"rfilename": "config.json"},
                {"rfilename": "fusion_lora.safetensors"},
            ],
        }
        hf_readme = (
            "# Minimax H3 Turbo Fusion\n"
            "See inference code at https://github.com/ModelTC/LightX2V for full pipeline.\n"
        )
        hf_config = '{"model_type": "minimax_h3", "fps": 16}'
        gh_readme = "# LightX2V\nRun `python -m lightx2v.infer` on H100.\n"

        def fake_hf_get(url, token=None, stream=False):
            if "/api/models/" in url:
                return _fake_response(metadata)
            resp = MagicMock()
            resp.is_redirect = False
            resp.status_code = 200
            resp.ok = True
            raw = hf_readme.encode() if url.endswith("/README.md") else hf_config.encode()
            resp.iter_content.return_value = [raw]
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        fake_gh_resp = MagicMock()
        fake_gh_resp.status_code = 200
        fake_gh_resp.ok = True
        fake_gh_resp.iter_content.return_value = [gh_readme.encode()]
        fake_gh_resp.__enter__.return_value = fake_gh_resp
        fake_gh_resp.__exit__.return_value = False

        fake_session = MagicMock()
        fake_session.__enter__.return_value = fake_session
        fake_session.__exit__.return_value = False
        fake_session.get.return_value = fake_gh_resp

        with (
            patch.object(hub, "get", side_effect=fake_hf_get),
            patch.object(hub.requests, "Session", return_value=fake_session),
        ):
            docs = hub.fetch_repo_docs("https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion")

        self.assertEqual(docs["repo"], "lightx2v/Minimax-H3-Turbo-Fusion")
        self.assertEqual(docs["revision"], sha)
        self.assertEqual(docs["suggested_runner"], "custom")
        self.assertIn("fusion_lora.safetensors", docs["siblings"])
        self.assertIn("Minimax H3 Turbo Fusion", docs["readme"])
        self.assertIn("minimax_h3", docs["config_excerpt"])
        self.assertEqual(docs["github_repo"], "ModelTC/LightX2V")
        self.assertIn("lightx2v.infer", docs["github_readme"])
        self.assertEqual(docs["warnings"], [])
        self.assertTrue(fake_session.trust_env)

    def test_fetch_repo_docs_records_redacted_warning_when_github_readme_fails(self):
        sha = "d" * 40
        metadata = {
            "id": "org/video-model",
            "sha": sha,
            "siblings": [{"rfilename": "README.md"}],
        }
        hf_readme = "Code: https://github.com/org/video-repo.git"

        def fake_hf_get(url, token=None, stream=False):
            if "/api/models/" in url:
                return _fake_response(metadata)
            resp = MagicMock()
            resp.is_redirect = False
            resp.status_code = 200
            resp.ok = True
            resp.iter_content.return_value = [hf_readme.encode()]
            resp.__enter__.return_value = resp
            resp.__exit__.return_value = False
            return resp

        fake_session = MagicMock()
        fake_session.__enter__.return_value = fake_session
        fake_session.__exit__.return_value = False
        fake_session.get.side_effect = hub.requests.Timeout("timed out hf_SECRET1234567890")

        with (
            patch.object(hub, "get", side_effect=fake_hf_get),
            patch.object(hub.requests, "Session", return_value=fake_session),
        ):
            docs = hub.fetch_repo_docs("org/video-model")

        self.assertEqual(docs["github_repo"], "org/video-repo")
        self.assertEqual(docs["github_readme"], "")
        self.assertEqual(len(docs["warnings"]), 1)
        self.assertIn("GitHub", docs["warnings"][0])
        self.assertNotIn("hf_SECRET1234567890", docs["warnings"][0])

    def test_search_models_queries_hf_ranked_by_downloads_and_returns_compact_list(self):
        fake_list = [
            {
                "id": "MiniMaxAI/MiniMax-H3",
                "downloads": 125000,
                "likes": 890,
                "pipeline_tag": "text-to-video",
                "library_name": "diffusers",
                "tags": ["video", "diffusers"],
                "gated": False,
                "private": False,
                "lastModified": "2026-11-01T00:00:00Z",
            }
        ]
        seen_urls = []

        def fake_get(url, token=None, stream=False):
            seen_urls.append(url)
            return _fake_response(fake_list)

        with patch.object(hub, "get", side_effect=fake_get):
            items = hub.search_models("Minimax H3", pipeline_tag="text-to-video", sort="downloads", limit=5)

        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["repo"], "MiniMaxAI/MiniMax-H3")
        self.assertEqual(items[0]["downloads"], 125000)
        self.assertEqual(items[0]["likes"], 890)
        self.assertIn("sort=downloads", seen_urls[0])
        self.assertIn("pipeline_tag=text-to-video", seen_urls[0])


if __name__ == "__main__":
    unittest.main()
