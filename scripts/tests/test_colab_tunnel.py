"""Quick Tunnel regressions; fake cloudflared never opens a public connection."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("colab_runtime", ROOT / "scripts/colab_runtime.py")
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)
URL = "https://test-submagic-example.trycloudflare.com"
RATE_LIMIT = "Requesting new quick Tunnel on trycloudflare.com...\nquick tunnel provisioning failed with status 429: [10000] Tunnelstore request failed\n"


class Process:
    def __init__(self, args, code=None, pid=123):
        self.args, self.code, self.pid = args, code, pid
        self.terminated = False

    def poll(self):
        return self.code

    def terminate(self):
        self.terminated, self.code = True, -15

    def kill(self):
        self.terminate()

    def wait(self, timeout):
        return self.code


class ColabTunnelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.log = Path(self.directory.name) / "cloudflared.log"
        self.state, self.processes = {}, []
        self.elapsed = 0
        self.binary = Path("/tmp/cloudflared")
        self.output, self.exit_code = URL + "\n", None
        self.on_sleep = None
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.spawn = self.stack.enter_context(patch.object(runtime.subprocess, "Popen", side_effect=self.launch))
        self.stack.enter_context(patch.object(runtime.time, "time", side_effect=lambda: 1000 + self.elapsed))
        self.stack.enter_context(patch.object(runtime.time, "monotonic", side_effect=lambda: self.elapsed))
        self.stack.enter_context(patch.object(runtime.time, "sleep", side_effect=self.sleep))

    def launch(self, args, stdout, stderr):
        stdout.write(self.output)
        process = Process(args, self.exit_code, pid=123 + len(self.processes))
        self.processes.append(process)
        return process

    def sleep(self, seconds):
        self.elapsed += seconds
        if self.on_sleep:
            self.on_sleep()

    def start(self, **kwargs):
        return runtime.start_cloudflare_tunnel(self.binary, 8000, state=self.state, log_path=self.log, **kwargs)

    def test_provisioning_429_is_immediate_and_not_reported_as_timeout(self):
        self.output, self.exit_code = RATE_LIMIT, 1
        result = self.start()
        self.assertEqual(result["status"], "rate_limited")
        self.assertIsNone(result["url"])
        self.assertEqual(result["retry_after"], 60)
        self.assertEqual(self.elapsed, 0)
        self.assertEqual(self.spawn.call_count, 1)

    def test_repeated_click_during_cooldown_does_not_request_a_new_tunnel(self):
        self.output, self.exit_code = RATE_LIMIT, 1
        first = self.start()
        self.elapsed = 10
        second = self.start(previous=first["process"])
        self.assertEqual(second["status"], "cooldown")
        self.assertEqual(second["retry_after"], 50)
        self.assertEqual(self.spawn.call_count, 1)

    def test_429_backoff_increases_and_success_clears_it(self):
        self.output, self.exit_code = RATE_LIMIT, 1
        first = self.start()
        self.elapsed = 61
        second = self.start(previous=first["process"])
        self.assertEqual(second["retry_after"], 120)
        self.elapsed = 182
        self.output, self.exit_code = URL, None
        result = self.start(previous=second["process"])
        self.assertEqual(result["url"], URL)
        self.assertEqual(self.state["rate_limit_failures"], 0)

    def test_existing_live_tunnel_is_reused_with_the_same_url(self):
        first = self.start()
        result = self.start(previous=first["process"])
        self.assertEqual(result["status"], "reused")
        self.assertEqual(result["url"], URL)
        self.assertFalse(first["process"].terminated)
        self.assertEqual(self.spawn.call_count, 1)

    def test_changing_port_stops_only_the_old_tunnel(self):
        previous = Process([str(self.binary), "tunnel", "--url", "http://127.0.0.1:8001"])
        self.assertEqual(self.start(previous=previous)["status"], "ready")
        self.assertTrue(previous.terminated)

    def test_url_that_appears_after_old_25_second_limit_is_detected(self):
        self.output = "Requesting new quick Tunnel...\n"

        def write_later():
            if self.elapsed == 30:
                with self.log.open("a") as output:
                    output.write(URL + "\n")

        self.on_sleep = write_later
        self.assertEqual(self.start()["url"], URL)
        self.assertEqual(self.elapsed, 30)

    def test_exit_with_an_old_url_is_not_mistaken_for_a_running_tunnel(self):
        self.exit_code = 1
        self.assertEqual(self.start()["status"], "exited")
        self.assertEqual(self.elapsed, 0)

    def test_real_timeout_stops_the_process(self):
        self.output = "Requesting new quick Tunnel...\n"
        result = self.start(wait_seconds=3)
        self.assertEqual(result["status"], "timeout")
        self.assertTrue(result["process"].terminated)

    def test_spawn_failure_keeps_fallback_available(self):
        self.spawn.side_effect = OSError("Unable to execute cloudflared")
        result = self.start()
        self.assertEqual(result["status"], "error")
        self.assertIsNone(result["process"])

    def test_notebook_shows_429_and_internal_url_without_restarting_backend(self):
        notebook = json.loads((ROOT / "Submagic_Colab_T4.ipynb").read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][1]["source"])
        # Execute the real notebook function with fake health/proxy responses.
        block = source.split("def connect_app_tunnel():", 1)[1].split("\nconnect_app_tunnel()", 1)[0]
        proxy = SimpleNamespace(eval_js=lambda expression: "https://example.colab.dev")
        from unittest.mock import patch as patch_modules

        with patch_modules.dict("sys.modules", {"google.colab.output": proxy}):
            for status in ("rate_limited", "ready"):
                with self.subTest(status=status):
                    result = dict(process=None, url=URL if status == "ready" else None,
                                  status=status, retry_after=60, detail="")
                    backend = Mock()
                    fake_response = io.StringIO('{"status":"ok"}')
                    namespace = {"PORT": 8000, "Path": Mock(return_value=SimpleNamespace(exists=lambda: True)),
                                 "json": json, "urllib": SimpleNamespace(request=SimpleNamespace(urlopen=lambda *a, **k: fake_response)),
                                 "runtime_api": {"start_cloudflare_tunnel": Mock(return_value=result)}, "uvicorn_proc": backend}
                    exec(compile("def connect_app_tunnel():" + block, "notebook-tunnel", "exec"), namespace)
                    output = io.StringIO()
                    with contextlib.redirect_stdout(output):
                        namespace["connect_app_tunnel"]()
                    text = output.getvalue()
                    self.assertIn("https://example.colab.dev", text)
                    self.assertEqual("HTTP 429" in text, status == "rate_limited")
                    self.assertEqual("🎉" in text, status == "ready")
                    backend.terminate.assert_not_called()

    def test_stop_and_backup_handles_a_missing_cloudflare_process(self):
        notebook = json.loads((ROOT / "Submagic_Colab_T4.ipynb").read_text(encoding="utf-8"))
        cell = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code" and "BƯỚC 3" in "".join(cell["source"]))
        snapshot = Mock()
        namespace = {"cf_proc": None, "uvicorn_proc": SimpleNamespace(poll=lambda: 0),
                     "backup_stop": Mock(), "backup_thread": SimpleNamespace(join=lambda **k: None, is_alive=lambda: False),
                     "runtime_api": {"snapshot_data": snapshot}, "runtime_data": "local", "persistent_data": "drive"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile("".join(cell["source"]), "notebook-stop", "exec"), namespace)
        snapshot.assert_called_once_with("local", "drive")


if __name__ == "__main__":
    unittest.main()
