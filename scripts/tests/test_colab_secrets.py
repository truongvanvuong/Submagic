"""Colab credential persistence with fake Secrets; no real keys, network or GPU."""
import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("colab_runtime", ROOT / "scripts/colab_runtime.py")
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)
FAKE_KEY = "test-only-secret-never-a-real-api-key"


class FakeSecrets:
    class SecretNotFoundError(Exception):
        pass

    class NotebookAccessError(Exception):
        pass

    class TimeoutException(Exception):
        pass

    def __init__(self, value=FAKE_KEY, error=None):
        self.value, self.error = value, error
        self.names = []

    def get(self, name):
        self.names.append(name)
        if self.error:
            raise self.error(FAKE_KEY)  # error messages must not expose secret values
        return self.value


class ColabSecretsTests(unittest.TestCase):
    def test_restores_key_on_each_fresh_runtime(self):
        secrets = FakeSecrets()
        first, second = {}, {}
        self.assertEqual(runtime.configure_gemini_secret(first, secrets), "configured")
        self.assertEqual(runtime.configure_gemini_secret(second, secrets), "configured")
        self.assertEqual(first["GEMINI_API_KEY"], FAKE_KEY)
        self.assertEqual(second, first)
        self.assertEqual(secrets.names, ["GEMINI_API_KEY", "GEMINI_API_KEY"])

    def test_updated_secret_overrides_inherited_key_without_mutating_global_env(self):
        import os

        with patch.dict(os.environ, {"GEMINI_API_KEY": "old-test-key"}):
            child = os.environ.copy()
            runtime.configure_gemini_secret(child, FakeSecrets(" " + FAKE_KEY + "\n"))
            self.assertEqual(child["GEMINI_API_KEY"], FAKE_KEY)
            self.assertEqual(os.environ["GEMINI_API_KEY"], "old-test-key")

    def test_optional_missing_denied_or_timed_out_secret_keeps_existing_fallback(self):
        cases = ((FakeSecrets.SecretNotFoundError, "missing"),
                 (FakeSecrets.NotebookAccessError, "denied"),
                 (FakeSecrets.TimeoutException, "timeout"))
        for error, expected in cases:
            with self.subTest(status=expected):
                env = {"GEMINI_API_KEY": "old-test-key", "OTHER": "keep"}
                self.assertEqual(runtime.configure_gemini_secret(env, FakeSecrets(error=error)), expected)
                self.assertEqual(env, {"GEMINI_API_KEY": "old-test-key", "OTHER": "keep"})

    def test_empty_secret_does_not_erase_an_existing_key(self):
        for value in (None, "", " \n"):
            with self.subTest(value=value):
                env = {"GEMINI_API_KEY": "old-test-key"}
                self.assertEqual(runtime.configure_gemini_secret(env, FakeSecrets(value)), "empty")
                self.assertEqual(env["GEMINI_API_KEY"], "old-test-key")

    def test_actual_notebook_wires_secrets_into_backend_env_without_printing_key(self):
        notebook = json.loads((ROOT / "Submagic_Colab_T4.ipynb").read_text(encoding="utf-8"))
        source = "".join(notebook["cells"][1]["source"])
        setup = source.split("# Configure optional Gemini credentials", 1)[1].split('env["PYTHONUNBUFFERED"]', 1)[0]
        # Retain the comment marker line so this is the exact executable notebook block.
        setup = "# Configure optional Gemini credentials" + setup
        for error in (None, FakeSecrets.SecretNotFoundError, FakeSecrets.NotebookAccessError, FakeSecrets.TimeoutException):
            with self.subTest(error=error):
                fake_colab = ModuleType("google.colab")
                fake_colab.userdata = FakeSecrets(error=error)
                output = io.StringIO()
                env = {}
                namespace = {"env": env, "runtime_api": {"configure_gemini_secret": runtime.configure_gemini_secret}}
                with patch.dict(sys.modules, {"google.colab": fake_colab}), contextlib.redirect_stdout(output):
                    exec(compile(setup, "notebook-secret-setup", "exec"), namespace)
                self.assertNotIn(FAKE_KEY, output.getvalue())
                self.assertNotIn(FAKE_KEY, namespace["secret_status"])
                self.assertEqual(bool(env.get("GEMINI_API_KEY")), error is None)
                if error is None:
                    self.assertIn("Ô API key trên web có thể để trống", output.getvalue())
        # Compile all cells without executing the GPU/Drive/server startup code.
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))

    def test_real_backend_settings_accepts_the_restored_env(self):
        sys.path.insert(0, str(ROOT / "backend"))
        env = {}
        runtime.configure_gemini_secret(env, FakeSecrets())
        with patch.dict("os.environ", env):
            from app.config import Settings

            self.assertEqual(Settings(_env_file=None).gemini_api_key, FAKE_KEY)

    def test_missing_secret_preserves_the_backend_dotenv_fallback(self):
        import os

        sys.path.insert(0, str(ROOT / "backend"))
        env = {}
        self.assertEqual(runtime.configure_gemini_secret(env, FakeSecrets(error=FakeSecrets.SecretNotFoundError)), "missing")
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ):
            os.environ.pop("GEMINI_API_KEY", None)
            dotenv = Path(folder) / ".env"
            dotenv_key = "test-only-dotenv-fallback-key"
            dotenv.write_text("GEMINI_API_KEY=" + dotenv_key, encoding="utf-8")
            from app.config import Settings

            self.assertTrue(Settings(_env_file=dotenv).gemini_api_key == dotenv_key)


if __name__ == "__main__":
    unittest.main()
