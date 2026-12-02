"""Credential selection must fail closed and keep other workspaces out of the child."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "modal_env.py"
SPEC = importlib.util.spec_from_file_location("modal_env", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class TestAccountEnvironment(unittest.TestCase):
    def test_selected_pair_replaces_stale_auth_and_does_not_mutate_parent(self):
        settings = {"MVI_MODAL_2_TOKEN_ID": "fake-id-2", "MVI_MODAL_2_TOKEN_SECRET": "fake-secret-2"}
        inherited = {"PATH": "keep", "MODAL_TOKEN_ID": "stale", "MODAL_TOKEN_SECRET": "stale",
                     "MODAL_OAUTH_REFRESH_TOKEN": "stale", "MODAL_PROFILE": "old",
                     "MVI_MODAL_1_TOKEN_SECRET": "other-account", "MVI_MODAL_2_TOKEN_ID": "old-id"}
        child = launcher.child_environment(settings, 2, inherited)
        self.assertEqual(child["MODAL_TOKEN_ID"], "fake-id-2")
        self.assertEqual(child["MODAL_TOKEN_SECRET"], "fake-secret-2")
        self.assertEqual(child["PATH"], "keep")
        self.assertFalse(any(launcher.ACCOUNT_TOKEN.fullmatch(k) for k in child))
        self.assertNotIn("MODAL_OAUTH_REFRESH_TOKEN", child)
        self.assertNotIn("MODAL_PROFILE", child)
        self.assertEqual(inherited["MODAL_TOKEN_ID"], "stale")

    def test_incomplete_account_never_falls_back_to_existing_modal_auth(self):
        with self.assertRaises(ValueError):
            launcher.child_environment({"MVI_MODAL_1_TOKEN_ID": "fake-id"}, 1,
                                       {"MODAL_TOKEN_ID": "stale", "MODAL_TOKEN_SECRET": "stale"})
        self.assertEqual(launcher.account_state({}, 1), "empty")
        self.assertEqual(launcher.account_state({"MVI_MODAL_1_TOKEN_ID": "fake"}, 1), "incomplete")

    def test_command_preserves_argument_boundaries(self):
        self.assertEqual(launcher.command_argv(["--", "modal", "run", "a file.py", "--tag", "a;b"]),
                         [sys.executable, "-m", "modal", "run", "a file.py", "--tag", "a;b"])

    def test_invalid_account_is_rejected(self):
        for account in (0, 6):
            with self.assertRaises(ValueError):
                launcher.child_environment({}, account, {})


@unittest.skipUnless(importlib.util.find_spec("dotenv"), "install requirements-modal.txt")
class TestDotEnvLauncher(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / ".env"
        self.path.write_text('MVI_MODAL_ACCOUNT=2\nMVI_MODAL_2_TOKEN_ID=fake-id\n'
                             'MVI_MODAL_2_TOKEN_SECRET="literal-${SECRET}"\n', encoding="utf-8-sig")

    def test_dotenv_preserves_literal_tokens_and_process_overrides(self):
        settings = launcher.read_settings(self.path, {"MVI_MODAL_ACCOUNT": "3"})
        self.assertEqual(settings["MVI_MODAL_2_TOKEN_SECRET"], "literal-${SECRET}")
        self.assertEqual(settings["MVI_MODAL_ACCOUNT"], "3")

    def test_check_has_no_credentials_and_never_starts_a_process(self):
        output = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), redirect_stdout(output), \
                patch.object(launcher.subprocess, "run") as run:
            code = launcher.main(["--env-file", str(self.path), "--check"])
        self.assertEqual(code, 0)
        self.assertIn("Account 2: configured", output.getvalue())
        self.assertNotIn("fake-id", output.getvalue())
        self.assertNotIn("literal-", output.getvalue())
        run.assert_not_called()

    def test_incomplete_pair_refuses_command_and_keeps_secret_out_of_error(self):
        self.path.write_text("MVI_MODAL_1_TOKEN_SECRET=do-not-print\n", encoding="utf-8")
        output = io.StringIO()
        with patch.dict("os.environ", {}, clear=True), redirect_stderr(output), \
                patch.object(launcher.subprocess, "run") as run:
            code = launcher.main(["--env-file", str(self.path), "--account", "1", "--", "modal", "app", "list"])
        self.assertEqual(code, 2)
        self.assertNotIn("do-not-print", output.getvalue())
        run.assert_not_called()

    def test_child_exit_status_is_returned(self):
        with patch.dict("os.environ", {}, clear=True), redirect_stdout(io.StringIO()), \
                patch.object(launcher.subprocess, "run") as run:
            run.return_value.returncode = 7
            code = launcher.main(["--env-file", str(self.path), "--", "modal", "app", "list"])
        self.assertEqual(code, 7)
        self.assertEqual(run.call_args.kwargs["env"]["MODAL_TOKEN_ID"], "fake-id")


if __name__ == "__main__":
    unittest.main()
