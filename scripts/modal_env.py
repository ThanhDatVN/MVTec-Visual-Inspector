"""Select one of five Modal token pairs for a child process, without printing credentials.

    .venv-modal/Scripts/python scripts/modal_env.py --check
    .venv-modal/Scripts/python scripts/modal_env.py --account 2 -- modal app list

Only this launcher reads .env. It does not change the parent shell or ~/.modal.toml,
and it does not start remote compute unless the supplied command does so.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ACCOUNTS = tuple(range(1, 6))
PASSTHROUGH = ("HF_TOKEN", "INSPECTOR_DATA_ROOT")
AUTH_KEYS = (
    "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_OAUTH_REFRESH_TOKEN",
    "MODAL_OAUTH_CLIENT_ID", "MODAL_OAUTH_JWT_KEY", "MODAL_PROFILE",
)
ACCOUNT_TOKEN = re.compile(r"MVI_MODAL_[1-5]_TOKEN_(?:ID|SECRET)\Z", re.IGNORECASE)


def read_settings(path: Path, environ: Mapping[str, str]) -> dict[str, str]:
    """Explicit file only; interpolation is disabled so token bytes stay literal.

    Same-named process variables override the file, including empty values.
    The standard MODAL_TOKEN_* variables are deliberately not a fallback: a missing
    account must never silently authenticate against a different workspace.
    """
    try:
        from dotenv import dotenv_values
    except ImportError:
        raise ValueError("Install requirements-modal.txt in the launcher's Python environment.") from None

    if not path.is_file():
        raise ValueError("Environment file missing. Copy .env.example to .env first.")
    values = dotenv_values(path, encoding="utf-8-sig", interpolate=False)
    settings = {key: value for key, value in values.items() if value is not None}
    settings.update({key: value for key, value in environ.items()
                     if key.startswith("MVI_MODAL_") or key in PASSTHROUGH})
    return settings


def account_state(settings: Mapping[str, str], account: int) -> str:
    present = [bool(settings.get(f"MVI_MODAL_{account}_TOKEN_{part}", "").strip())
               for part in ("ID", "SECRET")]
    return "configured" if all(present) else "incomplete" if any(present) else "empty"


def child_environment(
    settings: Mapping[str, str], account: int, inherited: Mapping[str, str],
) -> dict[str, str]:
    """Expose the selected pair only; remove inherited API/OAuth/profile credentials."""
    if account not in ACCOUNTS:
        raise ValueError("Account must be an integer from 1 to 5.")
    if account_state(settings, account) != "configured":
        raise ValueError(f"Account {account}: fill in both TOKEN_ID and TOKEN_SECRET in .env.")
    auth_keys = {key.upper() for key in AUTH_KEYS}
    child = {key: value for key, value in inherited.items()
             if key.upper() not in auth_keys and not ACCOUNT_TOKEN.fullmatch(key)}
    child["MODAL_TOKEN_ID"] = settings[f"MVI_MODAL_{account}_TOKEN_ID"]
    child["MODAL_TOKEN_SECRET"] = settings[f"MVI_MODAL_{account}_TOKEN_SECRET"]
    child["MVI_MODAL_ACCOUNT"] = str(account)
    child["PYTHONUTF8"] = "1"
    child["PYTHONIOENCODING"] = "utf-8"
    for key in PASSTHROUGH:
        if settings.get(key):
            child[key] = settings[key]
    return child


def command_argv(command: Sequence[str]) -> list[str]:
    """Use this virtualenv for Modal/Python; pass argument boundaries without a shell."""
    args = list(command)
    if args and args[0] == "--":
        args = args[1:]
    if not args:
        raise ValueError("Supply a command after --, or use --check.")
    if args[0] == "modal":
        return [sys.executable, "-m", "modal", *args[1:]]
    if args[0] == "python":
        return [sys.executable, *args[1:]]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=REPO / ".env")
    parser.add_argument("--account", type=int, choices=ACCOUNTS)
    parser.add_argument("--check", action="store_true", help="show readiness only; no network calls")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    try:
        settings = read_settings(args.env_file, os.environ)
        account = args.account if args.account is not None else int(settings.get("MVI_MODAL_ACCOUNT", "1"))
        if account not in ACCOUNTS:
            raise ValueError("MVI_MODAL_ACCOUNT must be an integer from 1 to 5.")
        if args.check:
            if args.command:
                raise ValueError("Use --check by itself; it does not run a command.")
            for number in ACCOUNTS:
                print(f"Account {number}: {account_state(settings, number)}")
            print(f"Selected account: {account}; no network request made.")
            return 0 if account_state(settings, account) == "configured" else 2
        command = command_argv(args.command)
        child = child_environment(settings, account, os.environ)
    except ValueError:
        # Report only known configuration errors; int() can include the input in its error.
        print("Configuration error: verify .env, account 1..5, both token fields and command usage. "
              "Install requirements-modal.txt if needed. Use --help for examples.", file=sys.stderr)
        return 2
    print(f"Starting command with Modal account {account}.", flush=True)
    try:
        return subprocess.run(command, cwd=REPO, env=child, check=False).returncode
    except OSError:
        print("Command could not start. Check the executable and virtualenv dependencies.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
