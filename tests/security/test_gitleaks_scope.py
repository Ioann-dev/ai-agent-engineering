"""The gitleaks exception must stay as narrow as possible, and that must be proven by running it.

The structural tests always run. The behavioral negative controls run the real gitleaks binary
(found on PATH or via ``GITLEAKS_BIN``) against throwaway directories and are skipped when it is
not installed (CI's security workflow installs a checksum-verified binary and sets it).
"""

import json
import os
import re
import shutil
import subprocess  # nosec B404 - runs a scanner binary with fixed arguments
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
CONFIG = ROOT / ".gitleaks.toml"
ALLOWED_VALUE = "sk-test-SYNTHETIC-KEY-1234"
ALLOWED_FILE = "tests/unit/test_openai_provider.py"
# High-entropy but NOT a real key; assembled at runtime so no key-shaped literal sits in the repo.
REAL_LOOKING = "-".join(["sk", "live", "9fK2xQ7LmN4pR8tV1wZ3bC6dE0hJ5aGy"])

pytestmark = pytest.mark.security


def _binary() -> str | None:
    return os.environ.get("GITLEAKS_BIN") or shutil.which("gitleaks")


class TestConfigurationShape:
    def _allowlists(self) -> list[dict[str, object]]:
        config = tomllib.loads(CONFIG.read_text())
        assert config["extend"] == {"useDefault": True}, "must extend the full default ruleset"
        found = config["allowlists"]
        assert isinstance(found, list)
        return found

    def test_exactly_one_exception_scoped_by_rule_value_and_path(self) -> None:
        allowlists = self._allowlists()
        assert len(allowlists) == 1
        entry = allowlists[0]
        assert entry["condition"] == "AND"
        assert entry["targetRules"] == ["generic-api-key"]
        assert entry["regexTarget"] == "secret"
        assert entry["paths"] == [r"^tests/unit/test_openai_provider\.py$"]
        assert entry["regexes"] == [r"^sk-test-SYNTHETIC-KEY-1234$"]

    def test_the_exception_has_no_broad_alternatives_or_global_switches(self) -> None:
        text = CONFIG.read_text()
        for forbidden in ("[allowlist]", "commits =", "stopwords", "[[rules]]", "disabledRules"):
            assert forbidden not in text
        pattern = self._allowlists()[0]["regexes"][0]  # type: ignore[index]
        assert pattern.startswith("^")
        assert pattern.endswith("$")
        assert not re.search(r"(\.\*|\.\+|\[\^|\|)", pattern), "no wildcard or alternation"

    def test_the_allowed_value_is_really_what_the_allowed_file_contains(self) -> None:
        assert f'"{ALLOWED_VALUE}"' in (ROOT / ALLOWED_FILE).read_text()

    def test_the_allowed_value_appears_nowhere_else_in_the_repository(self) -> None:
        elsewhere = []
        for path in ROOT.rglob("*"):
            relative = path.relative_to(ROOT)
            if not path.is_file() or {".git", ".venv", "dist"} & set(relative.parts):
                continue
            if path.suffix in {".pyc", ".whl", ".gz"} or path.name == ".coverage":
                continue
            if str(relative) in {
                ALLOWED_FILE,
                ".gitleaks.toml",
                "tests/security/test_gitleaks_scope.py",
            }:
                continue
            if ALLOWED_VALUE in path.read_text(errors="ignore"):
                elsewhere.append(str(relative))
        assert not elsewhere


@pytest.mark.skipif(_binary() is None, reason="gitleaks is not installed")
class TestNegativeControls:
    def _scan(self, tmp_path: Path, files: dict[str, str]) -> set[str]:
        for name, content in files.items():
            target = tmp_path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        report = tmp_path / "report.json"
        binary = _binary()
        assert binary is not None
        subprocess.run(  # noqa: S603  # nosec B603 - fixed argv, scanner binary
            [
                binary, "dir", "--no-banner", "--redact", "--config", str(CONFIG),
                "--report-format", "json", "--report-path", str(report), "--exit-code", "0",
                ".",
            ],
            check=True, capture_output=True, timeout=60, cwd=tmp_path,
        )  # fmt: skip
        findings = json.loads(report.read_text()) or []
        return {Path(f["File"]).as_posix() for f in findings}

    def test_the_exact_value_in_the_exact_file_is_allowed(self, tmp_path: Path) -> None:
        assert self._scan(tmp_path, {ALLOWED_FILE: f'KEY = "{ALLOWED_VALUE}"\n'}) == set()

    def test_the_same_value_in_another_file_is_still_reported(self, tmp_path: Path) -> None:
        found = self._scan(tmp_path, {"tests/unit/other.py": f'KEY = "{ALLOWED_VALUE}"\n'})
        assert found == {"tests/unit/other.py"}

    def test_a_realistic_key_inside_the_allowed_file_is_still_reported(
        self, tmp_path: Path
    ) -> None:
        content = f'KEY = "{ALLOWED_VALUE}"\nAPI_KEY = "{REAL_LOOKING}"\n'
        assert self._scan(tmp_path, {ALLOWED_FILE: content}) == {ALLOWED_FILE}

    @pytest.mark.parametrize("location", ["tests/unit/test_x.py", "tests/security/test_y.py"])
    def test_a_realistic_key_under_tests_is_still_reported(
        self, tmp_path: Path, location: str
    ) -> None:
        assert self._scan(tmp_path, {location: f'API_KEY = "{REAL_LOOKING}"\n'}) == {location}

    def test_a_secret_that_merely_contains_a_synthetic_marker_is_still_reported(
        self, tmp_path: Path
    ) -> None:
        marked = f"sk-synthetic-{REAL_LOOKING[3:]}"
        assert self._scan(tmp_path, {"src/app.py": f'API_KEY = "{marked}"\n'}) == {"src/app.py"}

    def test_the_value_extended_with_more_characters_is_not_allowed(self, tmp_path: Path) -> None:
        extended = f'API_KEY = "{ALLOWED_VALUE}-{REAL_LOOKING[8:]}"\n'
        found = self._scan(tmp_path, {ALLOWED_FILE: extended})
        default_only = self._scan_default(tmp_path / "d", {ALLOWED_FILE: extended})
        assert found == default_only  # the exception adds no blind spot over the default rules

    def _scan_default(self, directory: Path, files: dict[str, str]) -> set[str]:
        default = directory / "default.toml"
        directory.mkdir(parents=True, exist_ok=True)
        default.write_text("[extend]\nuseDefault = true\n")
        for name, content in files.items():
            (directory / name).parent.mkdir(parents=True, exist_ok=True)
            (directory / name).write_text(content)
        report = directory / "report.json"
        binary = _binary()
        assert binary is not None
        subprocess.run(  # noqa: S603  # nosec B603
            [
                binary, "dir", "--no-banner", "--redact", "--config", str(default),
                "--report-format", "json", "--report-path", str(report), "--exit-code", "0",
                ".",
            ],
            check=True, capture_output=True, timeout=60, cwd=directory,
        )  # fmt: skip
        findings = json.loads(report.read_text()) or []
        return {Path(f["File"]).as_posix() for f in findings}
