"""Mechanical checks on the repository itself: CI configuration, secrets, dangerous code."""

import ast
import re
from pathlib import Path
from typing import ClassVar

import pytest

ROOT = Path(__file__).parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
SRC = ROOT / "src" / "ai_agent_engineering"
SKIP_DIRS = {
    ".git",
    ".venv",
    "dist",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
}

pytestmark = pytest.mark.security


def _text(path: Path) -> str:
    return path.read_text()


def _active(path: Path) -> str:
    """Workflow text without full-line comments (comments may mention forbidden things)."""
    return "\n".join(
        line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")
    )


class TestWorkflows:
    def test_workflows_exist(self) -> None:
        assert {p.name for p in WORKFLOWS} >= {"ci.yml", "security.yml", "codeql.yml"}

    @pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
    def test_every_external_action_is_pinned_to_a_full_commit_sha(self, path: Path) -> None:
        uses = re.findall(r"^\s*-?\s*uses:\s*(\S+)(.*)$", _text(path), flags=re.M)
        assert uses
        for target, rest in uses:
            if target.startswith("./"):
                continue
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", target), (
                f"{path.name}: {target} is not SHA-pinned"
            )
            assert re.search(r"#\s*v\d", rest), (
                f"{path.name}: {target} lacks a version comment for reviewers"
            )

    @pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
    def test_least_privilege_and_safe_triggers(self, path: Path) -> None:
        text = _active(path)
        assert re.search(r"^permissions:\n  contents: read\n", text, flags=re.M), (
            "top-level read-only permissions"
        )
        assert "pull_request_target" not in text
        assert "workflow_run" not in text
        writes = re.findall(r"^\s+([\w-]+):\s*write\s*$", text, flags=re.M)
        assert set(writes) <= {"security-events"}, f"unexpected write permission: {writes}"
        if writes:
            assert path.name == "codeql.yml"

    @pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
    def test_no_secrets_and_no_credential_persistence(self, path: Path) -> None:
        text = _text(path)
        assert "secrets." not in text  # CI needs no credentials, certainly no paid API keys
        checkouts = text.count("actions/checkout@")
        assert text.count("persist-credentials: false") == checkouts

    @pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
    def test_every_job_has_a_timeout_and_the_workflow_has_concurrency_control(
        self, path: Path
    ) -> None:
        text = _text(path)
        jobs = len(re.findall(r"^  [\w-]+:\n(?:    .*\n)*?    runs-on:", text, flags=re.M))
        assert jobs >= 1
        assert text.count("timeout-minutes:") == jobs
        assert re.search(r"^concurrency:", text, flags=re.M)

    @pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
    def test_untrusted_context_values_are_never_interpolated_into_shell(self, path: Path) -> None:
        for number, line in enumerate(_text(path).splitlines(), 1):
            for expression in re.findall(r"\$\{\{\s*([^}]+?)\s*\}\}", line):
                if re.match(r"(github\.event\.|github\.head_ref|inputs\.)", expression):
                    assert re.match(r"\s+[A-Z_]+:\s+\$\{\{", line), (
                        f"{path.name}:{number} interpolates {expression}"
                    )

    def test_downloaded_tools_are_verified_by_pinned_checksums(self) -> None:
        text = _text(ROOT / ".github" / "workflows" / "security.yml") + _text(
            ROOT / ".github" / "workflows" / "ci.yml"
        )
        for name in ("GITLEAKS_SHA256", "ACTIONLINT_SHA256"):
            assert re.search(rf'{name}: "[0-9a-f]{{64}}"', text)
        assert text.count("sha256sum --check --strict") == 2

    def test_dependabot_covers_python_and_actions(self) -> None:
        text = _text(ROOT / ".github" / "dependabot.yml")
        assert 'package-ecosystem: "uv"' in text
        assert 'package-ecosystem: "github-actions"' in text
        assert text.count('interval: "weekly"') == 2

    def test_ci_installs_from_the_lockfile_and_runs_the_required_gates(self) -> None:
        text = _text(ROOT / ".github" / "workflows" / "ci.yml")
        for needle in (
            "uv sync --locked",
            "uv lock --check",
            "ruff check",
            "ruff format --check",
            "uv run mypy",
            "uv run pytest",
            "ai_agent_engineering.evaluation",
            "uv build",
            "core_install_check.py",
            "api_smoke.py",
            "actionlint",
        ):
            assert needle in text, needle


class TestSecretsAndConfiguration:
    PATTERNS: ClassVar[dict[str, re.Pattern[str]]] = {
        "OpenAI-style key": re.compile(r"sk-(?!ant-)[A-Za-z0-9_-]{20,}"),
        "Anthropic-style key": re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
        "AWS access key id": re.compile(r"AKIA[0-9A-Z]{16}"),
        "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
        "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "Slack token": re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    }

    def _files(self) -> list[Path]:
        found = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or SKIP_DIRS & set(path.relative_to(ROOT).parts):
                continue
            if path.suffix in {".png", ".whl", ".gz", ".pyc"} or path.name in {
                "uv.lock",
                ".coverage",
            }:
                continue
            found.append(path)
        return found

    def test_no_real_looking_credentials_in_the_repository(self) -> None:
        offenders = []
        for path in self._files():
            text = path.read_text(errors="ignore")
            for label, pattern in self.PATTERNS.items():
                for match in pattern.finditer(text):
                    if not re.search(
                        r"synthetic|SYNTHETIC|NOT-A-REAL|example|EXAMPLE", match.group()
                    ):
                        offenders.append(f"{path.relative_to(ROOT)}: {label}")
        assert not offenders, offenders

    def test_env_example_contains_no_values_for_secrets(self) -> None:
        for line in _text(ROOT / ".env.example").splitlines():
            active = line.strip() and not line.startswith("#")
            if active and re.search(r"(KEY|TOKEN|SECRET|PASSWORD)\s*=", line):
                assert line.split("=", 1)[1].strip() == "", (
                    f"secret-like value in .env.example: {line!r}"
                )

    def test_environment_files_and_caches_are_git_ignored(self) -> None:
        ignored = _text(ROOT / ".gitignore")
        for pattern in (".env", ".venv/", ".coverage", "dist/", ".mypy_cache/", ".ruff_cache/"):
            assert pattern in ignored

    def test_the_api_binds_to_loopback_by_default_and_has_no_cors(self) -> None:
        from ai_agent_engineering.api.settings import ApiSettings

        assert ApiSettings.model_fields["host"].default == "127.0.0.1"
        assert ApiSettings.model_fields["allow_remote_bind"].default is False
        assert ApiSettings.model_fields["docs_enabled"].default is False
        text = (SRC / "api" / "app.py").read_text()
        assert "CORSMiddleware" not in text
        assert "0.0.0.0" not in "".join(p.read_text() for p in (SRC / "api").glob("*.py"))  # noqa: S104


class TestDangerousCode:
    FORBIDDEN_CALLS: ClassVar[set[str]] = {"eval", "exec", "compile", "__import__", "input"}
    FORBIDDEN_MODULES: ClassVar[set[str]] = {
        "pickle",
        "marshal",
        "shelve",
        "subprocess",
        "ctypes",
        "socket",
        "telnetlib",
        "ftplib",
    }
    FORBIDDEN_ATTRS: ClassVar[set[tuple[str, str]]] = {
        ("os", "system"),
        ("os", "popen"),
        ("yaml", "load"),
        ("os", "execv"),
        ("os", "spawnl"),
    }

    def _trees(self) -> list[tuple[Path, ast.Module]]:
        return [(p, ast.parse(p.read_text())) for p in SRC.rglob("*.py")]

    def test_the_library_never_executes_dynamic_code(self) -> None:
        problems = []
        for path, tree in self._trees():
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if isinstance(func, ast.Name) and func.id in self.FORBIDDEN_CALLS:
                    problems.append(f"{path.name}:{node.lineno} calls {func.id}")
                elif (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and (func.value.id, func.attr) in self.FORBIDDEN_ATTRS
                ):
                    problems.append(f"{path.name}:{node.lineno} calls {func.value.id}.{func.attr}")
        assert not problems, problems

    def test_the_library_imports_no_process_or_serialization_hazards(self) -> None:
        problems = []
        for path, tree in self._trees():
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.split(".")[0]]
                else:
                    continue
                problems += [
                    f"{path.name}:{node.lineno} imports {n}"
                    for n in names
                    if n in self.FORBIDDEN_MODULES
                ]
        assert not problems, problems

    def test_dynamic_imports_are_limited_to_the_provider_factory_with_fixed_module_names(
        self,
    ) -> None:
        uses = []
        for path, tree in self._trees():
            for node in ast.walk(tree):
                is_import_module = (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                )
                if is_import_module:
                    uses.append(path.name)
        assert uses == ["factory.py"]
        factory = (SRC / "infrastructure" / "factory.py").read_text()
        assert 'f"ai_agent_engineering.infrastructure.{module_name}"' in factory
        assert re.findall(r'_load_adapter\("([a-z_]+)"', factory) == [
            "openai_provider",
            "anthropic_provider",
        ]

    def test_only_fixed_read_only_demo_tools_are_shipped(self) -> None:
        from ai_agent_engineering.demo import build_demo_environment
        from ai_agent_engineering.domain import ToolSideEffect

        tools = build_demo_environment().tools
        assert {d.name for d in tools.definitions()} == {
            "calculator",
            "reference_lookup",
            "text_stats",
            "unit_converter",
        }
        assert all(d.side_effect is ToolSideEffect.READ_ONLY for d in tools.definitions())

    def test_there_is_no_deserialization_of_untrusted_python_objects(self) -> None:
        for path in list(SRC.rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
            text = path.read_text()
            assert "pickle" not in text, path
            assert "marshal" not in text, path
            assert "yaml.load" not in text, path


class TestDocumentation:
    @pytest.mark.parametrize(
        "name",
        [
            "SECURITY.md",
            "docs/threat-model.md",
            "docs/evaluation.md",
            "docs/observability.md",
            "docs/performance.md",
        ],
    )
    def test_required_documents_exist(self, name: str) -> None:
        assert (ROOT / name).read_text().strip()

    def test_security_policy_invents_no_contact_details_and_states_the_boundaries(self) -> None:
        text = _text(ROOT / "SECURITY.md")
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text), "no e-mail address may be invented"
        assert not re.search(r"\+?\d[\d\s().-]{8,}\d", text), "no phone number may be invented"
        lowered = text.lower()
        for phrase in (
            "not a production-ready",
            "prompt injection",
            "private vulnerability reporting",
        ):
            assert phrase in lowered
