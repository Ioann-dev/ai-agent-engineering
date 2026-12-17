"""Mechanical checks on the repository itself: CI configuration, secrets, dangerous code."""

import ast
import re
import tomllib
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
            "container_verify.py",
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


class TestSecuritySuppressions:
    """Every static-analysis suppression is explicit, specific and reviewed."""

    APPROVED: ClassVar[set[tuple[str, str]]] = {
        ("src/ai_agent_engineering/api/healthcheck.py", "B310"),
        ("src/ai_agent_engineering/domain/enums.py", "B105"),
        ("src/ai_agent_engineering/evaluation/fixtures.py", "B105"),
        ("scripts/api_smoke.py", "B404"),
        ("scripts/api_smoke.py", "B310"),
        ("scripts/api_smoke.py", "B603"),
        ("scripts/container_verify.py", "B404"),
        ("scripts/container_verify.py", "B603"),
        ("scripts/container_verify.py", "B607"),
        ("scripts/container_verify.py", "B108"),
        ("tests/security/test_forwarded_headers.py", "B404"),
        ("tests/security/test_forwarded_headers.py", "B603"),
        ("tests/security/test_forwarded_headers.py", "B310"),
        ("tests/security/test_forwarded_headers.py", "B105"),
        ("tests/security/test_gitleaks_scope.py", "B404"),
        ("tests/security/test_gitleaks_scope.py", "B603"),
    }

    def _suppressions(self) -> set[tuple[str, str]]:
        found: set[tuple[str, str]] = set()
        for folder in ("src", "scripts", "benchmarks", "examples", "tests"):
            for path in (ROOT / folder).rglob("*.py"):
                if path.name == "test_repository_hygiene.py":
                    continue
                for line in path.read_text().splitlines():
                    marker = re.search(r"#\s*nosec\b(.*)$", line)
                    if marker:
                        ids = re.findall(r"B\d{3}", marker.group(1))
                        assert ids, f"bare nosec in {path}: {line.strip()}"
                        found.update((str(path.relative_to(ROOT)), i) for i in ids)
        return found

    def test_only_reviewed_nosec_suppressions_exist_and_none_is_blanket(self) -> None:
        assert self._suppressions() == self.APPROVED

    def test_ruff_security_rules_are_enabled_and_not_ignored_globally(self) -> None:
        text = (ROOT / "pyproject.toml").read_text()
        assert '"S"' in text
        assert re.search(r"^ignore\s*=", text, flags=re.M) is None


class TestContainerConfiguration:
    DOCKERFILE = ROOT / "Dockerfile"

    def _from_lines(self) -> list[str]:
        return [
            line
            for line in self.DOCKERFILE.read_text().splitlines()
            if line.startswith(("FROM ", "ARG PYTHON_IMAGE", "ARG UV_IMAGE"))
        ]

    def test_base_images_are_pinned_by_digest(self) -> None:
        text = self.DOCKERFILE.read_text()
        for name in ("PYTHON_IMAGE", "UV_IMAGE"):
            assert re.search(rf"^ARG {name}=\S+@sha256:[0-9a-f]{{64}}$", text, flags=re.M), name
        for line in self._from_lines():
            if line.startswith("FROM "):
                assert re.match(r"FROM \$\{(PYTHON|UV)_IMAGE\}( AS \w+)?$", line), line

    def test_the_image_is_built_from_the_lockfile_without_dev_dependencies_or_secrets(self) -> None:
        text = self.DOCKERFILE.read_text()
        assert text.count("--locked") >= 2
        assert text.count("--no-dev") >= 2
        assert "uv sync" in text
        assert not re.search(r"^(ADD|COPY)\s+\.\s", text, flags=re.M), (
            "never copy the whole context"
        )
        assert not re.search(r"\bADD\s+https?://", text)
        assert not re.search(r"^ENV\s+\S*(TOKEN|SECRET|PASSWORD|API_KEY)\S*=", text, flags=re.M)
        assert not re.search(r"^ARG\s+\S*(TOKEN|SECRET|PASSWORD|API_KEY)", text, flags=re.M)

    def test_the_final_stage_is_non_root_with_a_healthcheck_and_exec_form_command(self) -> None:
        final = self.DOCKERFILE.read_text().split("AS runtime", 1)[1]
        assert re.search(r"^USER 10001:10001$", final, flags=re.M)
        assert "HEALTHCHECK" in final
        assert re.search(r'^CMD \["python", "-m", "ai_agent_engineering.api"\]$', final, flags=re.M)
        assert "STOPSIGNAL SIGTERM" in final
        assert "AGENT_API_TOKEN" not in re.sub(r"#.*", "", final)

    def test_dockerignore_denies_everything_by_default(self) -> None:
        lines = [
            line.strip()
            for line in (ROOT / ".dockerignore").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        assert lines[0] == "**"
        allowed = {line for line in lines if line.startswith("!")}
        assert allowed == {"!pyproject.toml", "!uv.lock", "!README.md", "!src/", "!src/**"}

    def test_compose_publishes_on_loopback_only_and_hardens_the_container(self) -> None:
        text = _text(ROOT / "compose.yaml")
        active = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        assert re.search(r'- "127\.0\.0\.1:\$\{AGENT_API_HOST_PORT:-8000\}:8000"', active)
        assert not re.search(
            r'- "(0\.0\.0\.0:)?\$?\{?[\w:-]*\}?:?\d+:\d+"', active.replace("127.0.0.1:", "X")
        )
        assert "read_only: true" in active
        assert "cap_drop: [ALL]" in active
        assert "no-new-privileges:true" in active
        assert "AGENT_LLM_PROVIDER: fake" in active
        assert "AGENT_API_TOKEN: ${AGENT_API_TOKEN:?" in active
        assert "privileged" not in active
        assert "network_mode: host" not in active
        assert "volumes:" not in active, "no host paths are mounted"
        assert "replicas" not in active, "sessions and tasks are in memory: one process only"


class TestVersioning:
    def test_package_metadata_runtime_version_and_changelog_agree(self) -> None:
        from ai_agent_engineering import __version__

        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
        assert pyproject["project"]["version"] == __version__
        changelog = (ROOT / "CHANGELOG.md").read_text()
        headings = re.findall(r"^## \[([^\]]+)\]", changelog, flags=re.M)
        assert headings[0] == "Unreleased" or headings[0] == __version__
        assert __version__ in headings
        assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)

    def test_the_lockfile_records_the_current_project_version(self) -> None:
        from ai_agent_engineering import __version__

        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        project = next(p for p in lock["package"] if p["name"] == "ai-agent-engineering")
        assert project["version"] == __version__

    def test_no_invented_publication_date_or_license_is_asserted(self) -> None:
        changelog = (ROOT / "CHANGELOG.md").read_text()
        assert not re.search(r"^## \[1\.0\.0\] - \d{4}-\d{2}-\d{2}", changelog, flags=re.M)
        assert not (ROOT / "LICENSE").exists()
        assert "Copyright © 2026 Ioann Serediuk" in (ROOT / "README.md").read_text()
