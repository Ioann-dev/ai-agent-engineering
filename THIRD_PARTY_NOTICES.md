# Third-party notices

This project's own source is © 2026 Ioann Serediuk. It vendors no third-party source code. It depends on
the open-source packages below, which are installed from PyPI according to `uv.lock` and keep their own
licenses. Versions and license identifiers were read from the installed package metadata on the day the
Docker image was verified; consult each project for the full license text, which also ships inside each
installed package's `*.dist-info/` directory.

## Runtime dependencies (in the default container image)

| Package | Version | License |
| --- | --- | --- |
| annotated-doc | 0.0.7 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| fastapi | 0.168.1 | MIT |
| h11 | 0.16.0 | MIT |
| idna | 3.22 | BSD-3-Clause |
| opentelemetry-api | 1.46.1 | Apache-2.0 |
| pydantic | 2.14.4 | MIT |
| pydantic-settings | 2.16.4 | MIT |
| pydantic-core | 2.50.5 | MIT |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| starlette | 1.10.0 | BSD-3-Clause |
| typing-extensions | 4.16.0 | PSF-2.0 |
| typing-inspection | 0.4.5 | MIT |
| uvicorn | 0.58.0 | BSD-3-Clause |

## Optional provider SDKs (not in the default image)

`openai` 3.71.0 (Apache-2.0), `anthropic` 2.21.0 (Apache-2.0) and their dependencies, for example
`httpx2` / `httpcore2` (BSD-3-Clause) and `jiter` (MIT). The lockfile pins the complete set.

## Development tools (never in the runtime image)

pytest (MIT), pytest-asyncio (Apache-2.0), pytest-cov (MIT), coverage (Apache-2.0), Ruff (MIT), mypy (MIT).

## Container base image

The Docker image is based on the official `python:3.12-slim` image (Debian 13 "trixie" and CPython, under
the PSF license and the licenses of Debian's packages) and copies the `uv` binary (MIT or Apache-2.0)
from `ghcr.io/astral-sh/uv` during the build only. Debian package licenses are under
`/usr/share/doc/*/copyright` inside the image. If you redistribute a built image, you are responsible
for complying with those licenses.

This file is informational and is not legal advice.
