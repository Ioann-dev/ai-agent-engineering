# 0006. Optional external provider integrations

## Context
Most users of the library do not need the OpenAI or Anthropic SDKs, and large dependency trees enlarge the
supply-chain surface and the container.

## Decision
SDK adapters live behind optional extras (`openai`, `anthropic`); the core install has only Pydantic and
pydantic-settings, and the API adds FastAPI and uvicorn. The provider factory imports an adapter module by
a fixed name only when selected and raises an actionable configuration error if the extra is missing.
Keys are `SecretStr`, never logged, traced, labelled or returned. The default Docker image does not include
the SDKs (`PROVIDER_EXTRAS` build argument opts in).

## Alternatives considered
- Hard dependencies on both SDKs: simpler install, larger image and attack surface.
- Plugin discovery via entry points or arbitrary import paths: dynamic code loading from configuration.

## Consequences
Core install and tests work without extras (verified), and the default image is smaller (230 MB vs 318 MB
with both SDKs, measured).

## Remaining limitations
Adapters are verified only against the real SDKs over a mocked transport. Live behavior and model-specific
parameter limits are unverified; live use needs separate, explicit authorization and the user's own keys.
