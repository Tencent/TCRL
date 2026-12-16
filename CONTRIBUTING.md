# Contributing to TCRL Python SDK

Thanks for helping improve the SDK. This repository contains the Python client, types, transport layer and the `tcrl` CLI. Runnable recipes, examples and Agent Skills live in the `tcrl-cookbook` package.

## Reporting issues

Please include:

- `tcrl version` and `python --version`
- A minimal reproduction (code snippet or CLI command)
- Relevant output with `TCRL_LOG=debug` enabled
- **Redact credentials**: never paste `TCRL_API_KEY` or any `tml-` token into an issue

## Development setup

```bash
git clone https://github.com/Tencent/TCRL.git
cd TCRL
uv sync
```

Before opening a pull request, run:

```bash
pytest
ruff check .
ruff format .
pyright
mypy
```

## Pull requests

- Keep public API changes minimal and backwards compatible; add or update tests for behavioral changes.
- Keep the wire protocol and the `tcrl://` path presentation consistent with the existing behavior (see [Compatibility notes](README.md#compatibility-notes)).
- Update `README.md` and `README_zh.md` when user-facing behavior or commands change.
- Use a short, descriptive commit message and explain the motivation in the PR description.

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.
