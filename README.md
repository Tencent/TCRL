# tcrl Python SDK

The official Python SDK for the tcrl training service: LoRA fine-tuning, sampling/inference, checkpoint management, and a command-line tool.

- Package: `tcrl` · Version: `0.1.0` · License: Apache-2.0
- CLI entry point: `tcrl`

## Features

- **Training** — `create_lora_training_client` builds a LoRA training client supporting `forward`, `forward_backward`, `forward_backward_custom` (custom loss), and `optim_step`
- **Sampling** — `SamplingClient.sample` / `compute_logprobs` with temperature, `top_k` / `top_p`, stop sequences, and more
- **Checkpoints** — `save_state` / `load_state` (optionally with optimizer state) and `save_weights_for_sampler`, all using `tcrl://` paths
- **Future-based concurrency** — every long-running call returns an `APIFuture` that you can block on with `.result()` or `await`; submit many requests at once and collect results later
- **Sync and async APIs** — synchronous methods plus `*_async` variants
- **Pluggable transport** — `httpx` by default, `aiohttp` optional; `torch` tensors are accepted directly
- **CLI** — `tcrl run`, `tcrl checkpoint`, `tcrl version`, with `--format json`

## Requirements

- Python **>= 3.11**
- An API key for the tcrl service (must start with the `tml-` prefix)
- No version pinning: the server's exact-version gate only applies to `tinker` SDK clients; `tcrl` identifies itself with the `X-TCRL-SDK-Version` header and is accepted on any version

## Installation

### 1. uv (recommended, isolated environment)

```bash
cd tcrl
uv venv --python 3.12
uv pip install -e .
```

Or create the environment and install dev dependencies in one step:

```bash
uv sync
uv run tcrl --help
```

### 2. pip (install into the current environment)

```bash
cd tcrl
pip install -e .                      # editable install: code changes take effect immediately
pip install -e ".[aiohttp]"           # add the aiohttp transport
pip install -e ".[torch]"             # add torch (direct tensors, custom losses)
pip install -e ".[aiohttp,torch]"     # all optional dependencies
```

### 3. Build a distribution, then install it

```bash
cd tcrl
uv build                              # outputs dist/tencent_tcrl-0.1.0.tar.gz and dist/tencent_tcrl-0.1.0-py3-none-any.whl
pip install dist/tencent_tcrl-0.1.0-py3-none-any.whl
```

> Building requires `hatchling==1.26.3` and `hatch-fancy-pypi-readme`; pip fetches them automatically.

### 4. Install from the lock file

```bash
pip install -r requirements-dev.lock   # dev dependencies: pytest, ruff, pyright, mypy, ...
```

### Verify the installation

```bash
python -c "import tcrl; print(tcrl.__version__)"   # 0.1.0
tcrl version                                       # tcrl 0.1.0
tcrl --help
```

## Configuration

Set your API key before the first call:

```bash
export TCRL_API_KEY="tml-xxxxxxxx"
# optional: override the default service endpoint (default: http://api.tencenttcrl.com)
export TCRL_BASE_URL="http://api.tencenttcrl.com"
```

You can also pass these explicitly in code: `ServiceClient(api_key="tml-...", base_url="...")`.

## Quickstart

### Training (LoRA fine-tuning)

```python
import tcrl
from tcrl import ServiceClient, types

service_client = ServiceClient()

# Create a LoRA training client (rank controls the number of trainable parameters)
training_client = service_client.create_lora_training_client(
    base_model="Qwen/Qwen3-8B",
    rank=16,
)

tokenizer = training_client.get_tokenizer()
prompt_tokens = tokenizer.encode("Translate into French: The weather is nice today.")
target_tokens = tokenizer.encode("Il fait beau aujourd'hui.") + [tokenizer.eos_token_id]

datum = types.Datum(
    model_input=types.ModelInput.from_ints(prompt_tokens),
    loss_fn_inputs={
        "target_tokens": target_tokens,                # list[int] / numpy array / torch.Tensor
        "weights": [1.0] * len(target_tokens),         # per-token loss weights
    },
)

# Submit the forward/backward pass and the optimizer step, then collect the results
fwdbwd_future = training_client.forward_backward([datum], "cross_entropy")
optim_future = training_client.optim_step(types.AdamParams(learning_rate=1e-4))

print("loss:", fwdbwd_future.result().loss)
optim_future.result()

# Persist training state (including the optimizer) so you can resume later
save_future = training_client.save_state("my-first-run")
print("saved to:", save_future.result().path)
```

Resume from a checkpoint:

```python
# Weights only
training_client = service_client.create_training_client_from_state(
    "tcrl://run-id/weights/checkpoint-001"
)
# Weights plus optimizer state
training_client = service_client.create_training_client_from_state_with_optimizer(
    "tcrl://run-id/weights/checkpoint-001"
)
```

### Sampling / inference

```python
sampling_client = service_client.create_sampling_client(
    base_model="Qwen/Qwen3-8B"          # or model_path="tcrl://run-id/weights/checkpoint-001"
)
tokenizer = sampling_client.get_tokenizer()

prompt = types.ModelInput.from_ints(tokenizer.encode("1+1="))
response = sampling_client.sample(
    prompt=prompt,
    num_samples=4,
    sampling_params=types.SamplingParams(max_tokens=64, temperature=0.8),
).result()

for seq in response.sequences:
    print(seq.stop_reason, tokenizer.decode(seq.tokens))
```

### Checkpoint path scheme

Paths are always presented with the `tcrl://` scheme, for example:

```
tcrl://f4f58894-8ae4-4161-857c-23a663682f34:train:0/sampler_weights/test-sampler
```

The service speaks the tinker protocol, which reports and expects `tinker://`
URIs and `tinker_path` fields, so the SDK swaps the scheme back to `tinker://`
right before a request leaves the process, and swaps it to `tcrl://` on the way
back (responses, CLI output). You can therefore copy any path you see and pass
it straight back into `load_state`, `create_sampling_client`,
`create_training_client_from_state`, or the CLI — both schemes are accepted on
input, only `tcrl://` is ever shown.

Wire-level identifiers are deliberately left as the tinker protocol defines
them (the `tinker://` scheme, the `tinker_path` JSON key, and the `X-Tinker-*`
request headers); only the values the SDK hands to you are rebranded.

### Concurrency with futures

```python
# Submit several requests first, then await them one by one to maximize overlap
f1 = training_client.forward(data_a, "cross_entropy")
f2 = training_client.forward(data_b, "cross_entropy")
loss_a, loss_b = f1.result().loss, f2.result().loss

# An APIFuture can also be awaited from your own event loop
# result = await f1
```

### Error handling

```python
from tcrl import TcrlError, NotFoundError, RateLimitError

try:
    service_client.create_sampling_client(model_path="tcrl://run-id/weights/missing")
except NotFoundError:
    ...
except RateLimitError:
    ...
except TcrlError as exc:      # base class of all SDK errors
    print("request failed:", exc)
```

## Command line interface

```bash
tcrl version                            # print CLI and SDK versions
tcrl --format json run list             # list training runs (JSON output)
tcrl run info <run-id>                  # show details for one run
tcrl checkpoint list                    # list checkpoints (latest 20; --limit=0 for all)
tcrl checkpoint list --run-id <run-id>  # list checkpoints of a specific run
tcrl checkpoint info <tcrl://run-id/weights/0001>
tcrl checkpoint download <tcrl://run-id/weights/0001> --output ./models/
tcrl checkpoint publish <tcrl://run-id/weights/0001>
tcrl checkpoint unpublish <tcrl://run-id/weights/0001>
tcrl checkpoint delete <tcrl://run-id/weights/0001>
tcrl checkpoint push-hf <tcrl://run-id/sampler_weights/000040> --repo username/my-lora-adapter
```

| Command | Subcommands | Description |
| --- | --- | --- |
| `tcrl run` | `list` / `info` | List training runs, show run details |
| `tcrl checkpoint` | `list` / `info` / `download` / `publish` / `unpublish` / `delete` / `push-hf` | Full checkpoint lifecycle management |
| `tcrl version` | — | Show version information |

Global option: `-f, --format [table|json]`, defaults to `table`.

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `TCRL_API_KEY` | none (required) | Service credentials; must start with `tml-` |
| `TCRL_BASE_URL` | `http://api.tencenttcrl.com` | Service endpoint |
| `TCRL_LOG` | unset | Set to `debug` or `info` to enable SDK logging |
| `TCRL_TELEMETRY` | `1` | Telemetry switch; `0/false/no/off` disables it |
| `TCRL_TAGS` | empty | Comma-separated session tags forwarded to the server |
| `TCRL_FEATURE_GATES` | `async_sampling` | Comma-separated feature flags |
| `TCRL_LLAMA3_TOKENIZER_ID` | unset | HuggingFace repo id of an ungated Llama 3 tokenizer; needed to load a tokenizer for `meta-llama/Llama-3*` models without Hub credentials |
| `CLOUDFLARE_ACCESS_CLIENT_ID` / `_SECRET` | unset | Automatically attached as headers when the service sits behind Cloudflare Access |

## Project layout

```
tcrl/
├── pyproject.toml            # packaging config (name=tcrl, version=0.1.0, entry point tcrl)
├── src/tcrl/
│   ├── __init__.py           # public exports (clients, types, errors)
│   ├── _client.py            # low-level HTTP clients (Tcrl / AsyncTcrl)
│   ├── _exceptions.py        # TcrlError and API error types
│   ├── _version.py           # version read from package metadata
│   ├── types/                # request/response models (ModelInput, Datum, AdamParams, ...)
│   ├── lib/
│   │   ├── public_interfaces/ # ServiceClient / TrainingClient / SamplingClient / APIFuture
│   │   ├── internal_client_holder.py  # background event loop, connection pool, sessions
│   │   ├── retry_handler.py  # retry policy
│   │   └── telemetry.py      # telemetry
│   ├── resources/            # generated REST resource layer
│   └── cli/                  # command-line implementation
└── tests/                    # pytest test suite
```

## Development

```bash
uv sync                 # install dev dependencies
pytest                  # run tests (the -n auto flag is enabled in addopts)
ruff check .            # lint
ruff format .           # format
pyright                 # strict type checking
mypy                    # type checking (tests and _files.py excluded)
```

Type checking is configured in `pyproject.toml` (`[tool.pyright]`) and `mypy.ini`; lint and format rules live in `.ruff.toml`.

## Compatibility notes

- **Version gate** — every request carries `X-TCRL-SDK-Version: <version>`, which tells the server this is a `tcrl` client and lets it skip the exact-version check it enforces for `tinker` SDK clients (pinned to `0.12.0`). tcrl SDK clients are therefore never rejected with `Unsupported SDK version`.
- **Not exposed** — `health_check()` (`/healthz`) and `unload_model()` (`/unload_model`) are not available: the tcrl server exposes no such endpoints, so the generated resource methods were removed.
- **Wire protocol** — everything you see is rebranded to `tcrl://` (see [Checkpoint path scheme](#checkpoint-path-scheme)), while the wire format stays `tinker://` URIs, the `tinker_path` JSON key, and the `X-Tinker-*` request headers.

## Troubleshooting

- **`importlib.metadata.PackageNotFoundError: tcrl`**
  The SDK reads its version from installed package metadata, so install it first (`pip install -e .`); running with only `PYTHONPATH=src` will not work.
- **`Unsupported SDK version '...'`**
  Only raised for `tinker` SDK clients (pinned to `0.12.0` by `SUPPORTED_SDK_VERSION`) that do not send `X-TCRL-SDK-Version`. Any version of the `tcrl` SDK is accepted, so seeing this means the request was not issued by this SDK.
- **Invalid checkpoint path**
  Paths must look like `tcrl://run-id/weights/0001`. The backend `tinker://...` form is accepted on input, but everything the SDK shows you uses `tcrl://`.
- **`api_key must start with the 'tml-' prefix`**
  The API key must begin with `tml-`; request a valid key from the service provider.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
