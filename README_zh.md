# TCRL Python SDK（中文）

[![PyPI](https://img.shields.io/pypi/v/tencent-tcrl.svg)](https://pypi.org/project/tencent-tcrl/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**TCRL（Tencent Cloud Reinforcement Learning，腾讯云模型微调服务）的官方 Python SDK。** TCRL 是面向大模型的云原生 Serverless 后训练服务：本地写数据、Loss、Reward 与训练循环，云端 GPU 负责 `forward_backward`、`optim_step` 与 `sample`，分布式环境、并行策略与调度由平台托管。

> 完整 API、环境变量、CLI 与排错说明见 [英文 README](README.md)；本文是中文快速上手与导航。

## 这个仓库是什么？

这个仓库只放 **SDK 本体**：客户端、类型、传输层与 `tcrl` 命令行。目标是让训练入口足够小、足够稳定：

- **不是黑盒微调**：数据组织、自定义 Loss、Reward、训练循环与评测口径都留在你的代码里。
- **换模型只改一个字符串**：基座权重通过 `model_id` 直接指定，不需要下载、上传 TB 级权重。
- **权重带得走**：采用 LoRA 微调，训练出的 adapter 可下载、发布、推送到 Hugging Face，也能在 TCRL 之外使用。

配套的可运行示例与 Skill 在 `tcrl-cookbook` 包里，不在本仓库。

## 分工一览

| 你负责（本地） | TCRL 负责（云端） |
| --- | --- |
| 数据、`Datum` / `ModelInput`、RL 环境、Reward | 多 GPU 上的前反向与优化器更新 |
| 损失函数、训练循环、评测逻辑 | 并行切分、显存/通信优化、故障重试 |
| `forward_backward()` / `optim_step()` / `sample()` 调用 | 基座权重准备、加载与版本管理 |
| Checkpoint 与实验记录 | 调度、任务追踪、日志、用量统计 |

## 快速启动

### 1. 安装

```bash
pip install tencent-tcrl
pip install tcrl-cookbook   # 可选：可运行的后训练示例、recipes 与 Skills
```

需要 Python >= 3.11。可选依赖：`pip install "tencent-tcrl[aiohttp,torch]"`。

### 2. 配置 API Key

在 [TCRL 控制台](https://console.cloud.tencent.com/emr/tcrl) 创建 API Key（以 `tml-` 开头），然后：

```bash
export TCRL_API_KEY="tml-xxxxxxxx"
```

### 3. 跑第一个 LoRA 训练循环

```python
from tcrl import ServiceClient, types

service_client = ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model="Qwen/Qwen3-8B", rank=16
)

tokenizer = training_client.get_tokenizer()
prompt = tokenizer.encode("Translate into French: The weather is nice today.")
target = tokenizer.encode("Il fait beau aujourd'hui.") + [tokenizer.eos_token_id]

datum = types.Datum(
    model_input=types.ModelInput.from_ints(prompt),
    loss_fn_inputs={"target_tokens": target, "weights": [1.0] * len(target)},
)

fwdbwd = training_client.forward_backward([datum], "cross_entropy")
optim = training_client.optim_step(types.AdamParams(learning_rate=1e-4))
print("loss:", fwdbwd.result().loss)
optim.result()

print(training_client.save_state("my-first-run").result().path)
```

### 4. 采样与权重

```python
sampling_client = service_client.create_sampling_client(
    base_model="Qwen/Qwen3-8B"   # 或 model_path="tcrl://run-id/weights/0001"
)
resp = sampling_client.sample(
    prompt=types.ModelInput.from_ints(sampling_client.get_tokenizer().encode("1+1=")),
    num_samples=4,
    sampling_params=types.SamplingParams(max_tokens=64, temperature=0.8),
).result()
```

命令行可以完成 Checkpoint 的完整生命周期：

```bash
tcrl checkpoint list
tcrl checkpoint download <tcrl://run-id/weights/0001> --output ./models/
tcrl checkpoint push-hf <tcrl://run-id/sampler_weights/000040> --repo username/my-lora-adapter
```

## 学习路线

从 SDK 到完整后训练实验，建议按这个顺序：

1. **SDK 基础**：`ServiceClient` → `create_lora_training_client` → `forward_backward` / `optim_step` → `save_state`。
2. **SFT**：用 `tcrl-cookbook` 的 chat SFT recipe 跑通数据处理、assistant-only loss mask 与评测。
3. **自定义 Loss / 偏好优化**：`forward_backward_custom`，自己定义监督信号。
4. **RL / GRPO**：`sample` 做 rollout，本地算 Reward 与 advantage，再提交梯度更新。
5. **权重与上线**：`save_weights_for_sampler` → `SamplingClient` 评测 → 下载或推送 adapter。

## Cookbook、recipes 与 Skills

| 层 | 提供什么 |
| --- | --- |
| Recipes | 可直接运行的 SFT / 偏好优化 / RL 训练脚本，含数据加载、指标与评测 |
| Skills | 面向编码 Agent 的技能：提交任务、解读训练指标、给出调参建议，形成零代码训练路径 |
| Examples | `Datum` 构造、自定义 Loss、Reward 与 Checkpoint 处理的参考实现 |

```bash
export TCRL_API_KEY=<your-api-key>
python3 -m tcrl_cookbook.recipes.chat_sl.train \
    model_name=Qwen/Qwen3-8B \
    dataset=no_robots \
    train_on_what=last_assistant_turn \
    learning_rate=5e-5 \
    batch_size=64 \
    lora_rank=32 \
    eval_every=60 \
    save_every=60
```

## 相关链接

- GitHub（SDK 源码）：https://github.com/Tencent/TCRL
- PyPI（SDK）：https://pypi.org/project/tencent-tcrl/
- PyPI（Cookbook / recipes / Skills）：https://pypi.org/project/tcrl-cookbook/
- 控制台与 API Key：https://console.cloud.tencent.com/emr/tcrl
- 产品概述：https://cloud.tencent.com/document/product/589/139320
- 产品优势：https://cloud.tencent.com/document/product/589/139322
- 模型与定价：https://cloud.tencent.com/document/product/589/139323

## 贡献

欢迎通过 [Issues](https://github.com/Tencent/TCRL/issues) 反馈问题、通过 Pull Request 补充能力与示例，细则见 [CONTRIBUTING.md](CONTRIBUTING.md)。如果这个仓库对你有帮助，也欢迎点一个 Star。

## 许可证

Apache License 2.0 — 见 [LICENSE](LICENSE)。
