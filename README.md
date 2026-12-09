<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)


# 项目结构

## 入口脚本

| 文件 | 说明 |
| --- | --- |
| [bench.py](bench.py) | 性能基准测试脚本，测量推理吞吐量 |
| [example.py](example.py) | 最简使用示例，加载模型并生成文本 |

## 顶层与工具类

| 文件 | 说明 |
| --- | --- |
| [nanovllm/__init__.py](nanovllm/__init__.py) | 包入口，对外暴露 `LLM` 和 `SamplingParams` |
| [nanovllm/config.py](nanovllm/config.py) | 运行配置类 `Config`，集中存放超参数与资源限制 |
| [nanovllm/llm.py](nanovllm/llm.py) | 对外使用的 `LLM` 类（继承 `LLMEngine`） |
| [nanovllm/sampling_params.py](nanovllm/sampling_params.py) | 采样参数类，控制生成随机性与长度 |
| [nanovllm/utils/context.py](nanovllm/utils/context.py) | 全局上下文，传递当前批次的元信息 |
| [nanovllm/utils/loader.py](nanovllm/utils/loader.py) | 从 safetensors 加载模型权重 |

## engine 目录

| 文件 | 说明 |
| --- | --- |
| [nanovllm/engine/sequence.py](nanovllm/engine/sequence.py) | 请求序列类，表示一个正在被处理的请求 |
| [nanovllm/engine/block_manager.py](nanovllm/engine/block_manager.py) | KV cache 块管理 + 前缀缓存（prefix caching） |
| [nanovllm/engine/scheduler.py](nanovllm/engine/scheduler.py) | 调度器，决定每轮处理哪些序列、进入 prefill 还是 decode |
| [nanovllm/engine/llm_engine.py](nanovllm/engine/llm_engine.py) | 引擎核心，驱动模型逐步生成并汇总结果 |
| [nanovllm/engine/model_runner.py](nanovllm/engine/model_runner.py) | 模型执行器，负责前向计算与 CUDA graph 加速 |

## layers 目录

| 文件 | 说明 |
| --- | --- |
| [nanovllm/layers/activation.py](nanovllm/layers/activation.py) | SiLU 门控激活层 |
| [nanovllm/layers/attention.py](nanovllm/layers/attention.py) | 注意力机制（含 Triton 写缓存内核与 FlashAttention） |
| [nanovllm/layers/embed_head.py](nanovllm/layers/embed_head.py) | 词嵌入层与输出头（支持张量并行） |
| [nanovllm/layers/layernorm.py](nanovllm/layers/layernorm.py) | RMSNorm 归一化层 |
| [nanovllm/layers/linear.py](nanovllm/layers/linear.py) | 各种支持张量并行的线性层 |
| [nanovllm/layers/rotary_embedding.py](nanovllm/layers/rotary_embedding.py) | 旋转位置编码（RoPE） |
| [nanovllm/layers/sampler.py](nanovllm/layers/sampler.py) | 采样器，把 logits 变成具体 token |

## models 目录

| 文件 | 说明 |
| --- | --- |
| [nanovllm/models/qwen3.py](nanovllm/models/qwen3.py) | Qwen3 完整模型结构（注意力 + MLP + 解码器堆叠） |

## 注释方式

- 每个文件顶部添加一行模块功能说明 docstring。
- 关键类/函数用 docstring 说明作用。
- 每一行代码用行尾注释或前置注释解释其作用。
- 仅添加注释，未改动任何代码逻辑，`python3 -m py_compile` 全部通过。
