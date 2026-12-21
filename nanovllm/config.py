"""config.py：定义运行配置类 Config，集中存放模型的各类超参数和资源限制。"""
import os  # 用于检查模型路径是否存在
from dataclasses import dataclass  # 用数据类来简洁地定义带默认值的配置项
from transformers import AutoConfig  # 从模型目录自动读取模型原始配置（如层数、头数、隐藏维度等）
from nanovllm.utils.device import is_mps  # 判断当前是否运行在 Apple MPS 后端


@dataclass(slots=True)  # @dataclass 自动生成 __init__ 等方法；slots=True 节省内存
class Config:
    model: str  # 模型权重所在的目录路径（无默认值，必须传入）
    max_num_batched_tokens: int = 16384  # 一次 prefill 阶段最多处理多少个 token（批处理上限）
    max_num_seqs: int = 512  # 最多同时运行的请求（序列）数量
    max_model_context_len: int = 4096  # 模型支持的最大上下文长度（token 数）
    gpu_memory_utilization_limit: float = 0.9  # 允许使用的显存比例（0.9 表示最多用 90% 显存）
    tensor_parallel_size: int = 1  # 张量并行的卡数（1 表示单卡，不拆分）
    enforce_eager: bool = False  # 是否强制 eager 模式（False 时会用 CUDA graph 加速）
    hf_config: AutoConfig | None = None  # 模型的原始配置对象，稍后在 __post_init__ 里自动填充
    end_of_sign: int = -1  # 结束符（end of sequence）的 token id，稍后由分词器填充
    kvcache_block_size: int = 256  # KV cache 每个“块”能容纳的 token 数
    num_kvcache_blocks: int = -1  # KV cache 的总块数，稍后根据显存大小动态计算
    enable_prefix_caching: bool = True  # 是否开启基于哈希的前缀缓存（跨请求复用相同前缀的 KV 块）

    def __post_init__(self):  # 数据类创建完成后自动调用，用来做校验和补充字段
        assert os.path.isdir(self.model)  # 检查模型目录确实存在
        assert self.kvcache_block_size % 256 == 0  # 块大小必须是 256 的整数倍（硬件/算法约束）
        if is_mps():  # MPS 后端没有 NCCL / CUDA graph / Triton，需要做统一收口
            self.tensor_parallel_size = 1  # 强制单卡（MPS 上不能做多卡张量并行）
            self.enforce_eager = True  # 强制 eager 模式（MPS 不支持 CUDA graph 捕获）
            self.enable_prefix_caching = False  # 关闭前缀缓存（MPS 上按正确性优先，简化 KV 复用链路）
        assert 1 <= self.tensor_parallel_size <= 8  # 张量并行卡数限制在 1~8 之间
        self.hf_config = AutoConfig.from_pretrained(self.model)  # 读取模型的原始配置
        self.max_model_context_len = min(self.max_model_context_len, self.hf_config.max_position_embeddings)  # 实际最大长度不能超过模型训练时的位置上限
