"""rotary_embedding.py：实现旋转位置编码（RoPE），让模型感知 token 之间的相对位置。"""
from functools import lru_cache  # 缓存函数结果，避免重复创建相同参数的模块
import torch  # PyTorch
from torch import nn  # 神经网络基类
from nanovllm.utils.device import maybe_compile  # 按设备决定是否启用 torch.compile


def apply_rotary_emb(
    x: torch.Tensor,  # 输入张量（query 或 key）
    cos: torch.Tensor,  # 预计算的余弦值
    sin: torch.Tensor,  # 预计算的正弦值
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)  # 把最后一维切成前后两半
    y1 = x1 * cos - x2 * sin  # 旋转后的前半部分（复数乘法的实部）
    y2 = x2 * cos + x1 * sin  # 旋转后的后半部分（复数乘法的虚部）
    return torch.cat((y1, y2), dim=-1).to(x.dtype)  # 拼回去并恢复原始类型


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,  # 注意力头维度
        rotary_dim: int,  # 参与旋转的维度数
        max_position_embeddings: int,  # 支持的最大位置数
        base: float,  # RoPE 的频率基数（如 10000 或 1000000）
    ) -> None:
        super().__init__()
        self.head_size = head_size  # 保存头维度
        assert rotary_dim == head_size  # 这里要求旋转维度等于头维度
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))  # 计算一组倒数频率（几何递减）
        t = torch.arange(max_position_embeddings, dtype=torch.float)  # 位置编号 0~max-1
        freqs = torch.einsum("i,j -> ij", t, inv_freq)  # 位置 × 频率，得到每个位置的旋转角
        cos = freqs.cos()  # 余弦
        sin = freqs.sin()  # 正弦
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)  # 把 cos、sin 拼一起并加一维，做成缓存
        self.register_buffer("cos_sin_cache", cache, persistent=False)  # 注册为 buffer（不随权重保存）

    @maybe_compile  # 编译加速（仅 CUDA 生效）
    def forward(
        self,
        positions: torch.Tensor,  # 每个 token 的位置
        query: torch.Tensor,  # query 张量
        key: torch.Tensor,  # key 张量
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回旋转后的 query 和 key
        cos_sin = self.cos_sin_cache[positions]  # 按位置取出对应的 cos、sin
        cos, sin = cos_sin.chunk(2, dim=-1)  # 拆成 cos 和 sin 两半
        query = apply_rotary_emb(query, cos, sin)  # 对 query 做旋转
        key = apply_rotary_emb(key, cos, sin)  # 对 key 做旋转
        return query, key  # 返回结果


@lru_cache(1)  # 缓存最近一次结果，相同参数直接复用
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
):
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)  # 创建旋转编码模块
    return rotary_emb  # 返回该模块
