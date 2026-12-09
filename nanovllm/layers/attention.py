"""attention.py：注意力机制，包含把 K/V 写入缓存的 Triton 内核，以及 FlashAttention 调用。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
import triton  # Triton：用于写高性能 GPU 内核
import triton.language as tl  # Triton 的编程语言接口

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # FlashAttention 的高效注意力函数
from nanovllm.utils.context import get_context  # 全局上下文


@triton.jit  # 标记为 Triton JIT 内核，会在 GPU 上并行执行
def store_kvcache_kernel(
    key_ptr,  # key 张量的内存指针
    key_stride,  # key 相邻“样本”之间的步长（用于定位第 idx 个样本）
    value_ptr,  # value 张量的内存指针
    value_stride,  # value 相邻样本之间的步长
    k_cache_ptr,  # K 缓存张量的指针
    v_cache_ptr,  # V 缓存张量的指针
    slot_mapping_ptr,  # 槽位映射指针（每个 token 要写到哪个槽位）
    D: tl.constexpr,  # 每个样本要写的维度数（编译期常量）
):
    idx = tl.program_id(0)  # 当前线程块处理第 idx 个 token（每个 token 一个线程块）
    slot = tl.load(slot_mapping_ptr + idx)  # 读取该 token 对应的槽位编号
    if slot == -1: return  # 槽位为 -1 表示该 token 无需写入，直接返回
    key_offsets = idx * key_stride + tl.arange(0, D)  # 计算 key 中该 token 对应的 D 个连续地址
    value_offsets = idx * value_stride + tl.arange(0, D)  # 计算 value 中对应的地址
    key = tl.load(key_ptr + key_offsets)  # 从 key 读出这 D 个数
    value = tl.load(value_ptr + value_offsets)  # 从 value 读出这 D 个数
    cache_offsets = slot * D + tl.arange(0, D)  # 计算缓存里该槽位对应的 D 个地址
    tl.store(k_cache_ptr + cache_offsets, key)  # 把 key 写入 K 缓存的槽位
    tl.store(v_cache_ptr + cache_offsets, value)  # 把 value 写入 V 缓存的槽位


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """把当前一批 key/value 按槽位映射写入 KV cache（调用上面的 Triton 内核）。"""
    N, num_heads, head_dim = key.shape  # 解析 key 的形状：样本数、头数、头维度
    D = num_heads * head_dim  # 每个样本要写的总维度（头数 × 头维度）
    assert key.stride(-1) == 1 and value.stride(-1) == 1  # 校验最后一维连续（内存布局要求）
    assert key.stride(1) == head_dim and value.stride(1) == head_dim  # 校验头维度步长正确
    assert k_cache.stride(1) == D and v_cache.stride(1) == D  # 校验缓存布局正确
    assert slot_mapping.numel() == N  # 槽位数必须等于样本数
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)  # 启动 N 个线程块执行内核


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,  # query 注意力头数
        head_dim,  # 每个头的维度
        scale,  # 注意力缩放系数（通常是 1/sqrt(head_dim)）
        num_kv_heads,  # key/value 头数（GQA 场景下可能少于 query 头数）
    ):
        super().__init__()
        self.num_heads = num_heads  # 保存 query 头数
        self.head_dim = head_dim  # 保存头维度
        self.scale = scale  # 保存缩放系数
        self.num_kv_heads = num_kv_heads  # 保存 KV 头数
        self.k_cache = self.v_cache = torch.tensor([])  # 初始化 K/V 缓存为空张量（稍后会被替换成真实缓存）

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):  # 前向计算
        context = get_context()  # 取全局上下文
        k_cache, v_cache = self.k_cache, self.v_cache  # 取本层的 K/V 缓存
        if k_cache.numel() and v_cache.numel():  # 如果缓存非空（已分配）
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)  # 把当前 K/V 写入缓存
        if context.is_prefill:  # prefill 阶段
            if context.block_tables is not None:    # 如果命中前缀缓存
                k, v = k_cache, v_cache  # 直接用缓存里的 K/V 参与计算
            o = flash_attn_varlen_func(q, k, v,  # 调用变长 FlashAttention
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,  # query 的最大长度和累计长度
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,  # key 的最大长度和累计长度
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)  # 缩放系数、因果掩码、块表
        else:    # decode 阶段
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,  # 用带 KV cache 的 FlashAttention
                                        cache_seqlens=context.context_lens, block_table=context.block_tables,  # 各序列缓存长度和块表
                                        softmax_scale=self.scale, causal=True)  # 缩放系数、因果掩码
        return o  # 返回注意力输出
