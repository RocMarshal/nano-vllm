"""attention.py：注意力机制，包含把 K/V 写入缓存的实现，以及 FlashAttention（CUDA）与 PyTorch SDPA（MPS/CPU）两条计算路径。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
import torch.nn.functional as F  # 函数式接口（提供 scaled_dot_product_attention）
from nanovllm.utils.context import get_context  # 全局上下文
from nanovllm.utils.device import is_cuda  # 设备判断

try:  # Triton 只在 Linux/CUDA 环境安装，macOS 上导入失败属正常，这里做可选导入
    import triton  # Triton：用于写高性能 GPU 内核
    import triton.language as tl  # Triton 的编程语言接口
    _HAS_TRITON = True
except ImportError:  # macOS 等没有 triton 的环境
    _HAS_TRITON = False

try:  # flash-attn 同样只有 CUDA 版本，macOS 上可能没有
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache  # FlashAttention 的高效注意力函数
    _HAS_FLASH_ATTN = True
except ImportError:  # 没有 flash-attn 时走 PyTorch 原生实现
    _HAS_FLASH_ATTN = False

_USE_FLASH = is_cuda() and _HAS_TRITON and _HAS_FLASH_ATTN  # 三者齐备才走原来的 CUDA 快速路径


if _HAS_TRITON:  # 只有在有 triton 时才定义内核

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


def _store_kvcache_triton(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """CUDA 原版：调用上面的 Triton 内核把 K/V 写入缓存。"""
    N, num_heads, head_dim = key.shape  # 解析 key 的形状：样本数、头数、头维度
    D = num_heads * head_dim  # 每个样本要写的总维度（头数 × 头维度）
    assert key.stride(-1) == 1 and value.stride(-1) == 1  # 校验最后一维连续（内存布局要求）
    assert key.stride(1) == head_dim and value.stride(1) == head_dim  # 校验头维度步长正确
    assert k_cache.stride(1) == D and v_cache.stride(1) == D  # 校验缓存布局正确
    assert slot_mapping.numel() == N  # 槽位数必须等于样本数
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)  # 启动 N 个线程块执行内核


def _store_kvcache_torch(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """PyTorch 版 KV 写入（MPS/CPU）：把 cache 按槽位展平，再按 slot_mapping 把每个 token 的 K/V 写进对应槽位。"""
    num_kv_heads, head_dim = k_cache.shape[-2], k_cache.shape[-1]  # 每个槽位里的 KV 头数与头维度
    num_slots = k_cache.numel() // (num_kv_heads * head_dim)  # 总槽位数 = 物理块数 × 块大小
    k_flat = k_cache.view(num_slots, num_kv_heads, head_dim)  # 展平后的 K 缓存视图（与 k_cache 共享内存）
    v_flat = v_cache.view(num_slots, num_kv_heads, head_dim)  # 展平后的 V 缓存视图（与 v_cache 共享内存）
    valid = slot_mapping != -1  # 槽位为 -1 表示该 token 无需写入
    slots = slot_mapping[valid].long()  # 取出有效槽位并转成 int64 索引
    k_flat[slots] = key[valid]  # 把有效 token 的 K 散射写入对应槽位
    v_flat[slots] = value[valid]  # 把有效 token 的 V 散射写入对应槽位


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """把当前一批 key/value 按槽位映射写入 KV cache（CUDA 走 Triton 内核，MPS/CPU 走 PyTorch 索引赋值）。"""
    if _USE_FLASH:  # CUDA 快速路径
        _store_kvcache_triton(key, value, k_cache, v_cache, slot_mapping)
    else:  # 通用回退路径
        _store_kvcache_torch(key, value, k_cache, v_cache, slot_mapping)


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

    def _repeat_kv(self, x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """GQA：把 KV 头按组复制 n_rep 份，对齐 query 头数。x 形状 (1, num_kv_heads, L, D)。"""
        if n_rep == 1:  # 普通 MHA，不需要复制
            return x
        return x.repeat_interleave(n_rep, dim=1)  # 每个 KV 头连续重复 n_rep 次（第 h 个 query 头用第 h//n_rep 个 KV 头）

    def _gather_kv(self, block_table_row: torch.Tensor, seqlen: int, k_cache: torch.Tensor, v_cache: torch.Tensor):
        """按物理块表从 paged 缓存里拼出该序列前 seqlen 个 token 的 K/V，形状 (seqlen, num_kv_heads, head_dim)。"""
        block_size = k_cache.shape[1]  # 每块能装多少 token
        num_blocks = (seqlen + block_size - 1) // block_size  # 需要读取的物理块数（向上取整）
        block_ids = block_table_row[:num_blocks].long()  # 该序列前 num_blocks 个物理块编号
        num_kv_heads, head_dim = k_cache.shape[-2], k_cache.shape[-1]  # KV 头数和头维度
        k = k_cache[block_ids].reshape(-1, num_kv_heads, head_dim)[:seqlen]  # 按块取 K 再拼成长度 seqlen 的序列
        v = v_cache[block_ids].reshape(-1, num_kv_heads, head_dim)[:seqlen]  # 按块取 V 再拼成长度 seqlen 的序列
        return k, v

    def _forward_flash(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, context):
        """CUDA 原版：直接调用 FlashAttention（支持变长与前缀缓存 block_table）。"""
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

    def _prefill_torch(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, context):
        """PyTorch SDPA 版 prefill：按 cu_seqlens 逐条序列切出 q/k/v 分别计算注意力。"""
        cu_q = context.cu_seqlens_q.tolist()  # 各序列 query 的累计长度（转成 Python 列表方便切片）
        cu_k = context.cu_seqlens_k.tolist()  # 各序列 key 的累计长度
        n_rep = q.shape[1] // k.shape[1]  # GQA 复制倍数 = query 头数 / KV 头数
        outputs = []  # 收集每条序列的注意力输出
        for i in range(len(cu_q) - 1):  # 逐条序列处理（本批有多少条就循环多少次）
            q_start, q_end = cu_q[i], cu_q[i + 1]  # 第 i 条序列的 query 区间
            k_start, k_end = cu_k[i], cu_k[i + 1]  # 第 i 条序列的 key 区间
            q_i = q[q_start:q_end].transpose(0, 1).unsqueeze(0)  # (1, H, Lq, D)
            if context.block_tables is not None:  # 命中前缀缓存或分块 prefill：K/V 要从物理块表拼出来
                k_i, v_i = self._gather_kv(context.block_tables[i], k_end, k_cache, v_cache)  # 从 cache 聚合历史 K/V
            else:  # 首次 prefill：直接用本步算出的 K/V
                k_i, v_i = k[k_start:k_end], v[k_start:k_end]
            k_i = self._repeat_kv(k_i.transpose(0, 1).unsqueeze(0), n_rep)  # (1, H, Lk, D)
            v_i = self._repeat_kv(v_i.transpose(0, 1).unsqueeze(0), n_rep)  # (1, H, Lk, D)
            lq, lk = q_end - q_start, k_end - k_start  # 本条序列的 query 与 key 长度
            if lq == lk:  # 从第 0 个 token 开始算，标准因果掩码（下三角）
                o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True, scale=self.scale)
            else:  # 有已缓存前缀：query 绝对位置从 lk-lq 开始，需要按偏移生成因果掩码
                mask = torch.tril(torch.ones(lq, lk, dtype=torch.bool, device=q.device), diagonal=lk - lq)  # 行 j 只attend到列 lk-lq+j
                o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, attn_mask=mask, scale=self.scale)
            outputs.append(o_i.squeeze(0).transpose(0, 1))  # 变回 (Lq, H, D)
        return torch.cat(outputs, dim=0)  # 拼回 (total_q, H, D)，与 flash_attn_varlen_func 输出形状一致

    def _decode_torch(self, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, context):
        """PyTorch SDPA 版 decode：每条序列从 paged 缓存取历史 K/V，与当前 1 个 query token 做注意力。"""
        context_lens = context.context_lens.tolist()  # 每条序列的上下文长度（含本步新 token）
        n_rep = q.shape[1] // k_cache.shape[-2]  # GQA 复制倍数
        outputs = []  # 收集每条序列的输出
        for i in range(q.shape[0]):  # 逐条序列处理
            seqlen = context_lens[i]  # 第 i 条序列要读取的 K/V 总长度
            k_i, v_i = self._gather_kv(context.block_tables[i], seqlen, k_cache, v_cache)  # 按块表聚合历史 K/V
            k_i = self._repeat_kv(k_i.transpose(0, 1).unsqueeze(0), n_rep)  # (1, H, seqlen, D)
            v_i = self._repeat_kv(v_i.transpose(0, 1).unsqueeze(0), n_rep)  # (1, H, seqlen, D)
            q_i = q[i].unsqueeze(0).unsqueeze(2)  # 当前 token 的 query：(1, H, 1, D)
            o_i = F.scaled_dot_product_attention(q_i, k_i, v_i, scale=self.scale)  # (1, H, 1, D)，单 query 无需 causal 掩码
            outputs.append(o_i.transpose(1, 2))  # 整理成 (1, 1, H, D) 便于拼接
        return torch.cat(outputs, dim=0)  # (batch, 1, H, D)，与 flash_attn_with_kvcache 输出形状一致

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):  # 前向计算
        context = get_context()  # 取全局上下文
        k_cache, v_cache = self.k_cache, self.v_cache  # 取本层的 K/V 缓存
        if k_cache.numel() and v_cache.numel():  # 如果缓存非空（已分配）
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)  # 把当前 K/V 写入缓存
        if _USE_FLASH:  # CUDA + Triton + FlashAttention 齐备时走原路径
            return self._forward_flash(q, k, v, k_cache, v_cache, context)
        if context.is_prefill:  # MPS / CPU 的 prefill 路径
            return self._prefill_torch(q, k, v, k_cache, v_cache, context)
        return self._decode_torch(q, k_cache, v_cache, context)  # MPS / CPU 的 decode 路径
