"""context.py：用全局变量传递“当前这批输入”的元信息，避免在深层模型里层层传参。"""
from dataclasses import dataclass  # 用数据类定义字段
import torch  # 导入 PyTorch


@dataclass(slots=True)  # 数据类，自动生成初始化方法
class Context:
    is_prefill: bool = False  # 当前是“预填充（prefill）”阶段还是“逐字生成（decode）”阶段
    cu_seqlens_q: torch.Tensor | None = None  # 每个序列 query 的累计长度（用于变长注意力）
    cu_seqlens_k: torch.Tensor | None = None  # 每个序列 key 的累计长度
    max_seqlen_q: int = 0  # 本批中 query 的最大序列长度
    max_seqlen_k: int = 0  # 本批中 key 的最大序列长度
    slot_mapping: torch.Tensor | None = None  # 每个 token 要写入 KV cache 的“槽位”编号
    context_lens: torch.Tensor | None = None  # decode 阶段每个序列已生成的上下文长度
    block_tables: torch.Tensor | None = None  # 每个序列对应的 KV cache 块表（块编号列表）

_CONTEXT = Context()  # 全局唯一的上下文对象，初始为空

def get_context():  # 获取当前全局上下文
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT  # 声明要修改的是全局变量
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)  # 用新参数替换全局上下文

def reset_context():  # 把上下文重置为默认空状态
    global _CONTEXT  # 声明要修改的是全局变量
    _CONTEXT = Context()  # 替换成一个全新的默认 Context
