"""embed_head.py：词嵌入层（把 token 转成向量）和输出头（把向量转成词表 logits），都支持张量并行。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
import torch.nn.functional as F  # 函数式接口（embedding、linear 等）
import torch.distributed as dist  # 分布式通信

from nanovllm.utils.context import get_context  # 全局上下文


class VocabParallelEmbedding(nn.Module):
    """词嵌入层：把词表按张量并行卡数切成若干段，每张卡只存一部分词向量。"""

    def __init__(
        self,
        num_embeddings: int,  # 词表大小（一共有多少个词）
        embedding_dim: int,  # 每个词的向量维度
    ):
        super().__init__()
        self.tp_rank = dist.get_rank()  # 当前卡编号
        self.tp_size = dist.get_world_size()  # 总卡数
        assert num_embeddings % self.tp_size == 0  # 词表大小必须能被卡数整除
        self.num_embeddings = num_embeddings  # 保存总词表大小
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size  # 每张卡分到的词数
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank  # 本卡负责的词起始下标
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition  # 本卡负责的词结束下标
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))  # 本卡的词向量表
        self.weight.weight_loader = self.weight_loader  # 挂上自定义权重加载函数

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 加载本卡对应的那一段词向量
        param_data = param.data  # 目标参数
        shard_size = param_data.size(0)  # 本卡要存的词数
        start_idx = self.tp_rank * shard_size  # 在完整词表里的起始下标
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)  # 截取属于本卡的一段
        param_data.copy_(loaded_weight)  # 拷贝进去

    def forward(self, x: torch.Tensor):  # 前向：把 token id 转成向量
        if self.tp_size > 1:  # 多卡时
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)  # 找出落在本卡范围内的 token
            x = mask * (x - self.vocab_start_idx)  # 把 token id 减去本卡起始下标（不在本卡的置 0）
        y = F.embedding(x, self.weight)  # 查表得到词向量
        if self.tp_size > 1:  # 多卡时
            y = mask.unsqueeze(1) * y  # 把不属于本卡的 token 结果置 0
            dist.all_reduce(y)  # 所有卡求和（每张卡只贡献自己那部分），得到完整结果
        return y  # 返回词向量


class ParallelLMHead(VocabParallelEmbedding):
    """输出头：把隐藏向量映射回词表 logits，同样按词表切分到各卡。"""

    def __init__(
        self,
        num_embeddings: int,  # 词表大小
        embedding_dim: int,  # 隐藏维度
        bias: bool = False,  # 是否使用偏置（这里不允许）
    ):
        assert not bias  # 强制无偏置
        super().__init__(num_embeddings, embedding_dim)  # 复用父类初始化

    def forward(self, x: torch.Tensor):  # 前向：向量 -> logits
        context = get_context()  # 取全局上下文
        if context.is_prefill:  # prefill 阶段
            last_indices = context.cu_seqlens_q[1:] - 1  # 每个序列最后一个 token 的下标（只需要预测下一个 token）
            x = x[last_indices].contiguous()  # 只取每个序列的最后一个位置的向量
        logits = F.linear(x, self.weight)  # 线性变换得到本卡负责的那部分 logits
        if self.tp_size > 1:  # 多卡时
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None  # 主卡准备收集各卡结果的容器
            dist.gather(logits, all_logits, 0)  # 各卡把结果汇总到主卡
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None  # 主卡把各卡结果沿词表维度拼接成完整 logits
        return logits  # 返回 logits（非主卡返回 None）
