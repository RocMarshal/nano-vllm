"""linear.py：实现各种支持张量并行（TP）的线性层。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
import torch.nn.functional as F  # 函数式接口（提供 linear 等）
import torch.distributed as dist  # 分布式通信


def divide(numerator, denominator):  # 整除，并要求能整除（用于均匀切分）
    assert numerator % denominator == 0  # 必须整除，否则报错
    return numerator // denominator  # 返回整除结果


class LinearBase(nn.Module):  # 所有并行线性层的基类

    def __init__(
        self,
        input_size: int,  # 输入维度
        output_size: int,  # 输出维度
        bias: bool = False,  # 是否使用偏置
        tp_dim: int | None = None,  # 沿哪个维度做张量并行切分（0=输出维，1=输入维）
    ):
        super().__init__()
        self.tp_dim = tp_dim  # 保存切分维度
        self.tp_rank = dist.get_rank()  # 当前卡编号
        self.tp_size = dist.get_world_size()  # 总卡数
        self.weight = nn.Parameter(torch.empty(output_size, input_size))  # 权重矩阵
        self.weight.weight_loader = self.weight_loader  # 挂自定义加载函数
        if bias:  # 需要偏置
            self.bias = nn.Parameter(torch.empty(output_size))  # 创建偏置
            self.bias.weight_loader = self.weight_loader  # 也挂加载函数
        else:  # 不需要偏置
            self.register_parameter("bias", None)  # 显式登记 bias 为 None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向（基类不实现，由子类覆盖）
        raise NotImplementedError


class ReplicatedLinear(LinearBase):  # 复制型线性层：每张卡都存完整权重（不切分）

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)  # 不传 tp_dim，即不切分

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 每张卡加载完整权重
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 普通线性变换
        return F.linear(x, self.weight, self.bias)


class ColumnParallelLinear(LinearBase):  # 列并行：沿输出维度切分权重，每卡算一部分输出

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()  # 总卡数
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)  # 输出维度除以卡数，沿第 0 维切分

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 加载本卡对应的输出段
        param_data = param.data  # 目标参数
        shard_size = param_data.size(self.tp_dim)  # 本卡要存的输出维度大小
        start_idx = self.tp_rank * shard_size  # 起始下标
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 截取本卡的一段
        param_data.copy_(loaded_weight)  # 拷贝

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 线性变换（每卡只算自己那部分输出）
        return F.linear(x, self.weight, self.bias)


class MergedColumnParallelLinear(ColumnParallelLinear):  # 合并的列并行：把多个线性层（如 gate+up）拼在一起切分

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],  # 各子层的输出维度列表
        bias: bool = False,
    ):
        self.output_sizes = output_sizes  # 保存各子层输出维度
        super().__init__(input_size, sum(output_sizes), bias)  # 总输出维度 = 各子层之和

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):  # 按子层编号加载
        param_data = param.data  # 目标参数
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size  # 该子层在本卡权重里的起始偏移
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size  # 该子层本卡要存的大小
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)  # 定位到本卡对应位置
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 把完整权重切成 tp 份，取本卡那份
        param_data.copy_(loaded_weight)  # 拷贝


class QKVParallelLinear(ColumnParallelLinear):  # QKV 并行：把 Q、K、V 三个投影合并成一个矩阵再切分

    def __init__(
        self,
        hidden_size: int,  # 输入隐藏维度
        head_size: int,  # 每个头的维度
        total_num_heads: int,  # 总 query 头数
        total_num_kv_heads: int | None = None,  # 总 KV 头数（GQA 时少于 query 头数）
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()  # 总卡数
        total_num_kv_heads = total_num_kv_heads or total_num_heads  # 没传 KV 头数则默认等于 query 头数
        self.head_size = head_size  # 保存头维度
        self.num_heads = divide(total_num_heads, tp_size)  # 本卡的 query 头数
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)  # 本卡的 KV 头数
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size  # 输出维度 = (Q + K + V) 的头数 × 头维度
        super().__init__(hidden_size, output_size, bias)  # 调用父类初始化

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):  # 按 "q"/"k"/"v" 加载
        param_data = param.data  # 目标参数
        assert loaded_shard_id in ["q", "k", "v"]  # 分片 id 必须是 q/k/v 之一
        if loaded_shard_id == "q":  # Q 部分
            shard_size = self.num_heads * self.head_size  # Q 的大小
            shard_offset = 0  # Q 排在最前面，偏移 0
        elif loaded_shard_id == "k":  # K 部分
            shard_size = self.num_kv_heads * self.head_size  # K 的大小
            shard_offset = self.num_heads * self.head_size  # K 排在 Q 之后
        else:  # V 部分
            shard_size = self.num_kv_heads * self.head_size  # V 的大小
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size  # V 排在 K 之后
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)  # 定位到本卡对应位置
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]  # 切 tp 份取本卡那份
        param_data.copy_(loaded_weight)  # 拷贝


class RowParallelLinear(LinearBase):  # 行并行：沿输入维度切分，各卡算完再做 all-reduce 求和

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()  # 总卡数
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)  # 输入维度除以卡数，沿第 1 维切分

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):  # 加载本卡对应的输入段
        param_data = param.data  # 目标参数
        if param_data.ndim == 1:  # 如果是一维（偏置）
            param_data.copy_(loaded_weight)  # 直接拷贝
            return
        shard_size = param_data.size(self.tp_dim)  # 本卡要存的输入维度大小
        start_idx = self.tp_rank * shard_size  # 起始下标
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)  # 截取本卡一段
        param_data.copy_(loaded_weight)  # 拷贝

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 线性变换后做 all-reduce 求和
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)  # 只有主卡加偏置
        if self.tp_size > 1:  # 多卡时
            dist.all_reduce(y)  # 各卡结果相加，得到完整结果
        return y  # 返回结果
