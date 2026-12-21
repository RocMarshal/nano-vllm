"""layernorm.py：定义 RMSNorm 归一化层（一种轻量的层归一化，广泛用于现代大模型）。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
from nanovllm.utils.device import maybe_compile  # 按设备决定是否启用 torch.compile


class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,  # 隐藏层维度
        eps: float = 1e-6,  # 防止除零的小常数
    ) -> None:
        super().__init__()
        self.eps = eps  # 保存小常数
        self.weight = nn.Parameter(torch.ones(hidden_size))  # 可学习的缩放参数，初始全为 1

    @maybe_compile  # 编译加速（仅 CUDA 生效）
    def rms_forward(
        self,
        x: torch.Tensor,  # 输入张量
    ) -> torch.Tensor:  # 只做归一化（不带残差）
        orig_dtype = x.dtype  # 记住原始数据类型
        x = x.float()  # 转成 float32 计算，保证精度
        var = x.pow(2).mean(dim=-1, keepdim=True)  # 计算均方（RMS 的分母）
        x.mul_(torch.rsqrt(var + self.eps))  # 除以均方根（即乘其倒数平方根）完成归一化
        x = x.to(orig_dtype).mul_(self.weight)  # 转回原类型，并乘上可学习缩放参数
        return x

    @maybe_compile  # 编译加速（仅 CUDA 生效）
    def add_rms_forward(
        self,
        x: torch.Tensor,  # 输入张量
        residual: torch.Tensor,  # 残差连接张量（上一个模块的输入）
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 归一化 + 残差，同时返回新的残差
        orig_dtype = x.dtype  # 记住原始数据类型
        x = x.float().add_(residual.float())  # 先把输入和残差相加
        residual = x.to(orig_dtype)  # 把相加结果存为新的残差（供下一层使用）
        var = x.pow(2).mean(dim=-1, keepdim=True)  # 计算均方
        x.mul_(torch.rsqrt(var + self.eps))  # 归一化
        x = x.to(orig_dtype).mul_(self.weight)  # 转回类型并缩放
        return x, residual  # 返回归一化结果和新的残差

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,  # 可选残差输入
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:  # 没传残差
            return self.rms_forward(x)  # 只做归一化
        else:  # 传了残差
            return self.add_rms_forward(x, residual)  # 做“加残差 + 归一化”
