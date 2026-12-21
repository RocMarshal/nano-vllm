"""activation.py：定义激活函数层（这里用 SiLU 门控结构，常见于 LLaMA/Qwen 系列）。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
import torch.nn.functional as F  # 函数式接口（提供 silu 等激活函数）
from nanovllm.utils.device import maybe_compile  # 按设备决定是否启用 torch.compile


class SiluAndMul(nn.Module):  # “SiLU 后相乘”的门控激活层

    @maybe_compile  # CUDA 上用 torch.compile 编译加速，MPS/CPU 上直接运行
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向计算
        x, y = x.chunk(2, -1)  # 把输入沿最后一维切成两半：x 和 y
        return F.silu(x) * y  # 对前半做 SiLU 激活，再与后半逐元素相乘
