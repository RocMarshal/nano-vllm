"""sampler.py：定义采样器，把模型输出的 logits 变成具体的 token。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类


class Sampler(nn.Module):

    @torch.compile  # 编译加速
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):  # 输入 logits 和每条的采样温度
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))  # 用温度缩放 logits（温度越高分布越平滑）
        probs = torch.softmax(logits, dim=-1)  # softmax 转成概率分布
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)  # 用 Gumbel-max 技巧做采样，取概率最大的 token
        return sample_tokens  # 返回采样出的 token id
