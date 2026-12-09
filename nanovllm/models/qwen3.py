"""qwen3.py：用各基础层拼装出完整的 Qwen3 模型结构。"""
import torch  # PyTorch
from torch import nn  # 神经网络基类
import torch.distributed as dist  # 分布式通信
from transformers import Qwen3Config  # Qwen3 的官方配置类

from nanovllm.layers.activation import SiluAndMul  # 门控激活层
from nanovllm.layers.attention import Attention  # 注意力层
from nanovllm.layers.layernorm import RMSNorm  # RMS 归一化层
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear  # 各种并行线性层
from nanovllm.layers.rotary_embedding import get_rope  # 旋转位置编码
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead  # 词嵌入与输出头


class Qwen3Attention(nn.Module):  # Qwen3 的注意力模块（QKV 投影 + RoPE + 注意力 + 输出投影）

    def __init__(
        self,
        hidden_size: int,  # 隐藏维度
        num_heads: int,  # query 头数
        num_kv_heads: int,  # KV 头数
        max_position: int = 4096 * 32,  # 最大位置
        head_dim: int | None = None,  # 每个头的维度（默认由 hidden_size/heads 算出）
        rms_norm_eps: float = 1e-06,  # RMSNorm 的小常数
        qkv_bias: bool = False,  # QKV 投影是否用偏置
        rope_theta: float = 10000,  # RoPE 频率基数
        rope_scaling: dict | None = None,  # RoPE 缩放配置
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()  # 总卡数
        self.total_num_heads = num_heads  # 总 query 头数
        assert self.total_num_heads % tp_size == 0  # 头数必须能被卡数整除
        self.num_heads = self.total_num_heads // tp_size  # 本卡 query 头数
        self.total_num_kv_heads = num_kv_heads  # 总 KV 头数
        assert self.total_num_kv_heads % tp_size == 0  # KV 头数必须能被卡数整除
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # 本卡 KV 头数
        self.head_dim = head_dim or hidden_size // self.total_num_heads  # 头维度
        self.q_size = self.num_heads * self.head_dim  # Q 部分的维度
        self.kv_size = self.num_kv_heads * self.head_dim  # K/V 各自的维度
        self.scaling = self.head_dim ** -0.5  # 注意力缩放系数 = 1/sqrt(head_dim)
        self.qkv_bias = qkv_bias  # 保存是否用偏置

        self.qkv_proj = QKVParallelLinear(  # 创建 QKV 合并投影层
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(  # 创建输出投影层（行并行）
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):  # 如果给了 RoPE 缩放配置
            rope_theta = rope_scaling.get("rope_theta", rope_theta)  # 从中读取 rope_theta（覆盖默认值）
        self.rotary_emb = get_rope(  # 创建旋转位置编码（带缓存复用）
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(  # 创建注意力层
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:  # 无偏置时（Qwen3 用 QK-Norm 代替偏置）
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)  # Q 的 RMSNorm
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)  # K 的 RMSNorm

    def forward(
        self,
        positions: torch.Tensor,  # token 位置
        hidden_states: torch.Tensor,  # 输入隐藏状态
    ) -> torch.Tensor:  # 返回注意力输出
        qkv = self.qkv_proj(hidden_states)  # 一次线性变换得到 Q、K、V 拼接
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)  # 按维度拆成 Q、K、V 三份
        q = q.view(-1, self.num_heads, self.head_dim)  # 把 Q 整理成 (token数, 头数, 头维度)
        k = k.view(-1, self.num_kv_heads, self.head_dim)  # K 同理
        v = v.view(-1, self.num_kv_heads, self.head_dim)  # V 同理
        if not self.qkv_bias:  # 无偏置时
            q = self.q_norm(q)  # 对 Q 做归一化
            k = self.k_norm(k)  # 对 K 做归一化
        q, k = self.rotary_emb(positions, q, k)  # 对 Q、K 施加旋转位置编码
        o = self.attn(q, k, v)  # 计算注意力
        output = self.o_proj(o.flatten(1, -1))  # 把输出展平后做线性投影
        return output  # 返回结果


class Qwen3MLP(nn.Module):  # Qwen3 的前馈网络（MLP）：gate/up 投影 + 激活 + down 投影

    def __init__(
        self,
        hidden_size: int,  # 隐藏维度
        intermediate_size: int,  # 中间层维度（通常是 hidden 的若干倍）
        hidden_act: str,  # 激活函数名
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(  # gate 和 up 合并的列并行投影
            hidden_size,
            [intermediate_size] * 2,  # 两个子层，维度相同
            bias=False,
        )
        self.down_proj = RowParallelLinear(  # down 投影（行并行）
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"  # 这里只支持 silu 激活
        self.act_fn = SiluAndMul()  # 门控激活（silu(gate) * up）

    def forward(self, x):  # 前向
        gate_up = self.gate_up_proj(x)  # 一次投影得到 gate 和 up 拼接
        x = self.act_fn(gate_up)  # 门控激活
        x = self.down_proj(x)  # down 投影回原维度
        return x  # 返回结果


class Qwen3DecoderLayer(nn.Module):  # Qwen3 的一层解码器（注意力 + MLP + 残差连接）

    def __init__(
        self,
        config: Qwen3Config,  # 模型配置
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(  # 创建注意力子模块
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),  # 用 getattr 兼容不同版本配置
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(  # 创建 MLP 子模块
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 注意力前的归一化
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # MLP 前的归一化

    def forward(
        self,
        positions: torch.Tensor,  # token 位置
        hidden_states: torch.Tensor,  # 输入隐藏状态
        residual: torch.Tensor | None,  # 残差（上一层的输入）
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回（新隐藏状态，新残差）
        if residual is None:  # 第一层：残差尚未建立
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states  # 归一化，并把原值作为残差
        else:  # 后续层
            hidden_states, residual = self.input_layernorm(hidden_states, residual)  # 加残差 + 归一化
        hidden_states = self.self_attn(positions, hidden_states)  # 注意力计算
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)  # 注意力后加残差 + 归一化
        hidden_states = self.mlp(hidden_states)  # MLP 计算
        return hidden_states, residual  # 返回隐藏状态和残差


class Qwen3Model(nn.Module):  # Qwen3 的骨干：词嵌入 + 多层解码器 + 最终归一化

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)  # 词嵌入层
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])  # 堆叠 num_hidden_layers 层解码器
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # 最终归一化层

    def forward(
        self,
        input_ids: torch.Tensor,  # 输入 token id
        positions: torch.Tensor,  # 位置
    ) -> torch.Tensor:  # 返回最后的隐藏状态
        hidden_states = self.embed_tokens(input_ids)  # token 转成词向量
        residual = None  # 初始残差为空
        for layer in self.layers:  # 逐层前向传播
            hidden_states, residual = layer(positions, hidden_states, residual)  # 传入位置、隐藏状态、残差
        hidden_states, _ = self.norm(hidden_states, residual)  # 最后做一次归一化
        return hidden_states  # 返回结果


class Qwen3ForCausalLM(nn.Module):  # 完整的因果语言模型：骨干 + 输出头
    packed_modules_mapping = {  # “打包模块”映射：把分开保存的 q/k/v、gate/up 权重合并到真实参数
        "q_proj": ("qkv_proj", "q"),  # 权重里的 q_proj 对应参数的 qkv_proj 的 "q" 段
        "k_proj": ("qkv_proj", "k"),  # k_proj 对应 qkv_proj 的 "k" 段
        "v_proj": ("qkv_proj", "v"),  # v_proj 对应 qkv_proj 的 "v" 段
        "gate_proj": ("gate_up_proj", 0),  # gate_proj 对应 gate_up_proj 的第 0 个子层
        "up_proj": ("gate_up_proj", 1),  # up_proj 对应 gate_up_proj 的第 1 个子层
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)  # 创建骨干网络
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)  # 创建输出头
        if config.tie_word_embeddings:  # 如果启用“词向量与输出头共享权重”
            self.lm_head.weight.data = self.model.embed_tokens.weight.data  # 让两者共享同一份权重

    def forward(
        self,
        input_ids: torch.Tensor,  # 输入 token id
        positions: torch.Tensor,  # 位置
    ) -> torch.Tensor:  # 返回隐藏状态（不直接算 logits）
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,  # 隐藏状态
    ) -> torch.Tensor:  # 返回 logits
        return self.lm_head(hidden_states)  # 输出头把隐藏状态映射成 logits
