"""sampling_params.py：定义采样参数类，控制模型生成文本时的“随机性”和“长度”。"""
from dataclasses import dataclass  # 用数据类来简洁地定义参数结构


@dataclass(slots=True)  # @dataclass 自动生成 __init__ 等方法；slots=True 节省内存
class SamplingParams:
    temperature: float = 1.0  # 温度：越高输出越随机多样，越低越保守确定
    max_tokens: int = 64  # 最多生成多少个 token
    ignore_eos: bool = False  # 是否忽略结束符（True 时会一直生成直到 max_tokens）

    def __post_init__(self):  # 创建完成后自动调用，做校验
        assert self.temperature > 1e-10, "greedy sampling is not permitted"  # 温度必须大于 0，禁止退化成“每次都选最大概率”的贪心采样
