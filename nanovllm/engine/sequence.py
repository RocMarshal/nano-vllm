"""sequence.py：定义“序列”相关结构，一条序列就代表一个正在被处理的请求。"""
from copy import copy  # 浅拷贝，用来复制传入的 token 列表
from enum import Enum, auto  # 用枚举来定义状态
from itertools import count  # 用计数器给每条序列分配唯一的自增编号

from nanovllm.sampling_params import SamplingParams  # 引入采样参数类


class SequenceStatus(Enum):  # 序列的三种状态
    WAITING = auto()  # 等待中：还没开始（或被打断）处理
    RUNNING = auto()  # 运行中：正在被调度/生成
    FINISHED = auto()  # 已完成：生成结束


class Sequence:
    block_size = 256  # 每个 KV cache 块默认容纳 256 个 token（之后会被实际配置覆盖）
    counter = count()  # 全局自增计数器，用于生成递增的 seq_id

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)  # 从计数器取下一个编号，作为本序列唯一 id
        self.status = SequenceStatus.WAITING  # 初始状态为“等待中”
        self.token_ids = copy(token_ids)  # 拷贝一份输入的 token 列表（避免外部改动影响内部）
        self.last_token = token_ids[-1]  # 记录最后一个 token（decode 阶段每次只喂这最后一个）
        self.num_tokens = len(self.token_ids)  # 当前序列的总 token 数
        self.num_prompt_tokens = len(token_ids)  # 输入提示词（prompt）的 token 数，生成过程中保持不变
        self.num_cached_tokens = 0  # 已经写入 KV cache 的 token 数
        self.num_scheduled_tokens = 0  # 本轮调度中计划处理（写入 KV cache）的 token 数
        self.is_prefill = True  # 是否处于 prefill 阶段（一开始是 True）
        self.block_table = []  # KV cache 块表：记录本序列占用了哪些块
        self.temperature = sampling_params.temperature  # 从采样参数取出温度
        self.max_tokens = sampling_params.max_tokens  # 从采样参数取出最大生成数
        self.ignore_eos = sampling_params.ignore_eos  # 从采样参数取出是否忽略结束符

    def __len__(self):  # 让 len(seq) 返回序列总 token 数
        return self.num_tokens

    def __getitem__(self, key):  # 让 seq[i] 能直接取到第 i 个 token
        return self.token_ids[key]

    @property
    def is_finished(self):  # 判断序列是否已完成
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):  # 已生成的（不含 prompt 的）token 数量
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):  # 返回 prompt 部分的 token
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):  # 返回生成部分的 token
        return self.token_ids[self.num_prompt_tokens:]

    @property
    def num_blocks(self):  # 当前 token 总数量需要多少个 KV cache 块（向上取整）
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):  # 最后一个块里实际装了多少个 token（可能不满一块）
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):  # 取出第 i 个块对应的 token 切片
        assert 0 <= i < self.num_blocks  # 校验块索引合法
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):  # 追加一个新生成的 token
        self.token_ids.append(token_id)  # 加到 token 列表末尾
        self.last_token = token_id  # 更新“最后一个 token”
        self.num_tokens += 1  # 总数加一

    def __getstate__(self):  # 序列化（用于多进程间传输）时，只挑必要的字段，减少开销
        last_state = self.last_token if not self.is_prefill else self.token_ids  # prefill 传整段 token，decode 只传最后一个 token
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):  # 反序列化：根据 __getstate__ 打包的字段还原对象
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):  # 如果是列表，说明是 prefill 阶段的完整 token
            self.token_ids = last_state  # 还原完整 token 列表
            self.last_token = self.token_ids[-1]  # 最后一个 token 也还原
        else:  # 否则是 decode 阶段，只拿到最后一个 token
            self.token_ids = []  # token 列表暂时清空（decode 阶段本地只需知道最后一个）
            self.last_token = last_state  # 还原最后一个 token
