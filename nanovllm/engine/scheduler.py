"""scheduler.py：调度器，决定每一轮要处理哪些序列、进入 prefill 还是 decode。"""
from collections import deque  # 双端队列，用于维护等待/运行队列

from nanovllm.config import Config  # 引入配置类
from nanovllm.engine.sequence import Sequence, SequenceStatus  # 引入序列类和状态枚举
from nanovllm.engine.block_manager import BlockManager  # 引入块管理器


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs  # 每批最多处理多少个序列
        self.max_num_batched_tokens = config.max_num_batched_tokens  # 每批最多处理多少 token
        self.eos = config.end_of_sign  # 结束符 token id
        self.block_size = config.kvcache_block_size  # KV cache 块大小
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size, config.enable_prefix_caching)  # 创建块管理器（带前缀缓存开关）
        self.waiting: deque[Sequence] = deque()  # 等待队列（还没开始或被打断的序列）
        self.running: deque[Sequence] = deque()  # 运行队列（正在生成中的序列）

    def is_finished(self):  # 判断所有请求是否都已完成
        return not self.waiting and not self.running  # 等待和运行队列都空才算全部完成

    def add(self, seq: Sequence):  # 添加一个新请求到等待队列
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:  # 调度一轮，返回（选中的序列列表，是否 prefill）
        scheduled_seqs = []  # 本轮选中的序列
        num_batched_tokens = 0  # 本轮已累计的 token 数

        # prefill 阶段：从等待队列挑序列，一次性把它们的 prompt 喂给模型
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:  # 有等待序列且批内序列数未达上限
            seq = self.waiting[0]  # 取等待队列头部（不弹出，先看看能不能调度）
            remaining = self.max_num_batched_tokens - num_batched_tokens  # 本批还剩下多少 token 额度
            if remaining == 0:  # 额度用完
                break  # 停止
            if not seq.block_table:  # 如果该序列还没分配块（首次处理）
                num_cached_blocks = self.block_manager.can_allocate(seq)  # 检查能否分配、能复用几个块
                if num_cached_blocks == -1:  # 无法分配（显存不足）
                    break  # 停止
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size  # 需要真正处理的新 token 数
            else:  # 该序列已有块（被打断后重新 prefill 的情况）
                num_tokens = seq.num_tokens - seq.num_cached_tokens  # 还需处理的 token 数
            if remaining < num_tokens and scheduled_seqs:  # 额度不够且本批已排了其它序列：只允许第一个序列做“分块 prefill”
                break  # 停止，等下一轮再处理
            if not seq.block_table:  # 首次处理才需要分配块
                self.block_manager.allocate(seq, num_cached_blocks)  # 分配块
            seq.num_scheduled_tokens = min(num_tokens, remaining)  # 本轮实际处理的 token 数（受额度限制）
            num_batched_tokens += seq.num_scheduled_tokens  # 累计已处理 token 数
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:  # 若 prompt 全部处理完
                seq.status = SequenceStatus.RUNNING  # 状态改为“运行中”
                self.waiting.popleft()  # 从等待队列弹出
                self.running.append(seq)  # 加入运行队列
            scheduled_seqs.append(seq)  # 加入本轮调度结果

        if scheduled_seqs:  # 如果有 prefill 序列
            return scheduled_seqs, True  # 返回，标记为 prefill 阶段

        # decode 阶段：从运行队列逐个挑序列，每轮各生成 1 个 token
        while self.running and len(scheduled_seqs) < self.max_num_seqs:  # 有运行序列且批内序列数未达上限
            seq = self.running.popleft()  # 从运行队列头部取出一个序列
            while not self.block_manager.can_append(seq):  # 如果该序列需要新块但没空闲块
                if self.running:  # 若运行队列里还有别的序列
                    self.preempt(self.running.pop())  # 抢占（踢掉）运行队列里最后一个序列，腾出空间
                else:  # 若只剩当前这一个序列
                    self.preempt(seq)  # 只能抢占当前序列自己
                    break  # 跳出循环
            else:  # 能正常追加块
                seq.num_scheduled_tokens = 1  # decode 阶段每次只生成 1 个 token
                seq.is_prefill = False  # 标记为 decode
                self.block_manager.may_append(seq)  # 若需要则追加块
                scheduled_seqs.append(seq)  # 加入本轮调度结果
        assert scheduled_seqs  # decode 阶段至少要有序列可调度
        self.running.extendleft(reversed(scheduled_seqs))  # 把本轮序列按反序放回运行队列头部（保持循环顺序）
        return scheduled_seqs, False  # 返回，标记为 decode 阶段

    def preempt(self, seq: Sequence):  # 抢占：把一个运行中的序列退回等待队列，并释放它的显存
        seq.status = SequenceStatus.WAITING  # 状态改回“等待中”
        seq.is_prefill = True  # 标记为需要重新 prefill
        self.block_manager.deallocate(seq)  # 释放它占用的块
        self.waiting.appendleft(seq)  # 放回等待队列头部（优先处理）

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):  # 每轮模型计算完成后的收尾
        for seq, token_id in zip(seqs, token_ids):  # 把每个序列和它新生成的 token 对应起来
            self.block_manager.hash_blocks(seq)  # 给新写入的块登记哈希（用于前缀缓存）
            seq.num_cached_tokens += seq.num_scheduled_tokens  # 累计已缓存 token 数
            seq.num_scheduled_tokens = 0  # 本轮调度计数清零
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:  # 若是 prefill 且 prompt 还没处理完（分块 prefill）
                continue  # 不生成 token，直接跳过
            seq.append_token(token_id)  # 把新 token 追加到序列
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:  # 遇到结束符，或达到最大长度
                seq.status = SequenceStatus.FINISHED  # 标记为完成
                self.block_manager.deallocate(seq)  # 释放块
                self.running.remove(seq)  # 从运行队列移除
