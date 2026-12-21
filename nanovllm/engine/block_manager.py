"""block_manager.py：管理 KV cache 的内存块，支持前缀缓存（prefix caching）。"""
from collections import deque  # 双端队列，用于维护空闲块队列
import xxhash  # 极快的哈希库，用来给 token 序列算指纹
import numpy as np  # 数值计算库，这里用于把 token 列表转成字节

from nanovllm.engine.sequence import Sequence  # 引入序列类


class Block:
    """一个 KV cache 块，对应显存里的一段连续空间，能装 block_size 个 token 的缓存。"""

    def __init__(self, block_id):
        self.block_id = block_id  # 块的编号
        self.ref_count = 0  # 引用计数：有多少个序列正在共用这块（用于前缀缓存）
        self.hash = -1  # 该块内容的哈希指纹，-1 表示还没有有效内容
        self.token_ids = []  # 该块里存的具体 token（用于校验哈希是否一致）

    def update(self, hash: int, token_ids: list[int]):  # 更新块的内容和哈希
        self.hash = hash  # 记录新哈希
        self.token_ids = token_ids  # 记录新 token 列表

    def reset(self):  # 重置块，准备给新内容使用
        self.ref_count = 1  # 引用计数置为 1（表示被当前分配者使用）
        self.hash = -1  # 哈希清空
        self.token_ids = []  # token 清空


class BlockManager:
    """负责块的分配、回收、以及基于哈希的前缀缓存查找。"""

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True):
        self.block_size = block_size  # 每块能装的 token 数
        self.enable_prefix_caching = enable_prefix_caching  # 是否开启前缀缓存（MPS 下关闭）
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]  # 预创建所有块对象
        self.hash_to_block_id: dict[int, int] = dict()  # 哈希 -> 块编号 的映射，用于查找已缓存的前缀
        self.free_block_ids: deque[int] = deque(range(num_blocks))  # 空闲块编号队列（初始全部空闲）
        self.used_block_ids: set[int] = set()  # 已使用块编号集合

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):  # 计算 token 序列的滚动哈希
        h = xxhash.xxh64()  # 创建一个 64 位 xxhash 哈希对象
        if prefix != -1:  # 如果传入了前一块的哈希（用于“滚动”拼接）
            h.update(prefix.to_bytes(8, "little"))  # 先把前一块哈希作为前缀喂进去
        h.update(np.array(token_ids).tobytes())  # 再把当前 token 序列转成字节喂进去
        return h.intdigest()  # 返回最终哈希值（整数）

    def _allocate_block(self) -> int:  # 分配一个空闲块
        block_id = self.free_block_ids.popleft()  # 从空闲队列头部取出一个块编号
        block = self.blocks[block_id]  # 拿到对应的块对象
        assert block.ref_count == 0  # 该块必须当前无人引用
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:  # 如果该块还登记在哈希表里
            del self.hash_to_block_id[block.hash]  # 从哈希表中移除（因为它要被重新利用了）
        block.reset()  # 重置块内容
        self.used_block_ids.add(block_id)  # 标记为已使用
        return block_id  # 返回分配的块编号

    def _deallocate_block(self, block_id: int):  # 释放一个块
        assert self.blocks[block_id].ref_count == 0  # 引用计数必须已归零
        self.used_block_ids.remove(block_id)  # 从已使用集合移除
        self.free_block_ids.append(block_id)  # 加回空闲队列

    def can_allocate(self, seq: Sequence) -> int:  # 判断能否分配，并返回“可复用的缓存块数”
        if not self.enable_prefix_caching:  # 关闭前缀缓存时不做哈希查找，只检查空闲块够不够
            return 0 if len(self.free_block_ids) >= seq.num_blocks else -1  # 够就返回 0 个可复用块，不够返回 -1
        h = -1  # 滚动哈希初始为 -1
        num_cached_blocks = 0  # 可复用的（已有相同前缀的）块数
        num_new_blocks = seq.num_blocks  # 需要的总块数（后面会减去可复用的）
        for i in range(seq.num_blocks - 1):  # 只检查前 num_blocks-1 块（最后一块可能不满）
            token_ids = seq.block(i)  # 取第 i 块的 token
            h = self.compute_hash(token_ids, h)  # 计算滚动哈希
            block_id = self.hash_to_block_id.get(h, -1)  # 查哈希表里有没有相同前缀
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:  # 没命中，或内容不一致（哈希冲突）
                break  # 停止继续往前找
            num_cached_blocks += 1  # 命中一个可复用块
            if block_id in self.used_block_ids:  # 如果该块当前正被别人占用（需要“共享”）
                num_new_blocks -= 1  # 这部分不需要再新分配块
        if len(self.free_block_ids) < num_new_blocks:  # 空闲块不够用
            return -1  # 返回 -1 表示无法分配
        return num_cached_blocks  # 返回可复用块数

    def allocate(self, seq: Sequence, num_cached_blocks: int):  # 正式为序列分配块
        assert not seq.block_table  # 此时序列还不该有块表
        h = -1  # 滚动哈希初始值
        for i in range(num_cached_blocks):  # 先处理可复用的前缀块
            token_ids = seq.block(i)  # 取第 i 块 token
            h = self.compute_hash(token_ids, h)  # 计算滚动哈希
            block_id = self.hash_to_block_id[h]  # 拿到命中的块编号
            block = self.blocks[block_id]  # 拿到块对象
            if block_id in self.used_block_ids:  # 若块正被别人使用
                block.ref_count += 1  # 引用计数 +1（共享该块）
            else:  # 若块空闲
                block.ref_count = 1  # 引用计数置 1
                self.free_block_ids.remove(block_id)  # 从空闲队列移除
                self.used_block_ids.add(block_id)  # 加入已使用集合
            seq.block_table.append(block_id)  # 把该块编号记入序列的块表
        for i in range(num_cached_blocks, seq.num_blocks):  # 剩余部分需要新分配块
            seq.block_table.append(self._allocate_block())  # 分配新块并追加到块表
        seq.num_cached_tokens = num_cached_blocks * self.block_size  # 记录已缓存 token 数

    def deallocate(self, seq: Sequence):  # 释放序列占用的所有块
        for block_id in reversed(seq.block_table):  # 从后往前遍历块表（释放顺序与分配相反）
            block = self.blocks[block_id]  # 拿到块对象
            block.ref_count -= 1  # 引用计数减一
            if block.ref_count == 0:  # 若无人再引用
                self._deallocate_block(block_id)  # 真正释放该块
        seq.num_cached_tokens = 0  # 清空已缓存 token 计数
        seq.block_table.clear()  # 清空块表

    def can_append(self, seq: Sequence) -> bool:  # 判断能否为序列追加一个新块
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)  # 只有当序列长度正好跨过块边界时需要新块，此时要求有空闲块

    def may_append(self, seq: Sequence):  # 如果需要，则为序列追加一个新块
        if len(seq) % self.block_size == 1:  # 判断是否刚好要开始填一个新块
            seq.block_table.append(self._allocate_block())  # 分配并追加新块

    def hash_blocks(self, seq: Sequence):  # 给序列新写入的块计算并登记哈希
        if not self.enable_prefix_caching:  # 关闭前缀缓存时不登记哈希，避免哈希表无限增长
            return
        start = seq.num_cached_tokens // self.block_size  # 从哪个块开始需要更新哈希
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size  # 到哪个块为止（不含）
        if start == end: return  # 没有新块需要哈希，直接返回
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1  # 取前一块的哈希作为滚动前缀
        for i in range(start, end):  # 遍历每个新块
            block = self.blocks[seq.block_table[i]]  # 拿到块对象
            token_ids = seq.block(i)  # 取该块 token
            h = self.compute_hash(token_ids, h)  # 计算滚动哈希
            block.update(h, token_ids)  # 更新块的哈希和内容
            self.hash_to_block_id[h] = block.block_id  # 登记到哈希表，供后续复用
