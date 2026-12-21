"""model_runner.py：模型执行器，负责加载模型、准备输入、执行前向计算，以及 CUDA graph 加速。"""
import pickle  # 序列化，用于多进程间传输方法名和参数
import torch  # PyTorch 深度学习框架
import torch.distributed as dist  # 分布式通信（多卡协作）
from multiprocessing.synchronize import Event  # 跨进程事件（用于同步）
from multiprocessing.shared_memory import SharedMemory  # 共享内存（用于多卡间传递数据）

from nanovllm.config import Config  # 配置类
from nanovllm.engine.sequence import Sequence  # 序列类
from nanovllm.models.qwen3 import Qwen3ForCausalLM  # Qwen3 模型结构
from nanovllm.layers.sampler import Sampler  # 采样器
from nanovllm.utils.context import set_context, get_context, reset_context  # 全局上下文工具
from nanovllm.utils.loader import load_model  # 模型权重加载函数
from nanovllm.utils.device import DEVICE, is_cuda, is_mps, empty_cache, synchronize, reset_peak_memory_stats, to_device_tensor  # 跨平台设备工具


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config  # 保存配置
        hf_config = config.hf_config  # 模型的原始配置
        self.block_size = config.kvcache_block_size  # KV cache 块大小
        self.enforce_eager = config.enforce_eager  # 是否强制 eager 模式
        self.world_size = config.tensor_parallel_size  # 总卡数（张量并行规模）
        self.rank = rank  # 当前卡的编号（0 是主卡）
        self.event = event  # 跨进程同步事件
        self.device = DEVICE  # 当前使用的设备（CUDA / MPS / CPU 自动选择）

        dist.init_process_group("nccl" if is_cuda() else "gloo", "tcp://localhost:2333", world_size=self.world_size, rank=rank)  # 初始化分布式通信（CUDA 用 NCCL，MPS/CPU 用 Gloo）
        if is_cuda():  # 只有 CUDA 需要指定当前卡
            torch.cuda.set_device(rank)  # 指定当前卡
        default_dtype = torch.get_default_dtype()  # 记录 PyTorch 默认数据类型（稍后要恢复）
        torch.set_default_dtype(hf_config.dtype)  # 把默认类型改成模型权重类型
        torch.set_default_device(self.device)  # 把默认设备改成当前设备（MPS 上不能用 "cuda"）
        self.model = Qwen3ForCausalLM(hf_config)  # 按配置创建模型结构
        load_model(self.model, config.model)  # 加载权重
        self.sampler = Sampler()  # 创建采样器
        self.warmup_model()  # 预热模型（先跑一次，触发编译/分配内存）
        self.allocate_kv_cache()  # 根据显存分配 KV cache
        if not self.enforce_eager and is_cuda():  # 只有 CUDA 才有 CUDA graph 可捕获
            self.capture_cudagraph()  # 捕获 CUDA graph
        torch.set_default_device("cpu")  # 恢复默认设备为 CPU
        torch.set_default_dtype(default_dtype)  # 恢复默认数据类型

        if self.world_size > 1:  # 多卡场景
            if rank == 0:  # 主卡
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)  # 创建共享内存
                dist.barrier()  # 等待所有卡就绪
            else:  # 非主卡
                dist.barrier()  # 等待主卡创建好共享内存
                self.shm = SharedMemory(name="nanovllm")  # 打开共享内存
                self.loop()  # 进入事件循环，等待主卡的命令

    def exit(self):  # 退出清理
        if self.world_size > 1:  # 多卡场景
            self.shm.close()  # 关闭共享内存
            dist.barrier()  # 同步
            if self.rank == 0:  # 主卡
                self.shm.unlink()  # 删除共享内存
        if not self.enforce_eager and is_cuda():  # 若用了 CUDA graph
            del self.graphs, self.graph_pool  # 释放图相关资源
        synchronize()  # 等待设备所有操作完成
        dist.destroy_process_group()  # 销毁分布式进程组

    def loop(self):  # 非主卡的事件循环：不断读取主卡命令并执行
        while True:  # 永久循环
            method_name, args = self.read_shm()  # 从共享内存读取要执行的方法和参数
            self.call(method_name, *args)  # 执行该方法
            if method_name == "exit":  # 收到退出命令
                break  # 退出循环

    def read_shm(self):  # 从共享内存读取方法名和参数
        assert self.world_size > 1 and self.rank > 0  # 只有非主卡才读
        self.event.wait()  # 等待主卡发出信号
        n = int.from_bytes(self.shm.buf[0:4], "little")  # 前 4 字节是数据长度
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])  # 反序列化出方法名和参数
        self.event.clear()  # 清空事件，等待下一次
        return method_name, args

    def write_shm(self, method_name, *args):  # 主卡把命令写入共享内存
        assert self.world_size > 1 and self.rank == 0  # 只有主卡才写
        data = pickle.dumps([method_name, *args])  # 序列化方法名和参数
        n = len(data)  # 数据长度
        self.shm.buf[0:4] = n.to_bytes(4, "little")  # 把长度写入前 4 字节
        self.shm.buf[4:n+4] = data  # 把数据写入后续字节
        for event in self.event:  # 通知所有非主卡
            event.set()

    def call(self, method_name, *args):  # 通用方法调用（多卡时主卡会广播给子卡）
        if self.world_size > 1 and self.rank == 0:  # 多卡且是主卡
            self.write_shm(method_name, *args)  # 广播给子卡
        method = getattr(self, method_name, None)  # 按名字拿到方法
        return method(*args)  # 执行并返回结果

    def warmup_model(self):  # 预热：跑一次空数据，触发编译、分配显存、建立 CUDA 图
        empty_cache()  # 清空设备缓存
        reset_peak_memory_stats()  # 重置峰值显存统计
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_context_len  # 取配置
        seq_len = min(max_num_batched_tokens, max_model_len)  # 预热用的序列长度
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)  # 预热用的序列条数
        if is_mps():  # MPS 没有编译与图捕获，只需短序列预热验证算子，避免 4×4096 的长序列预填充过慢
            seq_len = min(seq_len, 256)  # 缩短预热长度
            num_seqs = 1  # 只跑一条即可
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]  # 造若干条全 0 的假序列
        for seq in seqs:  # 逐条设置
            seq.num_scheduled_tokens = seq_len  # 标记它们本步要处理的 token 数
        self.run(seqs, True)  # 跑一次 prefill
        empty_cache()  # 再次清空缓存

    def allocate_kv_cache(self):  # 根据可用显存动态计算并分配 KV cache
        config = self.config  # 取配置
        hf_config = config.hf_config  # 取模型配置
        num_kv_heads = hf_config.num_key_value_heads // self.world_size  # 每卡分到的 KV 头数
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)  # 每个头的维度
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize  # 每个块占多少字节（K、V 两份 × 层数 × 块大小 × 头数 × 头维度 × 单元素字节）
        if is_cuda():  # CUDA：按显存统计精确计算
            free, total = torch.cuda.mem_get_info()  # 获取 GPU 空闲/总显存
            used = total - free  # 已用显存
            peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]  # 历史峰值分配
            current = torch.cuda.memory_stats()["allocated_bytes.all.current"]  # 当前已分配
            config.num_kvcache_blocks = int(total * config.gpu_memory_utilization_limit - used - peak + current) // block_bytes  # 用可支配显存算出能放多少块
        elif is_mps():  # MPS：用系统推荐的可用内存减去当前已分配内存
            total = torch.mps.recommended_max_memory()  # MPS 推荐的最大可用内存（字节）
            current = torch.mps.current_allocated_memory()  # 当前 PyTorch 在 MPS 上已分配的内存（字节）
            available = int(total * config.gpu_memory_utilization_limit - current)  # 可用于 KV cache 的内存（字节）
            available = min(available, 4 * 1024 ** 3)  # 封顶 4GiB：单个 MPS buffer 有大小上限，同时给注意力计算留余量
            config.num_kvcache_blocks = available // block_bytes  # 用可支配内存算出能放多少块
        else:  # CPU：按最大上下文 × 最大并发数估算一个上界
            config.num_kvcache_blocks = (config.max_model_context_len + self.block_size - 1) // self.block_size * config.max_num_seqs  # 每条序列最大块数 × 最大序列数
        assert config.num_kvcache_blocks > 0  # 必须至少能放一个块
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim, device=self.device)  # 分配 KV cache 大张量
        layer_id = 0  # 层编号计数
        for module in self.model.modules():  # 遍历模型所有子模块
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):  # 找到注意力模块
                module.k_cache = self.kv_cache[0, layer_id]  # 把该层 K 缓存指向大张量对应切片
                module.v_cache = self.kv_cache[1, layer_id]  # 把该层 V 缓存指向大张量对应切片
                layer_id += 1  # 层编号 +1

    def prepare_block_tables(self, seqs: list[Sequence]):  # 把每个序列的块表组装成固定形状的张量
        max_len = max(len(seq.block_table) for seq in seqs)  # 找到最长块表长度
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]  # 短块表用 -1 补齐到等长
        block_tables = to_device_tensor(block_tables, torch.int32, self.device)  # 转成 int32 张量并放到目标设备（CUDA 用异步拷贝，MPS 直接创建）
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):  # 准备 prefill 阶段的输入数据
        input_ids = []  # 输入 token 列表
        positions = []  # 位置列表
        cu_seqlens_q = [0]  # query 累计长度（首个为 0）
        cu_seqlens_k = [0]  # key 累计长度
        max_seqlen_q = 0  # query 最大长度
        max_seqlen_k = 0  # key 最大长度
        slot_mapping = []  # 槽位映射
        block_tables = None  # 块表（默认空）
        for seq in seqs:  # 遍历每条序列
            start = seq.num_cached_tokens  # 从已缓存的 token 之后开始
            seqlen_q = seq.num_scheduled_tokens  # 本步要处理的 query 长度
            end = start + seqlen_q  # 处理到哪个位置
            seqlen_k = end  # key 需要包含到 end（含已缓存部分）
            input_ids.extend(seq[start:end])  # 取出本步输入 token
            positions.extend(range(start, end))  # 生成对应位置编号
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)  # 累计 query 长度
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)  # 累计 key 长度
            max_seqlen_q = max(seqlen_q, max_seqlen_q)  # 更新 query 最大长度
            max_seqlen_k = max(seqlen_k, max_seqlen_k)  # 更新 key 最大长度
            if not seq.block_table:  # 没有块表说明是预热阶段
                continue  # 跳过槽位计算
            start_block = start // self.block_size  # 起始块编号
            end_block = (end + self.block_size - 1) // self.block_size  # 结束块编号（向上取整）
            for i in range(start_block, end_block):  # 遍历涉及的每个块
                slot_start = seq.block_table[i] * self.block_size  # 该块的起始槽位
                if i == start_block:  # 若是起始块（可能从块中间开始）
                    slot_start += start % self.block_size  # 加上块内偏移
                if i != end_block - 1:  # 若不是最后一块（整块都写）
                    slot_end = seq.block_table[i] * self.block_size + self.block_size  # 槽位结束 = 块尾
                else:  # 最后一块（可能写不满）
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size  # 槽位结束按实际长度算
                slot_mapping.extend(range(slot_start, slot_end))  # 把该块的槽位范围加入映射
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:  # 如果 key 长度大于 query 长度（说明命中了前缀缓存）
            block_tables = self.prepare_block_tables(seqs)  # 需要准备块表
        input_ids = to_device_tensor(input_ids, torch.int64, self.device)  # 输入 token 转张量并放到目标设备
        positions = to_device_tensor(positions, torch.int64, self.device)  # 位置转张量并放到目标设备
        cu_seqlens_q = to_device_tensor(cu_seqlens_q, torch.int32, self.device)  # query 累计长度转张量
        cu_seqlens_k = to_device_tensor(cu_seqlens_k, torch.int32, self.device)  # key 累计长度转张量
        slot_mapping = to_device_tensor(slot_mapping, torch.int32, self.device)  # 槽位映射转张量
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)  # 写入全局上下文（标记为 prefill）
        return input_ids, positions  # 返回输入 token 和位置

    def prepare_decode(self, seqs: list[Sequence]):  # 准备 decode 阶段的输入数据
        input_ids = []  # 每条序列只取最后一个 token
        positions = []  # 该 token 的位置
        slot_mapping = []  # 该 token 要写入的槽位
        context_lens = []  # 每条序列当前的上下文长度
        for seq in seqs:  # 遍历每条序列
            input_ids.append(seq.last_token)  # 取最后一个 token
            positions.append(len(seq) - 1)  # 位置 = 长度 - 1
            context_lens.append(len(seq))  # 上下文长度 = 序列当前长度
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)  # 计算最后这个 token 对应的槽位
        input_ids = to_device_tensor(input_ids, torch.int64, self.device)  # 输入转张量并放到目标设备
        positions = to_device_tensor(positions, torch.int64, self.device)  # 位置转张量并放到目标设备
        slot_mapping = to_device_tensor(slot_mapping, torch.int32, self.device)  # 槽位转张量并放到目标设备
        context_lens = to_device_tensor(context_lens, torch.int32, self.device)  # 上下文长度转张量并放到目标设备
        block_tables = self.prepare_block_tables(seqs)  # 准备块表
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)  # 写入全局上下文（标记为 decode）
        return input_ids, positions  # 返回输入 token 和位置

    def prepare_sample(self, seqs: list[Sequence]):  # 准备采样用的温度参数
        temperatures = [seq.temperature for seq in seqs]  # 取每条序列的温度
        temperatures = to_device_tensor(temperatures, torch.float32, self.device)  # 转成 float32 张量并放到目标设备
        return temperatures

    @torch.inference_mode()  # 推理模式：关闭梯度计算，节省显存和算力
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):  # 执行模型前向，得到 logits
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512 or not is_cuda():  # prefill / 强制 eager / 大批量 / 非 CUDA 时
            return self.model.compute_logits(self.model(input_ids, positions))  # 直接正常前向计算
        else:  # decode 且启用了 CUDA graph
            bs = input_ids.size(0)  # 当前批次大小
            context = get_context()  # 取全局上下文
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]  # 找到能容纳当前批次的图
            graph_vars = self.graph_vars  # 图的静态变量
            graph_vars["input_ids"][:bs] = input_ids  # 把输入拷入静态缓冲区
            graph_vars["positions"][:bs] = positions  # 把位置拷入
            graph_vars["slot_mapping"].fill_(-1)  # 槽位先全部填 -1
            graph_vars["slot_mapping"][:bs] = context.slot_mapping  # 再填实际槽位
            graph_vars["context_lens"].zero_()  # 上下文长度清零
            graph_vars["context_lens"][:bs] = context.context_lens  # 填实际长度
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables  # 填块表
            graph.replay()  # 回放 CUDA graph（比逐条执行快很多）
            return self.model.compute_logits(graph_vars["outputs"][:bs])  # 从输出缓冲区取结果算 logits

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:  # 完整执行：准备输入 -> 前向 -> 采样
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)  # 按阶段准备输入
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None  # 只有主卡准备温度（采样只在主卡做）
        logits = self.run_model(input_ids, positions, is_prefill)  # 前向计算得到 logits
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None  # 只有主卡采样出 token
        reset_context()  # 重置全局上下文
        return token_ids  # 返回采样出的 token id 列表

    @torch.inference_mode()  # 推理模式
    def capture_cudagraph(self):  # 捕获 CUDA graph（把固定形状的 decode 计算录制成图以加速）
        config = self.config  # 取配置
        hf_config = config.hf_config  # 取模型配置
        max_bs = min(self.config.max_num_seqs, 512)  # 图支持的最大批次
        max_num_blocks = (config.max_model_context_len + self.block_size - 1) // self.block_size  # 每个序列最多多少块
        input_ids = torch.zeros(max_bs, dtype=torch.int64)  # 静态输入缓冲区
        positions = torch.zeros(max_bs, dtype=torch.int64)  # 静态位置缓冲区
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)  # 静态槽位缓冲区
        context_lens = torch.zeros(max_bs, dtype=torch.int32)  # 静态上下文长度缓冲区
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)  # 静态块表缓冲区
        outputs = torch.zeros(max_bs, hf_config.hidden_size)  # 静态输出缓冲区
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))  # 支持的批次大小档位
        self.graphs = {}  # 存放不同批次对应的图
        self.graph_pool = None  # 内存池（共享给所有图）

        for bs in reversed(self.graph_bs):  # 从大到小捕获每个档位的图
            graph = torch.cuda.CUDAGraph()  # 创建一个 CUDA 图对象
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])  # 设置对应形状的上下文
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # 先跑一次做 warmup（确定内存布局）
            with torch.cuda.graph(graph, self.graph_pool):  # 在录制模式下
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # 再次运行，把操作录制进图
            if self.graph_pool is None:  # 第一次录制后
                self.graph_pool = graph.pool()  # 保存共享内存池
            self.graphs[bs] = graph  # 存入字典
            torch.cuda.synchronize()  # 等待 GPU 完成
            reset_context()  # 重置上下文

        self.graph_vars = dict(  # 保存所有静态缓冲区，供回放时填写数据
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
