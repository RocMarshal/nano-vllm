"""llm_engine.py：推理引擎的核心，负责把请求喂给调度器、驱动模型逐步生成并汇总结果。"""
import atexit  # 注册程序退出时的清理函数
from dataclasses import fields  # 获取数据类字段名，用于解析传入参数
from time import perf_counter  # 高精度计时
from tqdm.auto import tqdm  # 进度条
from transformers import AutoTokenizer  # 加载分词器
import torch.multiprocessing as mp  # 多进程支持（用于张量并行的多卡）

from nanovllm.config import Config  # 配置类
from nanovllm.sampling_params import SamplingParams  # 采样参数类
from nanovllm.engine.sequence import Sequence  # 序列类
from nanovllm.engine.scheduler import Scheduler  # 调度器
from nanovllm.engine.model_runner import ModelRunner  # 模型执行器


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}  # 收集 Config 里所有字段名
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}  # 只保留属于 Config 的入参
        config = Config(model, **config_kwargs)  # 用这些入参构造配置对象
        Sequence.block_size = config.kvcache_block_size  # 把实际块大小同步给序列类
        self.ps = []  # 保存子进程句柄（用于多卡）
        self.events = []  # 保存多进程同步事件
        ctx = mp.get_context("spawn")  # 使用 spawn 方式启动子进程（更安全）
        for i in range(1, config.tensor_parallel_size):  # 从 rank=1 开始，为每张额外卡启动一个子进程
            event = ctx.Event()  # 创建跨进程同步事件
            process = ctx.Process(target=ModelRunner, args=(config, i, event))  # 子进程运行 ModelRunner
            process.start()  # 启动子进程
            self.ps.append(process)  # 记录进程
            self.events.append(event)  # 记录事件
        self.model_runner = ModelRunner(config, 0, self.events)  # 主进程自己运行 rank=0 的 ModelRunner
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)  # 加载快速分词器
        config.end_of_sign = self.tokenizer.eos_token_id  # 用分词器拿到结束符 id，写回配置
        self.scheduler = Scheduler(config)  # 创建调度器
        atexit.register(self.exit)  # 注册退出清理函数，程序结束时自动释放资源

    def exit(self):  # 退出时的清理逻辑
        self.model_runner.call("exit")  # 通知模型执行器退出
        del self.model_runner  # 删除主进程的模型执行器
        for p in self.ps:  # 等待所有子进程结束
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):  # 添加一条请求
        if isinstance(prompt, str):  # 如果 prompt 是字符串
            prompt = self.tokenizer.encode(prompt)  # 先用分词器转成 token id 列表
        seq = Sequence(prompt, sampling_params)  # 创建序列对象
        self.scheduler.add(seq)  # 交给调度器

    def step(self):  # 执行一个调度步：调度 -> 模型计算 -> 收尾，返回本轮完成的输出
        seqs, is_prefill = self.scheduler.schedule()  # 调度器选出一批序列，并给出阶段标记
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)  # prefill 统计 token 数，decode 记序列数（负号区分）
        token_ids = self.model_runner.call("run", seqs, is_prefill)  # 调用模型执行器运行这批序列，得到新 token
        self.scheduler.postprocess(seqs, token_ids, is_prefill)  # 收尾：更新序列状态、释放资源
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]  # 收集本轮已完成的序列及其生成结果
        return outputs, num_tokens

    def is_finished(self):  # 判断是否所有请求都已完成
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],  # 输入的提示词（字符串或 token id 列表）
        sampling_params: SamplingParams | list[SamplingParams],  # 采样参数（单个或每个请求一个）
        use_tqdm: bool = True,  # 是否显示进度条
    ) -> list[str]:  # 返回生成结果的列表
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)  # 创建进度条
        if not isinstance(sampling_params, list):  # 如果只给了一个采样参数
            sampling_params = [sampling_params] * len(prompts)  # 复制成与请求数量一致的列表
        for prompt, sp in zip(prompts, sampling_params):  # 逐条添加请求
            self.add_request(prompt, sp)
        outputs = {}  # 用字典暂存每个序列的生成结果（key 是 seq_id）
        prefill_throughput = decode_throughput = 0.  # 初始化两个阶段的吞吐量
        while not self.is_finished():  # 只要还有请求没完成就继续循环
            t = perf_counter()  # 记录本步开始时间
            output, num_tokens = self.step()  # 执行一个调度步
            if num_tokens > 0:  # prefill 阶段（返回的是正数 token 数）
                prefill_throughput = num_tokens / (perf_counter() - t)  # 计算 prefill 吞吐量
            else:  # decode 阶段（返回的是负数序列数）
                decode_throughput = -num_tokens / (perf_counter() - t)  # 计算 decode 吞吐量
            pbar.set_postfix({  # 在进度条上实时显示吞吐量
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:  # 遍历本轮完成的序列
                outputs[seq_id] = token_ids  # 保存结果
                pbar.update(1)  # 进度条 +1
        pbar.close()  # 关闭进度条
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]  # 按 seq_id 升序排列结果，保持输入顺序
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]  # 把 token 解码成文本，同时保留 token
        return outputs
