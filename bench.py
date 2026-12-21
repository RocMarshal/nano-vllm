"""bench.py：性能测试脚本，用于测量 nano-vllm 的推理吞吐量（每秒能生成多少个 token）。"""
import os  # 用于处理文件路径
import time  # 用于计时，测量推理耗时
from random import randint, seed  # 用于生成随机测试数据（随机 token、随机长度）
from nanovllm import LLM, SamplingParams  # 从 nano-vllm 库导入推理引擎 LLM 和采样参数类
# from vllm import LLM, SamplingParams  # （注释掉的）如果要用官方 vLLM 做对比，改成这一行


def main():
    seed(0)  # 固定随机数种子，保证每次跑出的测试数据完全一样，方便对比结果
    num_seqs = 256  # 测试请求（句子）的总数量
    max_input_len = 1024  # 每条请求输入 token 的最大长度
    max_ouput_len = 1024  # 每条请求输出 token 的最大长度（注意变量名拼写为 ouput）

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")  # 把 ~ 展开成用户主目录，得到模型权重存放路径
    llm = LLM(path, enforce_eager=False, max_model_context_len=4096)  # 加载模型：关闭强制 eager 模式（启用 CUDA graph 加速），上下文最大长度 4096

    # 生成 256 条“假输入”：每条由 100~1024 个随机 token 组成（token 是 0~10000 的随机整数）
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    # 为每条请求生成一个采样参数：温度 0.6，忽略结束符，最多输出 100~1024 个 token
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    # 如果换成 vLLM，需要把输入包成字典格式，取消下面这行注释即可
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())  # 先跑一条简短请求做预热（warmup），让显卡、CUDA 图等先准备好
    t = time.time()  # 记录开始时间
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)  # 正式批量跑推理，关闭进度条
    t = (time.time() - t)  # 计算总耗时（秒）
    total_tokens = sum(sp.max_tokens for sp in sampling_params)  # 统计所有请求计划生成的总 token 数
    throughput = total_tokens / t  # 吞吐量 = 总 token 数 / 总耗时
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")  # 打印统计结果


if __name__ == "__main__":  # 只有直接运行本脚本时才执行，被 import 时不执行
    main()
