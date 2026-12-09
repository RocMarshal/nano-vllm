"""example.py：最简单的使用示例，展示如何用 nano-vllm 加载模型并生成文本。"""
import os  # 用于处理文件路径
from nanovllm import LLM, SamplingParams  # 导入推理引擎 LLM 和采样参数类
from transformers import AutoTokenizer  # 导入分词器（把文字切成 token，或把 token 还原成文字）


def main():
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")  # 把 ~ 展开成主目录，得到模型权重路径
    tokenizer = AutoTokenizer.from_pretrained(path)  # 从本地路径加载分词器
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)  # 加载模型：开启 eager 模式，单卡（不分张量并行）

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)  # 采样参数：温度 0.6，最多生成 256 个 token
    prompts = [  # 两条示例问题
        "introduce yourself",  # “介绍一下你自己”
        "list all prime numbers within 100",  # “列出 100 以内的所有质数”
    ]
    prompts = [  # 把每句普通提问包装成 Qwen 模型能理解的“聊天模板”格式
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],  # 对话内容：一个用户角色说的一句话
            tokenize=False,  # 不在这里分词，先保持纯文本
            add_generation_prompt=True,  # 在末尾加上“让模型开始回答”的提示符
        )
        for prompt in prompts  # 对每条提问都做同样的处理
    ]
    outputs = llm.generate(prompts, sampling_params)  # 让模型批量生成回答

    for prompt, output in zip(prompts, outputs):  # 把每条提问和它的回答一一对应地遍历
        print("\n")  # 打印空行，隔开每条结果
        print(f"Prompt: {prompt!r}")  # 打印提问原文（!r 用 repr 显示，便于看清特殊字符）
        print(f"Completion: {output['text']!r}")  # 打印模型生成的回答文本


if __name__ == "__main__":  # 只有直接运行本脚本时才执行，被 import 时不执行
    main()
