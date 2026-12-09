"""llm.py：定义对外使用的 LLM 类。"""
from nanovllm.engine.llm_engine import LLMEngine  # 导入真正的推理引擎实现


class LLM(LLMEngine):  # LLM 直接继承 LLMEngine，主体功能都在父类里
    pass  # 目前没有任何额外逻辑，先占位
