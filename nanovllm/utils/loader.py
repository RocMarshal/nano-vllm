"""loader.py：负责把模型权重从 safetensors 文件加载到模型参数中。"""
import os  # 用于路径拼接
from glob import glob  # 用通配符查找所有匹配的权重文件
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络相关类
from safetensors import safe_open  # 安全地打开 .safetensors 权重文件


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)  # 默认加载方式：直接把加载好的权重拷贝进参数


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})  # 获取“打包模块”映射表（把 q/k/v 等合并的层映射回真实参数）
    for file in glob(os.path.join(path, "*.safetensors")):  # 遍历目录下所有 .safetensors 权重文件
        with safe_open(file, "pt", "cpu") as f:  # 以 PyTorch 格式、CPU 模式安全打开文件
            for weight_name in f.keys():  # 遍历文件里每一个权重的名字
                for k in packed_modules_mapping:  # 遍历打包映射表的每个键（如 q_proj、k_proj）
                    if k in weight_name:  # 如果当前权重名里包含这个键
                        v, shard_id = packed_modules_mapping[k]  # 取出目标参数名和分片编号
                        param_name = weight_name.replace(k, v)  # 把权重名中的旧键替换成目标参数名
                        param = model.get_parameter(param_name)  # 拿到模型里对应的参数对象
                        weight_loader = getattr(param, "weight_loader")  # 取出该参数自定义的加载函数
                        weight_loader(param, f.get_tensor(weight_name), shard_id)  # 调用它完成加载（并传入分片号）
                        break  # 命中一个键后跳出内层循环，处理下一个权重
                else:  # 如果没命中任何打包映射（普通权重）
                    param = model.get_parameter(weight_name)  # 直接用权重名拿到参数对象
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)  # 有自定义加载器就用，否则用默认的
                    weight_loader(param, f.get_tensor(weight_name))  # 执行加载
