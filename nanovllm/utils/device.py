"""device.py：设备检测与跨平台兼容小工具（CUDA / Apple MPS / CPU）。"""
import torch  # PyTorch


def get_device() -> torch.device:  # 按优先级自动挑选当前可用的计算设备
    if torch.cuda.is_available():  # 有 NVIDIA GPU
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # 有 Apple Silicon 的 MPS 后端
        return torch.device("mps")
    return torch.device("cpu")  # 都没有时退回 CPU


DEVICE = get_device()  # 整个进程共用的目标设备（导入时确定一次）


def is_cuda() -> bool:  # 当前是否跑在 CUDA 上
    return DEVICE.type == "cuda"


def is_mps() -> bool:  # 当前是否跑在 Apple MPS 上
    return DEVICE.type == "mps"


def maybe_compile(fn):  # torch.compile 在 MPS/CPU 上不可用或不稳定，只在 CUDA 上启用
    if is_cuda():
        return torch.compile(fn)  # CUDA 上编译加速（与原版行为一致）
    return fn  # 其它设备原样返回，不做编译


def empty_cache():  # 清空设备缓存（CUDA 与 MPS 的 API 不同）
    if is_cuda():
        torch.cuda.empty_cache()
    elif is_mps():
        torch.mps.empty_cache()


def synchronize():  # 等待设备上的所有异步计算完成
    if is_cuda():
        torch.cuda.synchronize()
    elif is_mps():
        torch.mps.synchronize()


def reset_peak_memory_stats():  # 重置峰值显存统计（MPS 没有对应接口时直接跳过）
    if is_cuda():
        torch.cuda.reset_peak_memory_stats()
    elif is_mps() and hasattr(torch.mps, "reset_peak_memory_stats"):
        torch.mps.reset_peak_memory_stats()


def to_device_tensor(data, dtype: torch.dtype, device: torch.device) -> torch.Tensor:  # 把 Python 列表转成目标设备上的张量
    if device.type == "cuda":  # CUDA 走 pinned 内存 + 异步拷贝，保持原有高性能路径
        return torch.tensor(data, dtype=dtype, pin_memory=True).cuda(non_blocking=True)
    return torch.tensor(data, dtype=dtype, device=device)  # MPS / CPU 直接创建在目标设备上
