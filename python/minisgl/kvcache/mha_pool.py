from __future__ import annotations

import torch
from minisgl.distributed import get_tp_info
from minisgl.utils import div_even

from .base import BaseKVCachePool


class MHAKVCache(BaseKVCachePool):
    """
    Base class for key-value caches.
    This class defines the interface for key-value caches used in LLMs.
    """

    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,        # 按 Transformer 层隔离
        head_dim: int,          # 每个头的向量维度
        num_pages: int,         # 总物理块数
        page_size: int,         # 每个块能容纳的 Token 数量
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        tp_info = get_tp_info()     # 获取当前进程所在的张量并行组信息
        local_kv_heads = div_even(num_kv_heads, tp_info.size, allow_replicate=True)     # 计算当前 GPU 实际需要管理的 KV 头数
        self._kv_buffer = torch.empty(      # 创建一个 5D 张量用于存储所有层的 Key 和 Value 缓存
            (2, num_layers, num_pages, page_size, local_kv_heads, head_dim),
            device=device,
            dtype=dtype,
        )
        self._num_layers = num_layers
        self._k_buffer = self._kv_buffer[0]     # 获取 Key 和 Value 的 5D 张量视图
        self._v_buffer = self._kv_buffer[1]
        self._device = device
        self._storage_shape = (num_pages * page_size, local_kv_heads, head_dim)         # 扁平化存储视图（Storage Shape）的预计算
    # 缓存读取
    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from minisgl.kernel import store_cache

        store_cache(
            k_cache=self._k_buffer[layer_id].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id].view(self._storage_shape),
            indices=out_loc,            # 事先分配好的物理槽位索引
            k=k,
            v=v,
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._kv_buffer.dtype

    @property
    def num_layers(self) -> int:
        return self._num_layers
