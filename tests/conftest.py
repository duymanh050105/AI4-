"""Dùng chung cho các test. vLLM chiếm khoảng 7,7 GB GPU khi đang chạy, nên process pytest chỉ còn
khoảng 3,5 GB: không được giữ nhiều bản embedding/reranker cùng lúc."""
import gc


def free_gpu_models() -> None:
    """Bỏ mọi model embedding/reranker đang được cache trong process và trả VRAM."""
    import torch

    from agent import indexes, retrieval

    indexes._ENCODERS.clear()
    retrieval.get_retriever.cache_clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
