import torch

def to_dlpack_safe(t: torch.Tensor, stream_ptr: int):
    assert not t.requires_grad
    assert t.is_contiguous()

    dev = t.device.type
    if dev == "cuda":
        # the DLPack protocol disallows 0 (ambiguous): the default stream is denoted by 1
        return t.__dlpack__(stream=1 if stream_ptr == 0 else stream_ptr)
    elif dev == "cpu":
        return t.__dlpack__()
    else:
        raise RuntimeError(f"Unsupported device for DLPack export: {t.device}")