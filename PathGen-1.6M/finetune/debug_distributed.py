#!/usr/bin/env python3
"""Minimal distributed environment check for torchrun/NCCL debugging."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    backend = os.environ.get("UNIPATH_DISTRIBUTED_BACKEND", "nccl")

    print(
        f"[rank {rank}] world_size={world_size} local_rank={local_rank} "
        f"visible_cuda={torch.cuda.device_count()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )

    if backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL test requested but CUDA is unavailable.")
        torch.cuda.set_device(local_rank)
        print(
            f"[rank {rank}] current_device={torch.cuda.current_device()} "
            f"name={torch.cuda.get_device_name(torch.cuda.current_device())}",
            flush=True,
        )

    if world_size <= 1:
        print("[single process] torchrun was not used; distributed check skipped.", flush=True)
        return

    dist.init_process_group(backend=backend, init_method="env://")
    device = torch.device("cuda", local_rank) if backend == "nccl" else torch.device("cpu")
    x = torch.tensor([rank + 1.0], device=device)
    dist.all_reduce(x)
    print(f"[rank {rank}] all_reduce_sum={x.item()}", flush=True)

    if backend == "nccl" and os.environ.get("UNIPATH_ENABLE_NCCL_BARRIER", "0") == "1":
        dist.barrier(device_ids=[torch.cuda.current_device()])
        print(f"[rank {rank}] nccl barrier ok", flush=True)
    elif backend != "nccl":
        dist.barrier()
        print(f"[rank {rank}] barrier ok", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
