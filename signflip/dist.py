"""Distributed helpers, adapted from Uni-Sign utils.py (commit 4c1cac1):
init_distributed_mode, setup_for_distributed, get_rank/get_world_size,
is_main_process, concat_all_gather. Launch with torchrun, which sets
RANK / WORLD_SIZE / LOCAL_RANK."""
import builtins
import datetime
import os

import torch
import torch.distributed as dist


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def get_world_size():
    return dist.get_world_size() if is_dist_avail_and_initialized() else 1


def get_rank():
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def is_main_process():
    return get_rank() == 0


def setup_for_distributed(is_master):
    """Silence print() on non-master ranks (pass force=True to override)."""
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    builtins.print = print


def init_distributed_mode(device_type="cuda"):
    """Returns (distributed, local_rank). No-op unless started by torchrun."""
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if device_type == "cuda":
        torch.cuda.set_device(local_rank)
    # long timeout: rank 0 runs the (slow, beam-search) evaluation alone while
    # the other ranks wait at a barrier
    dist.init_process_group(backend="nccl" if device_type == "cuda" else "gloo",
                            world_size=world_size, rank=rank,
                            timeout=datetime.timedelta(hours=12))
    dist.barrier()
    setup_for_distributed(rank == 0)
    return True, local_rank


def barrier():
    if is_dist_avail_and_initialized():
        dist.barrier()


@torch.no_grad()
def concat_all_gather(tensor):
    """all_gather without gradient; identity when not distributed."""
    if not is_dist_avail_and_initialized():
        return tensor
    gathered = [torch.ones_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous(), async_op=False)
    return torch.cat(gathered, dim=0)
