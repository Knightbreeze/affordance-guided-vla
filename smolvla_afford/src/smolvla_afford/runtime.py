"""Record the compute resource of a run.

The original cluster version also pinned the run to one Slurm allocation. This release only records
where the run happened, so the code runs on any single-GPU machine.
"""

import os
import socket


def guard(*, gpu=False):
    """Return a small description of the current process and, optionally, its GPU."""
    result = {
        "node": socket.gethostname(),
        "pid": os.getpid(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    if gpu:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Training requires a CUDA GPU")
        prop = torch.cuda.get_device_properties(0)
        result["gpu"] = {"name": prop.name, "total_memory": prop.total_memory, "count": torch.cuda.device_count()}
    return result
