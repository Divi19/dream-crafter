"""Worker check: GPU visible to a job process for both PyTorch and JAX."""
import jax
import torch

from dreamcrafter.agents.jobs import mark_done

print("torch", torch.__version__, torch.cuda.get_device_name(0), "| jax", jax.devices(), flush=True)
mark_done("00_check")
