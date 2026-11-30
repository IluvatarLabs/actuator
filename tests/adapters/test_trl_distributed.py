"""Multi-process behaviour."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys

import pytest

pytestmark = pytest.mark.trl

WALK = """import json, sys, torch, torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from actuator.sensors.stability import walk_gradients
dist.init_process_group("gloo")
mesh = init_device_mesh("cpu", (2,))
torch.manual_seed(0)
clean = [torch.randn(6, 3), torch.randn(4)]
poisoned = [clean[0], torch.cat([clean[1][:3], torch.tensor([float("nan")])])]  # rank 1's shard
json.dump([[[w.grad_norm, w.non_finite, w.n_non_finite] for w in (walk_gradients(grads=g),
    walk_gradients(grads=[distribute_tensor(t, mesh, [Shard(0)]) for t in g]))] for g in (clean, poisoned)],
    open(f"{sys.argv[1]}/walk{dist.get_rank()}.json", "w"))
"""


def test_the_gradient_walk_reads_sharded_gradients_as_one_process_does(tmp_path) -> None:
    """FSDP2's gradients are DTensor shards, which the walk has to read across the ranks.
    Consumer: nan_halt and the interlock on every rank. Detects a walk that cannot read the
    sharded plant, or reads only its own shard (a NaN in rank 1's half, clean on rank 0)."""
    (tmp_path / "walk.py").write_text(WALK)
    with socket.socket() as probe:  # a free loopback port; macOS's gloo also needs lo0 named
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    loopback = {"GLOO_SOCKET_IFNAME": "lo0"} if sys.platform == "darwin" else {}
    done = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_addr",
         "127.0.0.1", "--master_port", str(port), tmp_path / "walk.py", tmp_path],
        env={**os.environ, **loopback}, capture_output=True, text=True, timeout=300, check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    ranks = [json.loads((tmp_path / f"walk{r}.json").read_text()) for r in (0, 1)]
    for plain, sharded in (pair for rank in ranks for pair in rank):
        assert (sharded[0], *sharded[1:]) == (pytest.approx(plain[0], nan_ok=True), *plain[1:])
