################################################################################
#
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
"""
Minimal Overlapping Producer-Consumer Kernel
============================================

This tutorial is the smallest runnable mental model for an overlapping kernel:

* each rank sends its local chunks to the next rank through symmetric memory;
* producer CTAs write remote payload chunks and then notify remote signals;
* consumer CTAs wait for local signals, consume the wait token, and copy chunks
  into the local output;
* producer and consumer CTAs live in the same Triton-distributed kernel, so the
  communication task and compute/copy task can overlap.

.. code-block:: bash

    # To run this tutorial on a single node with NVSHMEM
    source ./scripts/setenv.sh
    bash ./scripts/launch.sh tutorials/11-minimal-overlapping-kernel.py

The expected output is "Pass!" on every rank. Rank r receives the tensor sent by
rank (r - 1 + world_size) % world_size.
"""

import os

import nvshmem.core
import torch
import triton.language as tl

import triton_dist
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.language_extra import __syncthreads
from triton_dist.utils import (
    NVSHMEM_SIGNAL_DTYPE,
    dist_print,
    initialize_distributed,
    nvshmem_barrier_all_on_stream,
    nvshmem_create_tensor,
    nvshmem_free_tensor_sync,
)


@triton_dist.jit
def minimal_overlap_kernel(
    rank: tl.constexpr,
    world_size: tl.constexpr,
    input_ptr,
    mailbox_ptr,
    signal_ptr,
    output_ptr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PRODUCER_CTAS: tl.constexpr,
    NUM_CONSUMER_CTAS: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    if pid < NUM_PRODUCER_CTAS:
        dst_rank = (rank + 1) % world_size
        for chunk_id in range(pid, NUM_CHUNKS, NUM_PRODUCER_CTAS):
            data = tl.load(input_ptr + chunk_id * BLOCK_SIZE + offs)

            remote_mailbox = dl.symm_at(mailbox_ptr, dst_rank)
            tl.store(remote_mailbox + chunk_id * BLOCK_SIZE + offs, data)

            __syncthreads()
            libshmem_device.fence()
            dl.notify(
                signal_ptr + chunk_id,
                dst_rank,
                signal=1,
                sig_op="set",
                comm_scope="intra_node",
            )
    elif pid < NUM_PRODUCER_CTAS + NUM_CONSUMER_CTAS:
        consumer_pid = pid - NUM_PRODUCER_CTAS
        for chunk_id in range(consumer_pid, NUM_CHUNKS, NUM_CONSUMER_CTAS):
            token = dl.wait(
                signal_ptr + chunk_id,
                1,
                "gpu",
                "acquire",
                waitValue=1,
            )
            mailbox_ptr = dl.consume_token(mailbox_ptr, token)
            data = tl.load(mailbox_ptr + chunk_id * BLOCK_SIZE + offs)
            tl.store(output_ptr + chunk_id * BLOCK_SIZE + offs, data)


def main():
    tp_group = initialize_distributed()
    rank = tp_group.rank()
    world_size = tp_group.size()
    local_world_size = int(os.getenv("LOCAL_WORLD_SIZE", "1"))
    assert world_size == local_world_size, "This minimal tutorial is intra-node only."
    assert world_size >= 2, "Run with at least 2 ranks to observe peer exchange."

    num_chunks = 16
    block_size = 256
    dtype = torch.float32
    numel = num_chunks * block_size
    stream = torch.cuda.current_stream()

    mailbox = nvshmem_create_tensor((numel,), dtype)
    signal = nvshmem_create_tensor((num_chunks,), NVSHMEM_SIGNAL_DTYPE)
    output = torch.empty((numel,), dtype=dtype, device="cuda")

    # A deterministic per-rank input makes debugging easier than random data.
    input_data = (
        torch.arange(numel, dtype=dtype, device="cuda")
        + rank * 100000
    )

    mailbox.fill_(-1)
    signal.fill_(0)
    output.fill_(-1)
    nvshmem_barrier_all_on_stream(stream)

    minimal_overlap_kernel[(8,)](
        rank,
        world_size,
        input_data,
        mailbox,
        signal,
        output,
        num_chunks,
        block_size,
        4,
        4,
        num_warps=8,
    )

    torch.cuda.synchronize()

    all_inputs = [torch.empty_like(input_data) for _ in range(world_size)]
    torch.distributed.all_gather(all_inputs, input_data, group=tp_group)
    src_rank = (rank - 1 + world_size) % world_size
    golden = all_inputs[src_rank]

    assert torch.allclose(output, golden, atol=0, rtol=0)
    dist_print(
        f"Rank {rank} received rank {src_rank}'s chunks. Pass!",
        need_sync=True,
        allowed_ranks="all",
    )

    nvshmem_free_tensor_sync(mailbox)
    nvshmem_free_tensor_sync(signal)
    nvshmem.core.finalize()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
