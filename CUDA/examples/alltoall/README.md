# All-to-all example

A small program in which the GPU does the networking. Each rank (one process, one GPU, one EFA
device) sends a different number of tokens to every other rank, works on the tokens it receives,
and sends the results back. This is the shape of the dispatch and combine steps of a
mixture-of-experts layer, reduced to the transport.

The GPU builds the work requests, rings the doorbell and polls the completion queues itself. The
host sets everything up with ibverbs and is then idle until the kernel returns.

The example exists to show three things that are easy to get wrong:

1. **Where DP Direct starts and ibverbs stops.** DP Direct allocates nothing. Opening the device,
   creating queues, registering memory and creating address handles is ibverbs work, and it is all
   in `host_setup.cpp`.
2. **How many threads share one queue.** The library says which calls must not run concurrently on
   a queue. The kernel is laid out so that they cannot.
3. **How to know when a peer is done sending.** Arrival order tells you nothing on EFA. The
   receiver counts.

## Data path

```
              rank 0                                       rank 1
  ┌───────────────────────────────┐          ┌───────────────────────────────┐
  │ host: ibverbs setup, launches │          │ host: ibverbs setup, launches │
  │ one kernel, waits for it      │          │ one kernel, waits for it      │
  └───────────────┬───────────────┘          └───────────────┬───────────────┘
                  │                                          │
  ┌───────────────▼───────────────┐          ┌───────────────▼───────────────┐
  │ GPU kernel, one block per peer│          │ GPU kernel, one block per peer│
  │  build work requests          │          │                               │
  │  place them in the send ring  │   EFA    │                               │
  │  ring the doorbell            │◄────────►│        the same               │
  │  poll both completion queues  │   SRD    │                               │
  └───────────────┬───────────────┘          └───────────────┬───────────────┘
                  │                                          │
   GPU memory: send buffer, receive slots,    The send ring and its doorbell
   completion queue rings                     are device memory mapped into
                                              the GPU's address space
```

Tokens go from GPU memory on one rank to GPU memory on the other. The host never posts a work
request and never polls a completion queue.

### Who does what

| Step | Done by | With |
|---|---|---|
| Open the device, allocate a protection domain | host | `ibv_open_device`, `ibv_alloc_pd` |
| Check what the device can do | host | `efadv_query_device` |
| Create completion queues with their rings in GPU memory | host | `efadv_create_cq` with a DMA-BUF, `efadv_query_cq` |
| Create queue pairs that accept a write without a posted receive | host | `efadv_create_qp_ex`, `ibv_modify_qp` |
| Find the send ring and doorbell and map them into the GPU | host | `efadv_query_qp_wqs`, `cuMemHostRegister` |
| Register the GPU data buffers | host | `ibv_reg_dmabuf_mr` |
| Tell every rank about every other rank | host | a plain TCP exchange (`bootstrap.cpp`) |
| Create address handles | host | `ibv_create_ah`, `efadv_query_ah` |
| Describe each queue to the GPU | host | `efa_cuda_init_qp`, `efa_cuda_init_cq`, then a copy to GPU memory |
| Build, place and publish work requests | **GPU** | `EfaCudaWrBuilder`, `efa_cuda_start_sq_batch`, `efa_cuda_sq_batch_place_wr`, `efa_cuda_flush_sq_wrs` |
| Find and retire completions | **GPU** | `efa_cuda_cq_poll`, `efa_cuda_wc_read_*`, `efa_cuda_cq_pop` |
| Tear down, in a fixed order | host | the reverse of the above |

The DP Direct host library does only the ninth row. It takes rings and doorbells that already
exist and fills in the structure a kernel reads. It has no CUDA dependency.

## The exchange

Every pair of ranks exchanges in two directions, and each direction has two kinds of write. All of
them are RDMA writes with immediate data.

| Direction | Write | Payload | How many |
|---|---|---|---|
| dispatch | count | the number of tokens that follow, 4 bytes carried inside the work request (`set_inline_data`) | 1 |
| dispatch | data | tokens, 4 to a write, named by address and length (`set_sge`) | tokens / 4, rounded up |
| combine | count | the number of results that follow | 1 |
| combine | data | one result per token received | results / 4, rounded up |

The 32 bits of immediate data say what a write is: which of the four kinds, and which rank sent
it (`pack_imm` in `common.h`). A receiver learns about a write only from the completion it
produces, and the immediate data is all that completion carries besides a length.

Receivers post no receive requests. The queue pairs are created with
`EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV`, so an arriving write with immediate data produces a
completion without consuming one.

### Memory layout, and what it costs

Each rank divides its receive memory in advance into one fixed slot per direction and sending
rank. A sender can then work out the remote address for its bytes from its own rank number and
what the receiver published at startup. No message is exchanged to agree on it and the receiver
runs no allocator.

The price is space. Every slot is sized for the most a pair may ever exchange (1024 tokens of
1024 bytes, so 1 MiB), whether or not it is used. With `R` ranks that is `2 × R` MiB of receive
slots per rank, plus `R` MiB of send buffer. This is fine for an example and for small fixed
fan-out. It is the wrong pattern where the worst case is much larger than the usual case.

Dispatch and combine have separate slots because a rank that finishes receiving early starts
sending its results at once. In a shared slot those would overwrite tokens the other side has not
read yet.

## How the kernel is organised

The library's rule (`CUDA/README.md`, "Threading and Concurrency") is that reserving a batch,
ringing the doorbell and retiring completions must be done by one thread at a time per queue,
while placing work requests at different indexes and polling different positions may be done side
by side.

The kernel does not use a lock to follow that rule. It is arranged so that the rule cannot be
broken:

- **One block per peer.** Block `b` owns the queue pair for peer `b` and both of its completion
  queues. No other block touches them.
- **One leader per block.** Thread 0 makes the one-at-a-time calls: `efa_cuda_start_sq_batch`,
  `efa_cuda_flush_sq_wrs`, `efa_cuda_cq_pop`. No other thread calls them.
- **Everyone else works in parallel.** Thread `i` builds one work request and places it at index
  `i` of the batch, and polls position `i` of each completion queue.
- **`__syncthreads()` is the hand-over** between the leader's turn and the workers' turn.

One round of the loop in `run_phase` (`kernels.cu`) is:

1. The leader decides the batch size and reserves it.
2. The workers fill it.
3. The leader rings the doorbell once.
4. All threads look at the send completion queue; the leader retires what is there.
5. All threads look at the receive completion queue; the leader counts and retires.

With three or more ranks a rank drives two or more queue pairs on one device at once, one per
block.

## Completion is found by polling queues

A kernel in this example learns that something finished by finding an entry in a completion queue
with `efa_cuda_cq_poll`. That is the completion interface DP Direct provides.

It is not the only one EFA has. A device can also keep hardware completion counters and write
them straight into GPU memory (`efadv_create_comp_cntr` in rdma-core), and NCCL's EFA device code
tracks completion that way. This example does not use counters, so it does not need a device,
driver or rdma-core that supports them.

Three properties of the completion queue shape the code:

- **Every send produces a completion.** There is no way to ask for fewer. The sender has to retire
  them or its send completion queue fills up.
- **Positions can be looked at in any order but retired only from the front.**
  `efa_cuda_cq_poll(cq, 5)` may find an entry while position 0 is still empty.
  `efa_cuda_cq_pop(cq, n)` retires the first `n`. So the leader retires the longest run of filled
  positions starting at the front, and nothing beyond the first empty one.
- **Arrival order carries no information.** The transport does not keep order. On the test
  hardware, with the count posted first, its completion was seen behind as many as 81 data writes
  that were posted after it.

So the receiver counts. A direction is finished when the count has arrived and the number of data
writes that have arrived is the number the count calls for. A "this is the last one" marker would
not work, because it need not arrive last.

The `-s` option makes each rank post the writes of a direction starting from the middle, and
process each group of arrivals back to front. The result must not change. This shows the code does
not depend on order. It does not make the network reorder anything.

## What the library leaves to you

These are the places where the example has to do something the API does not do for it.

- **Counting outstanding work requests.** Nothing checks whether the send queue has room, and
  writing into a full ring overwrites entries the device has not sent. The leader keeps a count of
  writes posted and not yet completed and never lets it pass the size of the send queue or of the
  send completion queue.
- **Sizing the receiver's completion queue.** A send completes when the write is delivered,
  whether or not the receiver has looked. The sender's count therefore does not protect the
  receiver. Here a pair sends at most 257 writes per direction, so both directions together fit
  the 1024-entry queue even if the receiver polls nothing until the end.
- **One reserve, fill indexes 0 to n-1, one doorbell.** Indexes are relative to a position the
  API does not return, and reserving can itself ring the doorbell for what is already in the
  ring. The leader reserves before any worker starts and never reserves twice without a doorbell
  in between.
- **Agreeing on structure sizes.** The host sizes the queue descriptions from
  `efa_cuda_get_qp_size` and the kernel indexes them by `sizeof`. The first kernel
  (`check_queues_kernel`) compares the two and calls `efa_cuda_is_qp_compatible` and
  `efa_cuda_is_cq_compatible` before anything is sent.
- **Giving up.** A kernel cannot read a clock. Every wait is bounded by a number of rounds, and a
  rank that gives up says which peer it was waiting for.
- **Errors.** The device reports a failed work request as a completion with an error code. The
  kernel records the code and the request id, posts nothing more to that peer, retires what is
  outstanding and returns. It does not retry.

## Requirements

- Two or more ranks. They can be on different instances or share one instance that has two GPUs.
- An EFA device that reports RDMA write and unsolicited write receive.
- An NVIDIA GPU that can export its memory as a DMA-BUF, with the NVIDIA driver loaded with
  `NVreg_RegistryDwords="PeerMappingOverride=1"`. Without that setting, mapping the send ring into
  the GPU fails and the program says so.
- rdma-core v59.0 or newer for `efadv_query_qp_wqs` and `efadv_query_cq`. A current AWS EFA
  installer provides it.
- A CUDA toolkit with `nvcc`, found on `PATH` or under `CUDA_HOME` (default `/usr/local/cuda`).
- A security group that allows all traffic from itself **and to itself**. The default outbound
  rule that allows everything to `0.0.0.0/0` is not enough for EFA traffic. Without the outbound
  rule that names the group, plain RDMA writes still complete, but a write with immediate data
  never completes on either side and no error is reported.

`capcheck` tests the device and GPU requirements in about a second and needs no peer:

```
$ ./build/capcheck
```

It prints one line per check and exits 0 when all pass. Run it first on a new machine. To test the
network between two instances before running the example, `fi_pingpong -p efa -e rdm` from
libfabric is the quickest check.

## Build

From `CUDA/`:

```
$ make examples
```

or from this directory, `make`. Either builds the DP Direct host library first. What gets built
depends on the machine: the two unit tests always, `capcheck` where the EFA headers and a CUDA
toolkit are present, and `alltoall` where `nvcc` is present as well. `make test` builds and runs
only the unit tests and works on a machine with no GPU.

## Run

```
alltoall -r <rank> -n <ranks> [-H <rank-0-host>] [-p <port>] [-d <efa-device>] [-g <gpu-index>] [-s]
```

Start one process per rank, in any order, all with the same `-n`. Rank 0 listens on the port
(default 18515); the others connect to it at the address given with `-H`.

Two instances, one rank each:

```
first$  ./build/alltoall -r 0 -n 2
second$ ./build/alltoall -r 1 -n 2 -H <address of first>
```

One instance, two GPUs:

```
$ ./build/alltoall -r 0 -n 2 -g 0 &
$ ./build/alltoall -r 1 -n 2 -g 1
```

Each rank prints its setup, then one checked line per step and peer, then `PASS` or `FAIL`. The
exit status is 0 for `PASS`. From a four-rank run:

```
rank 3 -> rank 2, dispatch: [ ok ] 318 tokens: 81 of 81 writes posted with 11 doorbells (largest batch 8, at most 74 outstanding), 81 completed
rank 3 <- rank 2, dispatch: [ ok ] count arrived and says 1024 tokens (want 1024); 256 of 256 data writes arrived, 0 of them before the count; 468 rounds
rank 3 <- rank 2, dispatch: [ ok ] all 1048576 B that arrived are what was due
rank 3 -> rank 2, combine: [ ok ] 1024 tokens: 257 of 257 writes posted with 33 doorbells (largest batch 8, at most 64 outstanding), 257 completed
rank 3 <- rank 2, combine: [ ok ] count arrived and says 318 tokens (want 318); 80 of 80 data writes arrived, 0 of them before the count; 45 rounds
rank 3 <- rank 2, combine: [ ok ] all 325632 B that arrived are what was due
rank 3: PASS
```

The program runs three kernels in turn:

1. `check_queues_kernel` reads back what the host uploaded.
2. `ping_kernel` sends one write to each peer from a single thread. It is the shortest complete
   use of the API: build, place, ring, poll, retire. Read it first.
3. `exchange_kernel` does the dispatch and combine described above.

The token counts are a fixed function of the two rank numbers. Every rank has one peer it sends a
full slot to and, from three ranks up, one peer it sends nothing to but the count.

## What has been run, and what has not

Run on two instances with H200 GPUs and one EFA device each (EFA driver 3.4.0, rdma-core 65.0),
with two ranks (one per instance) and with four ranks (two per instance): all three kernels, with
and without `-s`, every rank `PASS`. Each check was also seen to fail when it should: a write
aimed at the wrong address, a rank that sends one write too few, a result computed differently on
one side, and a write with a wrong remote key (reported as error 7, bad remote address, with the
request id of the write).

Not run, or run without the case occurring:

- Any other instance or GPU type, more than four ranks, or more than one EFA device per instance.
- Devices that cannot place a completion queue ring in GPU memory. `a2a_cq_create` can place the
  ring in host memory for them, but a kernel polling such a ring did not work in one attempt on
  the test hardware. Treat that path as untested.
- A completion found behind an empty position. The rule about retiring only from the front is in
  the code, but no run produced the situation.
- An error reported for an arriving write, and a work request that could not be built.
- A queue overflowing because nothing counted. It was not provoked on purpose.

## Where this example stops

This is the readable path, not the fast one.

- **The batch helpers.** `efa_cuda_start_sq_batch`, `efa_cuda_sq_batch_place_wr` and
  `efa_cuda_flush_sq_wrs` keep the code short. To use them safely the kernel stops all 32 threads
  at a `__syncthreads()` six times per round, for a batch of at most 8 writes. Code that sends at
  a high rate does not have to use them. NCCL's EFA device code
  (`src/include/nccl_device/gin/efa_gda/gin_efa_gda.h` in `NVIDIA/nccl`) reserves, writes and
  publishes ring entries itself. Read it next if throughput is what you need.
- **Completion counters.** See above: the example polls completion queues and does not show the
  counter-based style.
- **Processing hints.** `EfaCudaWrBuilder::set_processing_hints` exists and the example does not
  call it.
- **One thread polls one position.** A block looks at 32 positions per round whatever the load.
- **Sizes are fixed at build time** (`common.h`), and so is the limit of 256 ranks, which comes
  from the 8 bits the immediate data gives to the sending rank.
- **No performance numbers.** Nothing here was measured for speed.

## Files

| File | What is in it |
|---|---|
| `common.h` | Layout of the receive slots and send buffer, packing of the immediate data, and the record ranks exchange at startup. Included by host and device code. |
| `host_setup.h`, `host_setup.cpp` | Everything done with ibverbs and the CUDA driver API, the calls into the DP Direct host library, and teardown. |
| `bootstrap.h`, `bootstrap.cpp` | The startup exchange over TCP. No ibverbs, no CUDA. |
| `kernels.h`, `kernels.cu` | The three kernels and the host functions that launch them. |
| `main.cpp` | One rank: setup, the three kernels, the checks, teardown. |
| `capcheck.cpp` | The requirement check. |
| `common_test.cpp`, `bootstrap_test.cpp` | Unit tests that need neither a GPU nor an EFA device. |
