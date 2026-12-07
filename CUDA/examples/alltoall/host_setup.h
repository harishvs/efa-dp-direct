// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#ifndef EFA_ALLTOALL_HOST_SETUP_H
#define EFA_ALLTOALL_HOST_SETUP_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include <infiniband/efadv.h>
#include <infiniband/verbs.h>

#include "common.h"
#include "efa_cuda_dp.h"

/*
 * Host-side setup. Everything here runs on the CPU, once, before any data
 * moves: it creates the resources the GPU will drive and then stays off the
 * data path. It uses ibverbs and the EFA extension calls in efadv.h directly.
 */

/* An opened EFA device and what it reported about itself. */
struct a2a_device {
	struct ibv_context *ctx;
	struct ibv_pd *pd;
	struct efadv_device_attr attr;
	union ibv_gid gid;
	char name[64];
};

/*
 * Open an EFA device and allocate a protection domain on it. `name` selects a
 * device by its ibverbs name; NULL takes the first EFA device found. Returns 0
 * or a negative errno value, and prints the reason for a failure to stderr.
 */
int a2a_device_open(struct a2a_device *dev, const char *name);
void a2a_device_close(struct a2a_device *dev);

/*
 * Check that the device can do what the example needs: RDMA write, and
 * delivery of a write-with-immediate without a posted receive. Prints one line
 * per check to `out` and returns the number of checks that failed.
 */
int a2a_device_check_caps(const struct a2a_device *dev, FILE *out);

/*
 * Make one GPU usable from this thread. Everything below that touches GPU
 * memory needs it. The GPU's primary context is used, which is the context
 * the CUDA runtime also uses, so kernels launched later see the same memory.
 */
int a2a_gpu_init(int gpu_index);
void a2a_gpu_fini(void);

/*
 * A block of GPU memory that the EFA device can also reach. `dmabuf_fd` is a
 * DMA-BUF descriptor for the whole block, which is how the kernel is told
 * about GPU memory when a queue or a memory region is placed in it.
 */
struct a2a_gpu_buf {
	uint64_t addr;  /* device address, usable in a kernel */
	uint64_t bytes; /* rounded up to the GPU's allocation granularity */
	int dmabuf_fd;
};

/* Allocates zeroed GPU memory. Returns 0 or a negative errno value. */
int a2a_gpu_buf_alloc(struct a2a_gpu_buf *buf, uint64_t bytes);
void a2a_gpu_buf_free(struct a2a_gpu_buf *buf);

/*
 * A completion queue and where its ring lives. The GPU polls the ring
 * directly, so the host never reads it.
 */
struct a2a_cq {
	struct ibv_cq_ex *cq;
	struct a2a_gpu_buf mem; /* backs the ring when in_gpu_memory is set */
	uint8_t *buffer;        /* the ring: a device address or a host pointer */
	uint32_t num_entries;
	uint32_t entry_size;
	bool in_gpu_memory;
};

/*
 * Create a completion queue with room for `depth` entries (a power of two).
 *
 * With `in_gpu_memory` the ring is placed in GPU memory allocated here, which
 * needs a device that reports EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF.
 * Without it the device driver allocates the ring in host memory and `buffer`
 * is the host pointer to it.
 *
 * Returns 0 or a negative errno value.
 */
int a2a_cq_create(const struct a2a_device *dev, struct a2a_cq *cq, uint32_t depth,
		  bool in_gpu_memory);
void a2a_cq_destroy(struct a2a_cq *cq);

/*
 * A queue pair, ready to send. One is created per peer, with its own pair of
 * completion queues.
 */
struct a2a_qp {
	struct ibv_qp *qp;
	uint32_t qp_num;

	/* Filled by a2a_qp_map_to_gpu(). */
	struct efadv_wq_attr sq; /* host view of the send ring and its doorbell */
	struct efadv_wq_attr rq; /* host view of the receive ring; never used by the GPU */
	uint8_t *sq_buffer_gpu;    /* device address of the send ring */
	uint32_t *sq_doorbell_gpu; /* device address of the send doorbell */
};

/*
 * A qkey is a number a sender must quote to reach a queue pair. Picking it at
 * random means a process left over from an earlier run, which still knows the
 * old one, cannot reach a new queue pair by accident. Returns 0 on failure.
 */
uint32_t a2a_random_qkey(void);

/*
 * Create a queue pair with room for `sq_depth` outstanding sends (a power of
 * two), give it `qkey`, and move it to the ready-to-send state.
 *
 * The queue pair is created so that an arriving write-with-immediate is
 * reported without consuming a posted receive. The example relies on that and
 * never posts one. It is also created with inline data allowed on an RDMA
 * write, which the example uses to send small counts without a buffer.
 *
 * Returns 0 or a negative errno value.
 */
int a2a_qp_create(const struct a2a_device *dev, struct a2a_qp *qp, struct a2a_cq *send_cq,
		  struct a2a_cq *recv_cq, uint32_t sq_depth, uint32_t qkey);

/*
 * Ask the device where the queue pair's rings and doorbells are, then make the
 * two the GPU writes to reachable from a kernel: the send ring and the send
 * doorbell. Both are registers on the network device, not ordinary memory, so
 * this needs the NVIDIA driver setting named in the error message it prints.
 *
 * Returns 0 or a negative errno value. The mapping must be undone before the
 * queue pair is destroyed; a2a_qp_destroy() does so if the caller has not.
 */
int a2a_qp_map_to_gpu(const struct a2a_device *dev, struct a2a_qp *qp);
void a2a_qp_unmap_from_gpu(struct a2a_qp *qp);
void a2a_qp_destroy(struct a2a_qp *qp);

/* A block of GPU memory registered with the device as a memory region. */
struct a2a_region {
	struct a2a_gpu_buf mem;
	struct ibv_mr *mr; /* mr->lkey for local use, mr->rkey for a peer writing here */
};

/*
 * The three data buffers of one rank, laid out by the helpers in common.h:
 * where peers write tokens, where peers write token counts, and where this
 * rank stages what it sends.
 */
struct a2a_buffers {
	struct a2a_region recv_slots; /* peers may write here */
	struct a2a_region recv_meta;  /* peers may write here */
	struct a2a_region send_buf;   /* local only */
};

/*
 * Allocate the buffers in GPU memory for `nranks` ranks and register each with
 * the device through its DMA-BUF descriptor. Returns 0 or a negative errno.
 */
int a2a_buffers_create(const struct a2a_device *dev, struct a2a_buffers *bufs, uint32_t nranks);
void a2a_buffers_destroy(struct a2a_buffers *bufs);

/*
 * Open the DP Direct host library for a given version of the device code.
 *
 * The library fills in structures that a kernel later reads, and their layout
 * depends on the version the kernel was compiled against. So the version
 * passed here must be the one from the device headers the kernels include,
 * which is what EFA_CUDA_DP_VERSION_* in efa_cuda_dp_version.h gives. Returns
 * NULL, after printing why, when the library cannot serve that version.
 */
struct efa_cuda_host_context *a2a_dp_open(int major, int minor, int subminor);

#define A2A_SQ_DEPTH 1024
#define A2A_CQ_DEPTH 1024

/* What one rank holds for one other rank. */
struct a2a_peer {
	struct a2a_cq send_cq;
	struct a2a_cq recv_cq;
	struct a2a_qp qp;
	struct ibv_ah *ah;
	uint16_t ah_num; /* the number a work request names the peer by; local to this rank */
};

/*
 * The queue descriptions a kernel works from, in GPU memory. Each is an array
 * with one element per rank, indexed by peer rank; the element for this rank
 * itself is zero. The element types are the DP Direct device types
 * (struct efa_cuda_qp and struct efa_cuda_cq), whose sizes the host learns
 * from the library instead of from a header.
 */
struct a2a_gpu_queues {
	uint64_t qps;      /* device address of nranks queue pair structures */
	uint64_t send_cqs; /* device address of nranks completion queue structures */
	uint64_t recv_cqs; /* likewise */
	uint32_t qp_bytes; /* size of one queue pair structure */
	uint32_t cq_bytes; /* size of one completion queue structure */
};

/* Everything one rank sets up on the host before the GPU takes over. */
struct a2a_rank {
	uint32_t rank;
	uint32_t nranks;
	uint32_t qkey;           /* shared by all of this rank's queue pairs */
	bool gpu_ready;
	struct efa_cuda_host_context *dp; /* the DP Direct host library, at the device code's version */
	struct a2a_device dev;
	struct a2a_buffers bufs;
	struct a2a_peer *peer;   /* nranks entries; the entry for this rank itself is unused */
	struct peer_info *info;  /* nranks entries, one per rank, after the startup exchange */
	struct a2a_gpu_queues gpu; /* what the kernels are handed */
};

/*
 * Set up one rank: open the device, create the buffers and one queue pair per
 * peer, swap addresses with every other rank over TCP (see bootstrap.h),
 * create an address handle for each peer, and copy the queue descriptions the
 * kernels need into GPU memory. `device_name` may be NULL.
 *
 * Returns 0 or a negative errno value. On failure everything is torn down.
 */
int a2a_rank_setup(struct a2a_rank *r, uint32_t rank, uint32_t nranks, const char *device_name,
		   int gpu_index, const char *root_host, uint16_t port);

/*
 * a2a_rank_teardown() undoes the setup in the reverse order, and that order
 * matters in three places: the GPU's view of a send ring goes before its
 * queue pair, a memory registration goes before the GPU memory it covers, and
 * a completion queue goes before the GPU memory its ring is in.
 */
void a2a_rank_teardown(struct a2a_rank *r);

#endif
