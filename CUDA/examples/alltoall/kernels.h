// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#ifndef EFA_ALLTOALL_KERNELS_H
#define EFA_ALLTOALL_KERNELS_H

#include <stdint.h>

#include "common.h"

/*
 * The GPU side of the example. Each function here launches a kernel and waits
 * for it; the kernels themselves are in kernels.cu. They run in the GPU
 * context that a2a_gpu_init() made current.
 */

/* The sizes of one peer's queues, as a kernel read them from the queue descriptions. */
struct a2a_queue_geometry {
	uint32_t sq_entries;
	uint32_t sq_entry_bytes;
	uint32_t sq_max_batch;       /* most work requests one doorbell may cover */
	uint32_t sq_max_inline_data;
	uint32_t send_cq_entries;
	uint32_t send_cq_entry_bytes;
	uint32_t recv_cq_entries;
	uint32_t recv_cq_entry_bytes;
};

/*
 * First contact: have the GPU look at every queue description the host
 * uploaded, say whether the device code can use it, and read the queue sizes
 * back. This moves no data. It is the device code's half of the version
 * handshake, and it is called once, at startup, because the answer cannot
 * change afterwards.
 *
 * `geometry` must have room for `nranks` entries. Entry i is filled with what
 * the GPU read for the queues of rank i; the entry for `rank` itself is zero.
 * Comparing it with what the host set is the caller's job: if they differ, the
 * descriptions did not cross to the GPU intact and nothing later can work.
 *
 * Returns 0 when every description is usable, and a negative errno value
 * otherwise, after printing which one is not.
 */
int a2a_gpu_check_queues(const struct a2a_gpu_queues *queues, uint32_t rank, uint32_t nranks,
			 struct a2a_queue_geometry *geometry);

#endif
