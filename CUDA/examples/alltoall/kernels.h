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

/* How one exchange with one peer went, as the kernel saw it. */
struct a2a_ping_result {
	uint64_t send_req_id;      /* the request id read from the send completion */
	uint64_t polls;            /* how many times the kernel looked at a completion queue */
	uint32_t send_completed;
	uint32_t send_error;       /* the device's error code for the send; 0 is success */
	uint32_t recv_completed;
	uint32_t recv_error;
	uint32_t recv_is_write_imm; /* the completion is an arriving write with immediate data */
	uint32_t recv_unsolicited;  /* and it consumed no posted receive */
	uint32_t recv_imm;
	uint32_t recv_bytes;
	uint32_t payload_checked;  /* the kernel compared the token in its receive slot */
	uint32_t payload_bad_bytes; /* how many of its bytes are not what the peer sends */
	uint32_t payload_first_bad; /* offset of the first such byte */
};

/* The request id the ping gives its one work request to peer `peer`. */
#define A2A_PING_REQ_ID(peer) (UINT64_C(0xa2a0000000000000) | (peer))

/*
 * The smallest data exchange. For every peer, one kernel block sends one token
 * (A2A_TOKEN_BYTES) to that peer with a single RDMA write with immediate data,
 * built and posted on the GPU, then waits for two completions: its own send,
 * and the write the peer sent the other way. It then reads the token out of
 * the slot it keeps for that peer and compares every byte with what the peer
 * sends, which is the check that the peer computed the right address. The host
 * does nothing while the kernel runs.
 *
 * `results` must have room for job->nranks entries; entry i describes the
 * exchange with rank i. The kernel gives up after a bounded number of polls,
 * so a peer that never sends shows up as recv_completed == 0, not as a hang.
 *
 * Returns 0 when the kernel ran, whatever it found, and a negative errno
 * value when it could not be run.
 */
int a2a_gpu_ping(const struct a2a_gpu_job *job, struct a2a_ping_result *results);

/* More writes to each peer than its send queue or completion queues hold. */
#define A2A_BURST_WRITES 4096

/* How a burst to and from one peer went, as the kernel saw it. */
struct a2a_burst_result {
	uint64_t iterations;      /* times round the post-and-poll loop */
	uint64_t held_back;       /* of those, how often the limit stopped a post */
	uint64_t recv_step_sum;   /* sum of the step numbers of the writes that arrived */
	uint32_t limit;           /* most writes allowed to be posted and not yet completed */
	uint32_t max_outstanding; /* most that ever were */
	uint32_t sent;
	uint32_t send_completed;
	uint32_t send_errors;
	uint32_t received;
	uint32_t recv_errors;
};

/*
 * Send A2A_BURST_WRITES one-token writes to every peer, one per doorbell, and
 * receive as many from it. This is more than the send queue has entries, so
 * it only works if the kernel keeps count: the library does not track how
 * many work requests are posted and not yet completed, and posting into a
 * full queue overwrites entries the device has not sent yet. Every write also
 * produces a send completion that has to be retired, or the completion queue
 * fills up the same way.
 *
 * Write number i carries i as the step in its immediate data, so the sum of
 * the steps received tells the host that each write arrived once.
 *
 * Returns 0 when the kernel ran, whatever it found, and a negative errno
 * value when it could not be run.
 */
int a2a_gpu_burst(const struct a2a_gpu_job *job, struct a2a_burst_result *results);

#endif
