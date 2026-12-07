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

/* Threads in the block that serves one peer: one leader and its workers. */
#define A2A_BLOCK_THREADS 32

/*
 * How many tokens rank `src` sends rank `dst`. Every rank computes this for
 * the pairs it sends on. A receiver is never told it in advance and learns it
 * from the count the sender writes; the host uses it afterwards to check what
 * the GPU learned.
 */
uint32_t a2a_token_count(uint32_t src, uint32_t dst, uint32_t nranks);

/* How one direction of the exchange with one peer went, as the kernel saw it. */
struct a2a_phase_result {
	uint64_t rounds;            /* times round the post-and-poll loop */
	uint64_t send_error_req_id; /* the request id of the first send that failed */
	uint32_t writes_wanted;     /* one for the count, plus the data writes */
	uint32_t writes_posted;
	uint32_t doorbells;         /* batches flushed */
	uint32_t largest_batch;
	uint32_t max_outstanding;   /* most writes ever posted and not yet completed */
	uint32_t send_completed;
	uint32_t send_error;        /* the device's error code for that send; 0 is none */
	uint32_t place_error;       /* a work request could not be built or placed */
	uint32_t count_arrived;     /* the peer's count has arrived */
	uint32_t tokens_expected;   /* what it said; meaningful once count_arrived is set */
	uint32_t data_writes_arrived;
	uint32_t data_before_count; /* of those, how many were counted before the count came */
	uint32_t recv_error;        /* the device's error code for the first failed arrival */
	uint32_t timed_out;         /* gave up after job->round_limit rounds */
	uint32_t payload_checked;   /* the kernel compared what arrived with what was due */
	uint32_t payload_bad_bytes; /* how many bytes differ */
	uint32_t payload_first_bad; /* offset of the first of them in the peer's slot */
};

/*
 * The exchange. For every peer, one kernel block of A2A_BLOCK_THREADS threads
 * does two things in turn.
 *
 * Dispatch: it sends that peer a2a_token_count() tokens and receives the
 * peer's tokens. Combine: it works on the tokens it received and sends the
 * results back, as many as came, and receives the results for its own.
 *
 * Sending, in either direction: first one write whose payload is the token
 * count, carried inside the work request, then the tokens,
 * A2A_TOKENS_PER_WRITE to a write, in batches of at most as many writes as
 * the device takes per doorbell.
 *
 * Receiving: arrivals are counted. A direction is finished when the block has
 * the peer's count for it and as many data writes as the count calls for, in
 * whatever order they came. The block then compares every byte that arrived
 * with what was due: the peer's tokens after the dispatch, and after the
 * combine the result for each token this rank sent.
 *
 * With job->scramble set, the block goes out of its way to do things out of
 * order: it posts the writes of a direction starting from the middle, so the
 * count is neither first nor last, and it processes each group of arrivals
 * back to front. The outcome must be the same. This shows that nothing
 * depends on order; it does not make the network reorder anything.
 *
 * `results` has job->nranks * A2A_NUM_DIRS elements; the two for peer i are
 * results[i * A2A_NUM_DIRS + direction], and those of job->rank are left
 * zeroed. A combine that never started, because the dispatch failed, is left
 * zeroed too. Returns 0 when the kernel ran, whatever it found, and a
 * negative errno value when it could not be run.
 */
int a2a_gpu_exchange(const struct a2a_gpu_job *job, struct a2a_phase_result *results);

#endif
