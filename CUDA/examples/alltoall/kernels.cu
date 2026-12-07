// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#include <cerrno>
#include <cstdio>

#include <cuda_runtime.h>

#include "efa_cuda_dp_impl.cuh"

#include "kernels.h"

/* What the GPU found for the queues of one peer. */
struct queue_report {
	uint32_t qp_usable;
	uint32_t send_cq_usable;
	uint32_t recv_cq_usable;
	struct a2a_queue_geometry geometry;
};

/* One block per rank; the block whose index is this rank has no queues and does nothing. */
__global__ void check_queues_kernel(efa_cuda_qp *qps, efa_cuda_cq *send_cqs, efa_cuda_cq *recv_cqs,
				    uint32_t rank, struct queue_report *report)
{
	uint32_t peer = blockIdx.x;

	if (peer == rank)
		return;

	report[peer].qp_usable = efa_cuda_is_qp_compatible(&qps[peer]);
	report[peer].send_cq_usable = efa_cuda_is_cq_compatible(&send_cqs[peer]);
	report[peer].recv_cq_usable = efa_cuda_is_cq_compatible(&recv_cqs[peer]);

	report[peer].geometry.sq_entries = qps[peer].sq.wq.max_wqes;
	report[peer].geometry.sq_entry_bytes = qps[peer].sq.wr_ctx.wqe_size;
	report[peer].geometry.sq_max_batch = qps[peer].sq.wq.max_batch;
	report[peer].geometry.sq_max_inline_data = qps[peer].sq.wr_ctx.max_inline_data;
	report[peer].geometry.send_cq_entries = send_cqs[peer].num_entries;
	report[peer].geometry.send_cq_entry_bytes = send_cqs[peer].entry_size;
	report[peer].geometry.recv_cq_entries = recv_cqs[peer].num_entries;
	report[peer].geometry.recv_cq_entry_bytes = recv_cqs[peer].entry_size;
}

/*
 * Byte `i` of the token that rank `src` sends to rank `dst`. Both ends compute
 * it, so the receiver can tell a correct payload from a misplaced one.
 */
__host__ __device__ static inline uint8_t ping_byte(uint32_t src, uint32_t dst, uint32_t i)
{
	return (uint8_t)(src * 31 + dst * 17 + i * 7 + 1);
}

/*
 * Look at the front of a completion queue until something is there, or give
 * up. A kernel cannot read a clock, so the wait is bounded by counting polls.
 */
__device__ static void *wait_for_completion(efa_cuda_cq *cq, uint64_t *polls, uint64_t limit)
{
	void *wc = NULL;

	while (!wc && *polls < limit) {
		wc = efa_cuda_cq_poll(cq, 0);
		(*polls)++;
	}
	return wc;
}

/*
 * One block per peer, one thread per block. Everything a queue requires to be
 * done by one thread at a time is, because each block owns its peer's queue
 * pair and both of its completion queues.
 */
__global__ void ping_kernel(struct a2a_gpu_job job, struct a2a_ping_result *results)
{
	uint32_t peer = blockIdx.x;
	efa_cuda_qp *qp = &((efa_cuda_qp *)job.queues.qps)[peer];
	efa_cuda_cq *send_cq = &((efa_cuda_cq *)job.queues.send_cqs)[peer];
	efa_cuda_cq *recv_cq = &((efa_cuda_cq *)job.queues.recv_cqs)[peer];
	const struct a2a_route *route = &((const struct a2a_route *)job.routes)[peer];
	struct a2a_ping_result *res = &results[peer];
	uint8_t *token = (uint8_t *)job.send_buf + a2a_send_slot_offset(peer);
	/* Room for the larger of the two send entry sizes, aligned for 8-byte copies. */
	uint64_t wr[sizeof(struct efa_io_tx_wqe_128) / sizeof(uint64_t)];
	uint64_t polls = 0;
	void *wc;

	if (peer == job.rank)
		return;

	for (uint32_t i = 0; i < A2A_TOKEN_BYTES; i++)
		token[i] = ping_byte(job.rank, peer, i);

	/*
	 * Build: an RDMA write from this rank's send slot for the peer to the
	 * slot the peer keeps for this rank. The address is plain arithmetic on
	 * what the peer published at startup; nothing is asked of the peer.
	 */
	EfaCudaWrBuilder builder(&qp->sq.wr_ctx, (uint8_t *)wr);

	builder.init_rdma_write_imm(A2A_PING_REQ_ID(peer), route->recv_slots_rkey,
				    route->recv_slots_addr +
					    a2a_recv_slot_offset(A2A_DIR_DISPATCH, job.rank, job.nranks),
				    pack_imm(0, job.rank, A2A_KIND_DISPATCH_DATA));
	builder.set_sge(job.send_buf_lkey, (uint64_t)token, A2A_TOKEN_BYTES);
	builder.set_remote(route->ah_num, route->qp_num, route->qkey);

	/* Place it in the send ring, then ring the doorbell. */
	efa_cuda_start_sq_batch(qp, 1);
	efa_cuda_sq_batch_place_wr(qp, 0, wr);
	efa_cuda_flush_sq_wrs(qp);

	/* Poll for the send's completion and retire it. */
	wc = wait_for_completion(send_cq, &polls, job.poll_limit);
	if (wc) {
		res->send_completed = 1;
		res->send_error = efa_cuda_wc_read_vendor_err(wc);
		res->send_req_id = efa_cuda_wc_read_req_id(wc);
		efa_cuda_cq_pop(send_cq, 1);
	}

	/* Poll for the write the peer sent the other way. */
	wc = wait_for_completion(recv_cq, &polls, 2 * job.poll_limit);
	if (wc) {
		res->recv_completed = 1;
		res->recv_error = efa_cuda_wc_read_vendor_err(wc);
		res->recv_is_write_imm =
			efa_cuda_wc_read_opcode(wc) == EFA_CUDA_WC_RECV_RDMA_WITH_IMM;
		res->recv_unsolicited = efa_cuda_wc_is_unsolicited(wc);
		res->recv_imm = efa_cuda_wc_read_imm_data(wc);
		res->recv_bytes = efa_cuda_wc_read_byte_len(wc);
		efa_cuda_cq_pop(recv_cq, 1);

		/*
		 * The completion says a write arrived, not where. The peer aimed
		 * at the slot this rank keeps for it, so look there.
		 */
		const uint8_t *got = (const uint8_t *)job.recv_slots +
				     a2a_recv_slot_offset(A2A_DIR_DISPATCH, peer, job.nranks);

		res->payload_checked = 1;
		for (uint32_t i = A2A_TOKEN_BYTES; i-- > 0;) {
			if (got[i] != ping_byte(peer, job.rank, i)) {
				res->payload_bad_bytes++;
				res->payload_first_bad = i;
			}
		}
	}
	res->polls = polls;
}

__host__ __device__ static inline uint32_t token_count(uint32_t src, uint32_t dst, uint32_t nranks)
{
	/* Two fixed cases so that every run has a full slot and, from 3 ranks up, an empty one. */
	if (dst == (src + 1) % nranks)
		return A2A_MAX_TOKENS_PER_PAIR;
	if (dst == (src + 2) % nranks)
		return 0;
	return (src * 2654435761u + dst * 40503u) % (A2A_MAX_TOKENS_PER_PAIR + 1);
}

uint32_t a2a_token_count(uint32_t src, uint32_t dst, uint32_t nranks)
{
	return token_count(src, dst, nranks);
}

/* Byte `i` of token `t` that rank `src` sends rank `dst`. */
__host__ __device__ static inline uint8_t token_byte(uint32_t src, uint32_t dst, uint32_t t,
						      uint32_t i)
{
	return (uint8_t)(src * 31 + dst * 17 + t * 13 + i * 7 + 1);
}

/* What the threads of one block tell each other between two __syncthreads(). */
struct block_shared {
	uint32_t batch;      /* writes in the batch the leader reserved, 0 for none */
	uint32_t first;      /* number of the first write in it */
	uint32_t done;       /* the leader's decision to leave the loop */
	uint32_t failed;     /* and whether that is because the phase failed */
	uint32_t tokens;     /* how many tokens the combine sends back */
	uint32_t place_error;
	/* What each thread found at its position of a completion queue. */
	uint8_t pending[A2A_BLOCK_THREADS];
	uint32_t error[A2A_BLOCK_THREADS];
	uint32_t imm[A2A_BLOCK_THREADS];
	uint64_t req_id[A2A_BLOCK_THREADS];
	/* What each thread found wrong in its share of a slot. */
	uint32_t bad_bytes[A2A_BLOCK_THREADS];
	uint32_t first_bad[A2A_BLOCK_THREADS];
};

/* How many positions, counted from the front, hold a completion. */
__device__ static uint32_t pending_prefix(const struct block_shared *s)
{
	uint32_t n = 0;

	while (n < A2A_BLOCK_THREADS && s->pending[n])
		n++;
	return n;
}

/* What the stand-in for the expert computation does to each byte of a token. */
__host__ __device__ static inline uint8_t expert_byte(uint8_t in)
{
	return in ^ 0xa5;
}

/*
 * Build write number `w` of this rank's writes to `peer` in direction `dir`,
 * in `wr`. Number 0 is the count; number k > 0 carries the k-th group of
 * tokens.
 */
__device__ static int build_write(const struct a2a_gpu_job *job, efa_cuda_qp *qp,
				  const struct a2a_route *route, uint32_t peer, uint32_t dir,
				  uint32_t w, uint32_t tokens, uint8_t *wr)
{
	EfaCudaWrBuilder builder(&qp->sq.wr_ctx, wr);
	uint64_t req_id = ((uint64_t)dir << 32) | w;
	int ret;

	if (w == 0) {
		/* Four bytes: small enough to travel inside the work request. */
		ret = builder.init_rdma_write_imm(
			req_id, route->recv_meta_rkey,
			route->recv_meta_addr + a2a_recv_meta_offset(dir, job->rank, job->nranks),
			pack_imm(0, job->rank, a2a_meta_kind(dir)));
		if (ret == 0)
			ret = builder.set_inline_data(&tokens, sizeof(tokens));
	} else {
		/* Tokens: the work request names where they are and the device fetches them. */
		uint32_t first_token = (w - 1) * A2A_TOKENS_PER_WRITE;
		uint32_t n = min(tokens - first_token, (uint32_t)A2A_TOKENS_PER_WRITE);
		uint64_t offset = (uint64_t)first_token * A2A_TOKEN_BYTES;

		ret = builder.init_rdma_write_imm(
			req_id, route->recv_slots_rkey,
			route->recv_slots_addr +
				a2a_recv_slot_offset(dir, job->rank, job->nranks) + offset,
			pack_imm(0, job->rank, a2a_data_kind(dir)));
		if (ret == 0)
			ret = builder.set_sge(job->send_buf_lkey,
					      job->send_buf + a2a_send_slot_offset(peer) + offset,
					      n * A2A_TOKEN_BYTES);
	}
	builder.set_remote(route->ah_num, route->qp_num, route->qkey);
	return ret;
}

/*
 * What has arrived from the peer, per direction. It outlives a phase on
 * purpose: a peer that is done with its dispatch starts its combine at once,
 * so combine writes can arrive while this block is still in its dispatch
 * phase, and they have to be counted when they are seen.
 */
struct arrivals {
	uint32_t count_arrived[A2A_NUM_DIRS];
	uint32_t tokens_expected[A2A_NUM_DIRS];
	uint32_t data_writes[A2A_NUM_DIRS];
	uint32_t data_before_count[A2A_NUM_DIRS];
	uint32_t error; /* the device's error code for the first failed arrival */
};

/*
 * One direction of the exchange with one peer: send `tokens` tokens from this
 * rank's send slot for the peer, and wait until everything the peer sends in
 * the same direction has arrived. Called by every thread of the block.
 * Returns nonzero, to every thread alike, when the phase failed.
 *
 * The calls that a queue wants made by one thread at a time (reserve a batch,
 * ring the doorbell, retire completions) are made by thread 0, the leader,
 * and only by it. The other threads do what is safe to do side by side: build
 * a work request and place it at their own index of the batch, and look at
 * their own position of a completion queue. The __syncthreads() calls are the
 * hand-overs between the two. `rx` and `res` are the leader's.
 */
__device__ static uint32_t run_phase(const struct a2a_gpu_job *job, struct block_shared *s,
				     uint32_t peer, uint32_t dir, uint32_t tokens,
				     struct arrivals *rx, struct a2a_phase_result *res)
{
	uint32_t tid = threadIdx.x;
	bool leader = tid == 0;
	efa_cuda_qp *qp = &((efa_cuda_qp *)job->queues.qps)[peer];
	efa_cuda_cq *send_cq = &((efa_cuda_cq *)job->queues.send_cqs)[peer];
	efa_cuda_cq *recv_cq = &((efa_cuda_cq *)job->queues.recv_cqs)[peer];
	const struct a2a_route *route = &((const struct a2a_route *)job->routes)[peer];
	uint64_t wr[sizeof(struct efa_io_tx_wqe_128) / sizeof(uint64_t)];
	uint32_t outstanding = 0; /* posted, send completion not yet retired */
	const uint32_t limit = min(qp->sq.wq.max_wqes, send_cq->num_entries);
	const uint32_t max_batch = min(qp->sq.wq.max_batch, (uint32_t)A2A_BLOCK_THREADS);
	void *wc;

	const uint32_t wanted = 1 + a2a_data_writes(tokens);
	/*
	 * The writes of a direction may be posted in any order. Normally that
	 * is count first. Scrambled, it starts from the middle, at a place
	 * that depends on the rank, and wraps round.
	 */
	const uint32_t first_write = job->scramble ? (wanted / 2 + job->rank) % wanted : 0;

	res->writes_wanted = wanted;
	if (leader) {
		s->done = 0;
		s->failed = 0;
		s->place_error = 0;
	}
	__syncthreads();

	for (;;) {
		/*
		 * Reserve. The leader decides the size of the next batch and
		 * reserves it before any worker starts, because reserving can
		 * itself ring the doorbell for what is already in the ring.
		 * The size is bounded three ways: what is left to send, what
		 * the device takes per doorbell, and the room left under the
		 * leader's own count of outstanding writes. The library keeps
		 * no such count and does not check for a full queue.
		 */
		if (leader) {
			uint32_t n = min(res->writes_wanted - res->writes_posted, max_batch);

			n = min(n, limit - outstanding);
			if (res->send_error || rx->error || res->place_error)
				n = 0; /* after an error, post nothing more */
			if (n > 0)
				efa_cuda_start_sq_batch(qp, n);
			s->batch = n;
			s->first = res->writes_posted;
		}
		__syncthreads();

		/* Fill. Thread i builds one write and places it at index i of the batch. */
		if (tid < s->batch) {
			uint32_t w = (first_write + s->first + tid) % wanted;

			if (build_write(job, qp, route, peer, dir, w, tokens, (uint8_t *)wr) != 0 ||
			    efa_cuda_sq_batch_place_wr(qp, tid, wr) != 0)
				s->place_error = 1; /* any thread may set it; none clears it */
		}
		__syncthreads();

		/*
		 * Publish: one doorbell for the whole batch. A batch with a
		 * work request that could not be built is not published.
		 */
		if (leader && s->batch > 0) {
			if (s->place_error) {
				res->place_error = 1;
			} else {
				efa_cuda_flush_sq_wrs(qp);
				res->writes_posted += s->batch;
				outstanding += s->batch;
				res->doorbells++;
				res->largest_batch = max(res->largest_batch, s->batch);
				res->max_outstanding = max(res->max_outstanding, outstanding);
			}
		}

		/* Send completions: every thread looks at its own position. */
		wc = efa_cuda_cq_poll(send_cq, tid);
		s->pending[tid] = wc != NULL;
		if (wc) {
			s->error[tid] = efa_cuda_wc_read_vendor_err(wc);
			s->req_id[tid] = efa_cuda_wc_read_req_id(wc);
		}
		__syncthreads();

		/*
		 * The leader retires them, and only from the front: a position
		 * can hold a completion while one before it is still empty, and
		 * retiring past the empty one would lose it when it arrives.
		 */
		if (leader) {
			uint32_t n = pending_prefix(s);

			for (uint32_t i = 0; i < n; i++) {
				if (s->error[i] && !res->send_error) {
					res->send_error = s->error[i];
					res->send_error_req_id = s->req_id[i];
				}
			}
			if (n > 0)
				efa_cuda_cq_pop(send_cq, n);
			res->send_completed += n;
			outstanding -= n;
		}
		__syncthreads();

		/* Arrivals, the same way. */
		wc = efa_cuda_cq_poll(recv_cq, tid);
		s->pending[tid] = wc != NULL;
		if (wc) {
			s->error[tid] = efa_cuda_wc_read_vendor_err(wc);
			s->imm[tid] = efa_cuda_wc_read_imm_data(wc);
		}
		__syncthreads();

		if (leader) {
			uint32_t n = pending_prefix(s);

			/*
			 * Count, do not sequence. A count and the data writes it
			 * counts can arrive in any order, so the only questions
			 * asked of an arrival are which direction it belongs to
			 * and which of the two it is.
			 */
			for (uint32_t k = 0; k < n; k++) {
				uint32_t i = job->scramble ? n - 1 - k : k;
				uint32_t kind = imm_kind(s->imm[i]);
				uint32_t d = a2a_kind_dir(kind);

				if (s->error[i]) {
					if (!rx->error)
						rx->error = s->error[i];
				} else if (a2a_kind_is_meta(kind)) {
					/* The count is in memory by the time its completion shows. */
					rx->tokens_expected[d] = *(const uint32_t *)(
						job->recv_meta +
						a2a_recv_meta_offset(d, peer, job->nranks));
					rx->count_arrived[d] = 1;
				} else {
					rx->data_writes[d]++;
					rx->data_before_count[d] += !rx->count_arrived[d];
				}
			}
			if (n > 0)
				efa_cuda_cq_pop(recv_cq, n);

			res->rounds++;

			bool sent = res->writes_posted == res->writes_wanted && outstanding == 0;
			bool received = rx->count_arrived[dir] &&
					rx->data_writes[dir] ==
						a2a_data_writes(rx->tokens_expected[dir]);
			bool error = res->send_error || rx->error || res->place_error;

			if (res->rounds >= job->round_limit)
				res->timed_out = 1;
			/* After an error, stay only to retire what is still outstanding. */
			s->failed = res->timed_out || (error && outstanding == 0);
			s->done = (sent && received) || s->failed;
		}
		__syncthreads();
		if (s->done)
			break;
	}

	if (leader) {
		res->count_arrived = rx->count_arrived[dir];
		res->tokens_expected = rx->tokens_expected[dir];
		res->data_writes_arrived = rx->data_writes[dir];
		res->data_before_count = rx->data_before_count[dir];
		res->recv_error = rx->error;
	}
	return s->failed;
}

/*
 * Compare the `tokens` tokens in the slot this rank keeps for `peer` in
 * direction `dir` with what was due there. Called by every thread of the
 * block; each compares its share of the bytes and the leader adds up.
 *
 * What is due is known without asking the peer. In the dispatch slot: the
 * tokens the peer makes for this rank. In the combine slot: the result of the
 * computation for each token this rank made for the peer.
 */
__device__ static void check_slot(const struct a2a_gpu_job *job, struct block_shared *s,
				  uint32_t peer, uint32_t dir, uint32_t tokens,
				  struct a2a_phase_result *res)
{
	uint32_t tid = threadIdx.x;
	const uint8_t *got = (const uint8_t *)job->recv_slots +
			     a2a_recv_slot_offset(dir, peer, job->nranks);
	uint32_t bytes = tokens * A2A_TOKEN_BYTES;
	uint32_t bad = 0;
	uint32_t first = bytes;

	for (uint32_t b = tid; b < bytes; b += A2A_BLOCK_THREADS) {
		uint32_t t = b / A2A_TOKEN_BYTES;
		uint32_t i = b % A2A_TOKEN_BYTES;
		uint8_t want = dir == A2A_DIR_DISPATCH ?
				       token_byte(peer, job->rank, t, i) :
				       expert_byte(token_byte(job->rank, peer, t, i));

		if (got[b] != want) {
			bad++;
			first = min(first, b);
		}
	}
	s->bad_bytes[tid] = bad;
	s->first_bad[tid] = first;
	__syncthreads();

	if (tid == 0) {
		res->payload_first_bad = bytes;
		for (uint32_t i = 0; i < A2A_BLOCK_THREADS; i++) {
			res->payload_bad_bytes += s->bad_bytes[i];
			res->payload_first_bad = min(res->payload_first_bad, s->first_bad[i]);
		}
		res->payload_checked = 1;
	}
	__syncthreads();
}

/*
 * One block per peer, A2A_BLOCK_THREADS threads per block. The block owns its
 * peer's queue pair and both of its completion queues, so no other block ever
 * touches them, and the whole exchange with one peer is the business of one
 * block: send it tokens, receive its tokens, work on those, send the results
 * back, receive the results for the tokens sent.
 */
__global__ void exchange_kernel(struct a2a_gpu_job job, struct a2a_phase_result *results)
{
	__shared__ struct block_shared s;
	uint32_t peer = blockIdx.x;
	uint32_t tid = threadIdx.x;
	struct a2a_phase_result res[A2A_NUM_DIRS] = {};
	struct arrivals rx = {};

	if (peer == job.rank)
		return;

	uint8_t *out = (uint8_t *)job.send_buf + a2a_send_slot_offset(peer);

	/* Routing, reduced to its result: how many tokens go to this peer. */
	uint32_t tokens = token_count(job.rank, peer, job.nranks);

	for (uint32_t b = tid; b < tokens * A2A_TOKEN_BYTES; b += A2A_BLOCK_THREADS)
		out[b] = token_byte(job.rank, peer, b / A2A_TOKEN_BYTES, b % A2A_TOKEN_BYTES);

	if (run_phase(&job, &s, peer, A2A_DIR_DISPATCH, tokens, &rx, &res[A2A_DIR_DISPATCH]) == 0) {
		/*
		 * The peer's tokens are here. Work on them and send the results
		 * back: as many as came. The results go into the same send slot,
		 * which is free again because the phase above does not return
		 * until every one of its sends has completed.
		 */
		const uint8_t *in = (const uint8_t *)job.recv_slots +
				    a2a_recv_slot_offset(A2A_DIR_DISPATCH, peer, job.nranks);

		const uint32_t sent = tokens;

		if (tid == 0)
			s.tokens = rx.tokens_expected[A2A_DIR_DISPATCH];
		__syncthreads();
		tokens = s.tokens;

		check_slot(&job, &s, peer, A2A_DIR_DISPATCH, tokens, &res[A2A_DIR_DISPATCH]);

		for (uint32_t b = tid; b < tokens * A2A_TOKEN_BYTES; b += A2A_BLOCK_THREADS)
			out[b] = expert_byte(in[b]);

		/* What comes back is one result for each token this rank sent. */
		if (run_phase(&job, &s, peer, A2A_DIR_COMBINE, tokens, &rx,
			      &res[A2A_DIR_COMBINE]) == 0)
			check_slot(&job, &s, peer, A2A_DIR_COMBINE, sent, &res[A2A_DIR_COMBINE]);
	}

	if (tid == 0) {
		results[peer * A2A_NUM_DIRS + A2A_DIR_DISPATCH] = res[A2A_DIR_DISPATCH];
		results[peer * A2A_NUM_DIRS + A2A_DIR_COMBINE] = res[A2A_DIR_COMBINE];
	}
}

static int cuda_failed(cudaError_t err, const char *what)
{
	if (err == cudaSuccess)
		return 0;
	fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
	return 1;
}

int a2a_gpu_check_queues(const struct a2a_gpu_queues *queues, uint32_t rank, uint32_t nranks,
			 struct a2a_queue_geometry *geometry)
{
	struct queue_report *report_gpu = NULL;
	struct queue_report *report;
	size_t bytes = nranks * sizeof(*report);
	int ret = 0;

	/*
	 * The host sized the array elements from what the library told it. The
	 * kernel indexes the same arrays by the device types. If the two sizes
	 * differ, every element after the first is read from the wrong place.
	 */
	if (queues->qp_bytes != sizeof(efa_cuda_qp) || queues->cq_bytes != sizeof(efa_cuda_cq)) {
		fprintf(stderr,
			"the host library and the device code disagree on structure sizes: "
			"queue pair %u B against %zu B, completion queue %u B against %zu B\n",
			queues->qp_bytes, sizeof(efa_cuda_qp), queues->cq_bytes, sizeof(efa_cuda_cq));
		return -EPROTO;
	}

	report = (struct queue_report *)calloc(nranks, sizeof(*report));
	if (!report)
		return -ENOMEM;

	if (cuda_failed(cudaMalloc(&report_gpu, bytes), "allocating the report") ||
	    cuda_failed(cudaMemset(report_gpu, 0, bytes), "clearing the report")) {
		ret = -EIO;
		goto out;
	}

	check_queues_kernel<<<nranks, 1>>>((efa_cuda_qp *)queues->qps, (efa_cuda_cq *)queues->send_cqs,
					   (efa_cuda_cq *)queues->recv_cqs, rank, report_gpu);
	if (cuda_failed(cudaGetLastError(), "launching the queue check") ||
	    cuda_failed(cudaDeviceSynchronize(), "the queue check") ||
	    cuda_failed(cudaMemcpy(report, report_gpu, bytes, cudaMemcpyDeviceToHost),
			"reading the report")) {
		ret = -EIO;
		goto out;
	}

	for (uint32_t i = 0; i < nranks; i++) {
		geometry[i] = report[i].geometry;
		if (i == rank)
			continue;
		if (!report[i].qp_usable || !report[i].send_cq_usable || !report[i].recv_cq_usable) {
			fprintf(stderr,
				"the device code cannot use the queues for rank %u: queue pair %s, "
				"send completion queue %s, receive completion queue %s\n",
				i, report[i].qp_usable ? "ok" : "NOT usable",
				report[i].send_cq_usable ? "ok" : "NOT usable",
				report[i].recv_cq_usable ? "ok" : "NOT usable");
			ret = -EPROTO;
		}
	}

out:
	if (report_gpu)
		cudaFree(report_gpu);
	free(report);
	return ret;
}

int a2a_gpu_ping(const struct a2a_gpu_job *job, struct a2a_ping_result *results)
{
	struct a2a_ping_result *results_gpu = NULL;
	size_t bytes = job->nranks * sizeof(*results);
	int ret = 0;

	if (cuda_failed(cudaMalloc(&results_gpu, bytes), "allocating the results") ||
	    cuda_failed(cudaMemset(results_gpu, 0, bytes), "clearing the results")) {
		ret = -EIO;
		goto out;
	}

	ping_kernel<<<job->nranks, 1>>>(*job, results_gpu);
	if (cuda_failed(cudaGetLastError(), "launching the ping") ||
	    cuda_failed(cudaDeviceSynchronize(), "the ping") ||
	    cuda_failed(cudaMemcpy(results, results_gpu, bytes, cudaMemcpyDeviceToHost),
			"reading the results"))
		ret = -EIO;

out:
	if (results_gpu)
		cudaFree(results_gpu);
	return ret;
}

int a2a_gpu_exchange(const struct a2a_gpu_job *job, struct a2a_phase_result *results)
{
	struct a2a_phase_result *results_gpu = NULL;
	size_t bytes = job->nranks * A2A_NUM_DIRS * sizeof(*results);
	int ret = 0;

	if (cuda_failed(cudaMalloc(&results_gpu, bytes), "allocating the results") ||
	    cuda_failed(cudaMemset(results_gpu, 0, bytes), "clearing the results")) {
		ret = -EIO;
		goto out;
	}

	exchange_kernel<<<job->nranks, A2A_BLOCK_THREADS>>>(*job, results_gpu);
	if (cuda_failed(cudaGetLastError(), "launching the exchange") ||
	    cuda_failed(cudaDeviceSynchronize(), "the exchange") ||
	    cuda_failed(cudaMemcpy(results, results_gpu, bytes, cudaMemcpyDeviceToHost),
			"reading the results"))
		ret = -EIO;

out:
	if (results_gpu)
		cudaFree(results_gpu);
	return ret;
}
