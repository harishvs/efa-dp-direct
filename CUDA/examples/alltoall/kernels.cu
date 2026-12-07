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

/*
 * One block per peer, one thread per block, as in the ping.
 *
 * `outstanding` is the count the library leaves to its caller: writes posted
 * whose send completion has not been retired. It may never exceed the number
 * of entries in the send queue, nor in the send completion queue, because
 * neither queue checks before it wraps.
 */
__global__ void burst_kernel(struct a2a_gpu_job job, struct a2a_burst_result *results)
{
	uint32_t peer = blockIdx.x;
	efa_cuda_qp *qp = &((efa_cuda_qp *)job.queues.qps)[peer];
	efa_cuda_cq *send_cq = &((efa_cuda_cq *)job.queues.send_cqs)[peer];
	efa_cuda_cq *recv_cq = &((efa_cuda_cq *)job.queues.recv_cqs)[peer];
	const struct a2a_route *route = &((const struct a2a_route *)job.routes)[peer];
	struct a2a_burst_result res = {};
	uint8_t *token = (uint8_t *)job.send_buf + a2a_send_slot_offset(peer);
	uint64_t wr[sizeof(struct efa_io_tx_wqe_128) / sizeof(uint64_t)];
	uint32_t outstanding = 0;
	void *wc;

	if (peer == job.rank)
		return;

	res.limit = min(qp->sq.wq.max_wqes, send_cq->num_entries);

	for (uint32_t i = 0; i < A2A_TOKEN_BYTES; i++)
		token[i] = ping_byte(job.rank, peer, i);

	while ((res.sent < A2A_BURST_WRITES || outstanding > 0 ||
		res.received < A2A_BURST_WRITES) &&
	       res.iterations < job.poll_limit) {
		res.iterations++;

		/*
		 * Post one write if there is room for it. Nothing bounds how many
		 * writes can arrive at a peer that is not polling yet, so hold
		 * everything after the first until the peer has been heard from.
		 */
		if (res.sent < A2A_BURST_WRITES && (res.sent == 0 || res.received > 0)) {
			if (outstanding < res.limit) {
				EfaCudaWrBuilder builder(&qp->sq.wr_ctx, (uint8_t *)wr);

				builder.init_rdma_write_imm(
					res.sent, route->recv_slots_rkey,
					route->recv_slots_addr +
						a2a_recv_slot_offset(A2A_DIR_DISPATCH, job.rank,
								     job.nranks),
					pack_imm(res.sent, job.rank, A2A_KIND_DISPATCH_DATA));
				builder.set_sge(job.send_buf_lkey, (uint64_t)token, A2A_TOKEN_BYTES);
				builder.set_remote(route->ah_num, route->qp_num, route->qkey);

				efa_cuda_start_sq_batch(qp, 1);
				efa_cuda_sq_batch_place_wr(qp, 0, wr);
				efa_cuda_flush_sq_wrs(qp);

				res.sent++;
				outstanding++;
				if (outstanding > res.max_outstanding)
					res.max_outstanding = outstanding;
			} else {
				res.held_back++;
			}
		}

		/* Retire every send completion that is there. Each one frees a place. */
		while ((wc = efa_cuda_cq_poll(send_cq, 0)) != NULL) {
			res.send_errors += efa_cuda_wc_read_vendor_err(wc) != 0;
			res.send_completed++;
			outstanding--;
			efa_cuda_cq_pop(send_cq, 1);
		}

		/* Likewise every arrival, so the peer's writes cannot fill this queue. */
		while ((wc = efa_cuda_cq_poll(recv_cq, 0)) != NULL) {
			res.recv_errors += efa_cuda_wc_read_vendor_err(wc) != 0;
			res.recv_step_sum += imm_step(efa_cuda_wc_read_imm_data(wc));
			res.received++;
			efa_cuda_cq_pop(recv_cq, 1);
		}
	}

	results[peer] = res;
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

int a2a_gpu_burst(const struct a2a_gpu_job *job, struct a2a_burst_result *results)
{
	struct a2a_burst_result *results_gpu = NULL;
	size_t bytes = job->nranks * sizeof(*results);
	int ret = 0;

	if (cuda_failed(cudaMalloc(&results_gpu, bytes), "allocating the results") ||
	    cuda_failed(cudaMemset(results_gpu, 0, bytes), "clearing the results")) {
		ret = -EIO;
		goto out;
	}

	burst_kernel<<<job->nranks, 1>>>(*job, results_gpu);
	if (cuda_failed(cudaGetLastError(), "launching the burst") ||
	    cuda_failed(cudaDeviceSynchronize(), "the burst") ||
	    cuda_failed(cudaMemcpy(results, results_gpu, bytes, cudaMemcpyDeviceToHost),
			"reading the results"))
		ret = -EIO;

out:
	if (results_gpu)
		cudaFree(results_gpu);
	return ret;
}
