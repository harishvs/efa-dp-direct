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
