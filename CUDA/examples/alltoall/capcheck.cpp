// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

/*
 * Reports whether this machine can run the example, and why not if it cannot.
 * Run it first on any new machine: it takes a second and needs no peer.
 *
 *   capcheck [device-name]
 *
 * Exit status is 0 when every check passed.
 */

#include <cstdio>

#include "host_setup.h"

#define CQ_DEPTH 1024
#define SQ_DEPTH 1024

/* Find the queue pair's rings and make the send side reachable from the GPU. */
static int check_mapping(const struct a2a_device *dev, struct a2a_qp *qp)
{
	int failed = a2a_qp_map_to_gpu(dev, qp) != 0;

	if (!failed) {
		printf("         send ring: %u entries of %u B, at most %u per doorbell, "
		       "host %p, GPU %p\n",
		       qp->sq.num_entries, qp->sq.entry_size, qp->sq.max_batch,
		       (void *)qp->sq.buffer, (void *)qp->sq_buffer_gpu);
		printf("         send doorbell: host %p, GPU %p\n", (void *)qp->sq.doorbell,
		       (void *)qp->sq_doorbell_gpu);
		printf("         receive ring: %u entries of %u B (unused)\n", qp->rq.num_entries,
		       qp->rq.entry_size);
	}
	printf("  [%s] send ring and send doorbell reachable from the GPU\n",
	       failed ? "FAIL" : " ok ");
	return failed;
}

/*
 * Create a queue pair the way the example does, on its own pair of completion
 * queues, and confirm it reached the ready-to-send state.
 */
static int check_qp(const struct a2a_device *dev, bool cq_in_gpu_memory)
{
	struct ibv_qp_init_attr init_attr = {};
	struct ibv_qp_attr attr = {};
	struct a2a_cq send_cq, recv_cq;
	struct a2a_qp qp;
	uint32_t qkey = a2a_random_qkey();
	int failed = 1;

	if (a2a_cq_create(dev, &send_cq, CQ_DEPTH, cq_in_gpu_memory) != 0)
		goto out;
	if (a2a_cq_create(dev, &recv_cq, CQ_DEPTH, cq_in_gpu_memory) != 0)
		goto out_send_cq;
	if (qkey == 0 || a2a_qp_create(dev, &qp, &send_cq, &recv_cq, SQ_DEPTH, qkey) != 0)
		goto out_no_qp;

	if (ibv_query_qp(qp.qp, &attr, IBV_QP_STATE | IBV_QP_QKEY, &init_attr) == 0) {
		printf("         queue pair %u, qkey 0x%08x, state %s\n", qp.qp_num, qkey,
		       attr.qp_state == IBV_QPS_RTS ? "ready to send" : "NOT ready");
		failed = attr.qp_state != IBV_QPS_RTS || attr.qkey != qkey;
	}

	printf("  [%s] queue pair that needs no posted receives and allows inline writes\n",
	       failed ? "FAIL" : " ok ");
	if (failed == 0)
		failed = check_mapping(dev, &qp);

	a2a_qp_destroy(&qp);
	goto out_recv_cq;
out_no_qp:
	printf("  [FAIL] queue pair that needs no posted receives and allows inline writes\n");
out_recv_cq:
	a2a_cq_destroy(&recv_cq);
out_send_cq:
	a2a_cq_destroy(&send_cq);
out:
	return failed;
}

static int try_cq(const struct a2a_device *dev, bool in_gpu_memory)
{
	struct a2a_cq cq;

	if (a2a_cq_create(dev, &cq, CQ_DEPTH, in_gpu_memory) != 0)
		return 1;
	printf("         ring at %p, %u entries of %u B\n", (void *)cq.buffer, cq.num_entries,
	       cq.entry_size);
	a2a_cq_destroy(&cq);
	return 0;
}

/*
 * The host library must accept the version the device code is built against,
 * and must refuse one from a newer major release instead of guessing a layout.
 */
static int check_dp_version(void)
{
	struct efa_cuda_host_context *dp;
	int failed;

	dp = a2a_dp_open(EFA_CUDA_DP_VERSION_MAJOR, EFA_CUDA_DP_VERSION_MINOR,
			 EFA_CUDA_DP_VERSION_SUBMINOR);
	failed = dp == NULL;
	if (dp)
		efa_cuda_host_context_destroy(dp);
	printf("  [%s] DP Direct host library serves device code version %d.%d.%d\n",
	       failed ? "FAIL" : " ok ", EFA_CUDA_DP_VERSION_MAJOR, EFA_CUDA_DP_VERSION_MINOR,
	       EFA_CUDA_DP_VERSION_SUBMINOR);
	if (failed)
		return 1;

	printf("         asking for version %d.0.0, which it must refuse:\n",
	       EFA_CUDA_DP_VERSION_MAJOR + 1);
	dp = a2a_dp_open(EFA_CUDA_DP_VERSION_MAJOR + 1, 0, 0);
	failed = dp != NULL;
	if (dp)
		efa_cuda_host_context_destroy(dp);
	printf("  [%s] DP Direct host library refuses a newer major version\n",
	       failed ? "FAIL" : " ok ");
	return failed;
}

#define CHECK_RANKS 8

static void print_region(const char *what, const struct a2a_region *region)
{
	printf("         %s: %llu B at %#llx, lkey %#x, rkey %#x\n", what,
	       (unsigned long long)region->mem.bytes, (unsigned long long)region->mem.addr,
	       region->mr->lkey, region->mr->rkey);
}

/* Allocate the data buffers for a small job in GPU memory and register them. */
static int check_buffers(const struct a2a_device *dev)
{
	struct a2a_buffers bufs;
	int failed = a2a_buffers_create(dev, &bufs, CHECK_RANKS) != 0;

	if (!failed) {
		print_region("receive slots", &bufs.recv_slots);
		print_region("receive counts", &bufs.recv_meta);
		print_region("send buffer", &bufs.send_buf);
		a2a_buffers_destroy(&bufs);
	}
	printf("  [%s] GPU memory registered with the device for %d ranks\n",
	       failed ? "FAIL" : " ok ", CHECK_RANKS);
	return failed;
}

/*
 * The GPU polls completions itself, so the completion ring should be in GPU
 * memory. A device that cannot place it there still works with the ring in
 * host memory, so only failing both ways counts as a failed check.
 */
static int check_queues(const struct a2a_device *dev)
{
	bool can_place = dev->attr.device_caps & EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF;
	int gpu_failed = 1;
	int host_failed;

	if (a2a_gpu_init(0) != 0) {
		printf("  [FAIL] GPU 0 is usable\n");
		return 1;
	}

	if (can_place) {
		gpu_failed = try_cq(dev, true);
		printf("  [%s] completion queue with its ring in GPU memory\n",
		       gpu_failed ? "FAIL" : " ok ");
	} else {
		printf("  [skip] completion queue with its ring in GPU memory: "
		       "the device does not offer it\n");
	}

	host_failed = try_cq(dev, false);
	printf("  [%s] completion queue with its ring in host memory\n",
	       host_failed ? "FAIL" : " ok ");

	if (gpu_failed && host_failed) {
		a2a_gpu_fini();
		return 1;
	}

	host_failed = check_qp(dev, !gpu_failed);
	host_failed += check_buffers(dev);
	a2a_gpu_fini();
	return host_failed;
}

int main(int argc, char **argv)
{
	struct a2a_device dev;
	int failed;

	if (a2a_device_open(&dev, argc > 1 ? argv[1] : NULL) != 0) {
		printf("FAIL: no usable EFA device\n");
		return 1;
	}

	failed = a2a_device_check_caps(&dev, stdout);
	failed += check_dp_version();
	if (failed == 0)
		failed += check_queues(&dev);
	a2a_device_close(&dev);

	printf("%s: %d check(s) failed\n", failed ? "FAIL" : "PASS", failed);
	return failed != 0;
}
