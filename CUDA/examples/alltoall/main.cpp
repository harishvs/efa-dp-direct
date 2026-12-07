// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

/*
 * One rank of the all-to-all example. Start one process per rank, rank 0
 * first or last, each with the same rank count and the address of rank 0:
 *
 *   alltoall -r <rank> -n <ranks> [-H <rank-0-host>] [-p <port>]
 *            [-d <efa-device>] [-g <gpu-index>]
 *
 * Ranks may run on different machines or share one.
 */

#include <cstdio>
#include <cstdlib>

#include <unistd.h>

#include "host_setup.h"
#include "kernels.h"

static void print_setup(const struct a2a_rank *r)
{
	printf("rank %u of %u on %s: qkey 0x%08x, receive slots at %#llx (rkey %#x), "
	       "receive counts at %#llx (rkey %#x)\n",
	       r->rank, r->nranks, r->dev.name, r->qkey,
	       (unsigned long long)r->info[r->rank].recv_slots_addr,
	       r->info[r->rank].recv_slots_rkey,
	       (unsigned long long)r->info[r->rank].recv_meta_addr, r->info[r->rank].recv_meta_rkey);

	printf("rank %u: queue descriptions on the GPU: %u x %u B queue pairs at %#llx, "
	       "%u x %u B completion queues at %#llx (send) and %#llx (receive)\n",
	       r->rank, r->nranks, r->gpu.qp_bytes, (unsigned long long)r->gpu.qps, r->nranks,
	       r->gpu.cq_bytes, (unsigned long long)r->gpu.send_cqs,
	       (unsigned long long)r->gpu.recv_cqs);

	for (uint32_t i = 0; i < r->nranks; i++) {
		const struct peer_info *info = &r->info[i];

		if (i == r->rank)
			continue;
		printf("rank %u -> rank %u: my queue pair %u, address handle number %u; "
		       "its queue pair %u, qkey 0x%08x, receive slots at %#llx (rkey %#x)\n",
		       r->rank, i, r->peer[i].qp.qp_num, r->peer[i].ah_num, info->qp_num[r->rank],
		       info->qkey, (unsigned long long)info->recv_slots_addr, info->recv_slots_rkey);
	}
}

int main(int argc, char **argv)
{
	const char *root_host = "127.0.0.1";
	const char *device_name = NULL;
	struct a2a_rank r;
	long rank = -1;
	long nranks = -1;
	long port = 18515;
	int gpu_index = 0;
	int opt;
	int failed;

	while ((opt = getopt(argc, argv, "r:n:H:p:d:g:")) != -1) {
		switch (opt) {
		case 'r':
			rank = atol(optarg);
			break;
		case 'n':
			nranks = atol(optarg);
			break;
		case 'H':
			root_host = optarg;
			break;
		case 'p':
			port = atol(optarg);
			break;
		case 'd':
			device_name = optarg;
			break;
		case 'g':
			gpu_index = atoi(optarg);
			break;
		default:
			rank = -1;
			nranks = -1;
			break;
		}
	}
	if (rank < 0 || nranks < 0 || port < 1 || port > 65535) {
		fprintf(stderr,
			"usage: %s -r <rank> -n <ranks> [-H <rank-0-host>] [-p <port>] "
			"[-d <efa-device>] [-g <gpu-index>]\n",
			argv[0]);
		return 2;
	}

	if (a2a_rank_setup(&r, (uint32_t)rank, (uint32_t)nranks, device_name, gpu_index, root_host,
			   (uint16_t)port) != 0) {
		printf("rank %ld: FAIL: setup did not complete\n", rank);
		return 1;
	}

	print_setup(&r);

	failed = a2a_gpu_check_queues(&r.gpu, r.rank, r.nranks) != 0;
	printf("rank %ld: [%s] the GPU can use every queue description\n", rank,
	       failed ? "FAIL" : " ok ");

	a2a_rank_teardown(&r);
	printf("rank %ld: %s\n", rank, failed ? "FAIL" : "PASS");
	return failed;
}
