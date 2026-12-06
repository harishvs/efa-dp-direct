// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

/*
 * Test for the startup exchange. Runs every rank as a separate local process
 * talking over the loopback interface. No CUDA toolkit, no EFA device.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include "bootstrap.h"

static int pass;
static int fail;

#define CHECK(cond, msg)                                   \
	do {                                               \
		if (cond) {                                \
			pass++;                            \
		} else {                                   \
			fail++;                            \
			printf("    failed check: %s\n", msg); \
		}                                          \
	} while (0)

/*
 * The record only rank `rank` could have written. Every member depends on the
 * rank, so a bug that hands one rank's record to everybody cannot pass.
 */
static void fill_record(struct peer_info *info, uint32_t rank, uint32_t nranks)
{
	memset(info, 0, sizeof(*info));
	for (size_t i = 0; i < sizeof(info->gid); i++)
		info->gid[i] = (uint8_t)(rank * 16 + i);
	info->recv_slots_addr = UINT64_C(0x100000000000) * (rank + 1);
	info->recv_meta_addr = UINT64_C(0x200000000000) * (rank + 1);
	info->rank = rank;
	info->qkey = UINT32_C(0xA0000000) | rank;
	info->recv_slots_rkey = UINT32_C(0xB0000000) | rank;
	info->recv_meta_rkey = UINT32_C(0xC0000000) | rank;
	for (uint32_t i = 0; i < nranks; i++)
		info->qp_num[i] = 1000 * (rank + 1) + i;
}

/* Ask the kernel for a port nobody is using, then release it for the test. */
static uint16_t free_port(void)
{
	struct sockaddr_in addr;
	socklen_t len = sizeof(addr);
	uint16_t port = 0;
	int fd = socket(AF_INET, SOCK_STREAM, 0);

	memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (fd >= 0 && bind(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0 &&
	    getsockname(fd, (struct sockaddr *)&addr, &len) == 0)
		port = ntohs(addr.sin_port);
	if (fd >= 0)
		close(fd);
	return port;
}

/* One rank, in its own process. The exit status is the number of problems found. */
static int run_rank(uint32_t rank, uint32_t nranks, uint16_t port)
{
	struct peer_info mine;
	struct peer_info want;
	struct peer_info *all = (struct peer_info *)calloc(nranks, sizeof(*all));
	int bad = 0;

	if (!all)
		return 1;

	/* A hang must fail the test, not stall it. */
	alarm(20);

	fill_record(&mine, rank, nranks);
	if (a2a_allgather(rank, nranks, "127.0.0.1", port, &mine, all) != 0) {
		free(all);
		return 1;
	}

	for (uint32_t i = 0; i < nranks; i++) {
		fill_record(&want, i, nranks);
		if (memcmp(&all[i], &want, sizeof(want)) != 0)
			bad++;
	}
	free(all);
	return bad;
}

/* Start `nranks` processes and report how many of them did not end up with the full set. */
static int run_exchange(uint32_t nranks)
{
	uint16_t port = free_port();
	pid_t pids[A2A_MAX_RANKS];
	int failed = 0;

	if (port == 0)
		return (int)nranks;

	fflush(stdout);
	for (uint32_t rank = 0; rank < nranks; rank++) {
		pids[rank] = fork();
		if (pids[rank] == 0)
			_exit(run_rank(rank, nranks, port));
	}
	for (uint32_t rank = 0; rank < nranks; rank++) {
		int status = 0;

		if (pids[rank] < 0 || waitpid(pids[rank], &status, 0) < 0 ||
		    !WIFEXITED(status) || WEXITSTATUS(status) != 0)
			failed++;
	}
	return failed;
}

int main(void)
{
	CHECK(run_exchange(4) == 0, "4 ranks each end up with all 4 records");

	if (pass + fail == 0) {
		printf("FATAL: no checks ran\n");
		return 1;
	}
	printf("\n%s: %d checks passed, %d failed\n", fail ? "FAIL" : "PASS", pass, fail);
	return fail != 0;
}
