// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

/*
 * Test for the startup exchange. Runs every rank as a separate local process
 * talking over the loopback interface. No CUDA toolkit, no EFA device.
 */

#include <cerrno>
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

/*
 * Start `nranks` processes and report how many of them did not end up with the
 * full set. With `root_last`, rank 0 starts well after the others, so they find
 * nobody listening at first and have to retry.
 */
static int run_exchange(uint32_t nranks, bool root_last)
{
	uint16_t port = free_port();
	pid_t pids[A2A_MAX_RANKS];
	int failed = 0;

	if (port == 0)
		return (int)nranks;

	fflush(stdout);
	for (uint32_t n = 0; n < nranks; n++) {
		uint32_t rank = root_last ? nranks - 1 - n : n;

		if (root_last && rank == 0)
			usleep(300 * 1000);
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

/*
 * Two processes both claim to be rank 1 of 3. Rank 0 must refuse the second
 * one rather than let it overwrite the first. Returns rank 0's result.
 */
static int run_duplicate_rank(void)
{
	uint16_t port = free_port();
	struct peer_info mine;
	struct peer_info all[3];
	pid_t pids[2];
	int ret;

	if (port == 0)
		return 0;

	fflush(stdout);
	for (int i = 0; i < 2; i++) {
		pids[i] = fork();
		if (pids[i] == 0) {
			alarm(20);
			fill_record(&mine, 1, 3);
			a2a_allgather(1, 3, "127.0.0.1", port, &mine, all);
			_exit(0);
		}
	}

	alarm(20);
	fill_record(&mine, 0, 3);
	ret = a2a_allgather(0, 3, NULL, port, &mine, all);
	alarm(0);

	for (int i = 0; i < 2; i++) {
		if (pids[i] > 0)
			waitpid(pids[i], NULL, 0);
	}
	return ret;
}

int main(void)
{
	struct peer_info mine;
	struct peer_info all[2];

	CHECK(run_exchange(4, false) == 0, "4 ranks each end up with all 4 records");
	CHECK(run_exchange(2, false) == 0, "2 ranks each end up with both records");
	CHECK(run_exchange(4, true) == 0, "ranks that start before rank 0 retry until it is up");

	/* One rank has nobody to talk to, and must simply get its own record back. */
	CHECK(run_exchange(1, false) == 0, "a single rank completes on its own");

	CHECK(run_duplicate_rank() == -EPROTO, "rank 0 refuses a second record from the same rank");

	/* Bad arguments are rejected before any socket is opened. */
	fill_record(&mine, 0, 2);
	CHECK(a2a_allgather(0, 0, NULL, 1, &mine, all) == -EINVAL, "zero ranks is invalid");
	CHECK(a2a_allgather(0, A2A_MAX_RANKS + 1, NULL, 1, &mine, all) == -EINVAL,
	      "more ranks than the layout allows is invalid");
	CHECK(a2a_allgather(2, 2, "127.0.0.1", 1, &mine, all) == -EINVAL,
	      "a rank outside the range is invalid");
	CHECK(a2a_allgather(1, 2, "127.0.0.1", 1, &mine, all) == -EINVAL,
	      "a record that names a different rank is invalid");
	CHECK(a2a_allgather(0, 2, NULL, 1, NULL, all) == -EINVAL, "a missing record is invalid");
	fill_record(&mine, 1, 2);
	CHECK(a2a_allgather(1, 2, NULL, 1, &mine, all) == -EINVAL,
	      "a non-root rank needs the address of rank 0");

	if (pass + fail == 0) {
		printf("FATAL: no checks ran\n");
		return 1;
	}
	printf("\n%s: %d checks passed, %d failed\n", fail ? "FAIL" : "PASS", pass, fail);
	return fail != 0;
}
