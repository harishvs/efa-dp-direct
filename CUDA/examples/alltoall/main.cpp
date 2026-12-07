// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

/*
 * One rank of the all-to-all example. Start one process per rank, rank 0
 * first or last, each with the same rank count and the address of rank 0:
 *
 *   alltoall -r <rank> -n <ranks> [-H <rank-0-host>] [-p <port>]
 *            [-d <efa-device>] [-g <gpu-index>] [-s]
 *
 * -s makes every rank post its writes and process its arrivals out of order
 * on purpose. The result must not change.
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

/* What the host set for the queues of one peer, in the form the GPU reports it. */
static struct a2a_queue_geometry host_geometry(const struct a2a_peer *peer)
{
	struct a2a_queue_geometry g = {};

	g.sq_entries = peer->qp.sq.num_entries;
	g.sq_entry_bytes = peer->qp.sq.entry_size;
	g.sq_max_batch = peer->qp.sq.max_batch;
	g.sq_max_inline_data = A2A_META_BYTES;
	g.send_cq_entries = peer->send_cq.num_entries;
	g.send_cq_entry_bytes = peer->send_cq.entry_size;
	g.recv_cq_entries = peer->recv_cq.num_entries;
	g.recv_cq_entry_bytes = peer->recv_cq.entry_size;
	return g;
}

static bool same_geometry(const struct a2a_queue_geometry *a, const struct a2a_queue_geometry *b)
{
	return a->sq_entries == b->sq_entries && a->sq_entry_bytes == b->sq_entry_bytes &&
	       a->sq_max_batch == b->sq_max_batch &&
	       a->sq_max_inline_data == b->sq_max_inline_data &&
	       a->send_cq_entries == b->send_cq_entries &&
	       a->send_cq_entry_bytes == b->send_cq_entry_bytes &&
	       a->recv_cq_entries == b->recv_cq_entries &&
	       a->recv_cq_entry_bytes == b->recv_cq_entry_bytes;
}

static void print_geometry(uint32_t rank, uint32_t peer, const char *who,
			   const struct a2a_queue_geometry *g)
{
	printf("rank %u -> rank %u, %s: send queue %u x %u B, %u per doorbell, %u B inline; "
	       "send completions %u x %u B; receive completions %u x %u B\n",
	       rank, peer, who, g->sq_entries, g->sq_entry_bytes, g->sq_max_batch,
	       g->sq_max_inline_data, g->send_cq_entries, g->send_cq_entry_bytes,
	       g->recv_cq_entries, g->recv_cq_entry_bytes);
}

/*
 * The first thing the GPU does: read back what the host uploaded. Returns the
 * number of failed checks.
 */
static int check_on_gpu(const struct a2a_rank *r)
{
	struct a2a_queue_geometry *seen;
	int mismatched = 0;
	int unusable;

	seen = (struct a2a_queue_geometry *)calloc(r->nranks, sizeof(*seen));
	if (!seen)
		return 1;

	unusable = a2a_gpu_check_queues(&r->gpu, r->rank, r->nranks, seen) != 0;
	printf("rank %u: [%s] the GPU can use every queue description\n", r->rank,
	       unusable ? "FAIL" : " ok ");

	for (uint32_t i = 0; i < r->nranks; i++) {
		struct a2a_queue_geometry set = host_geometry(&r->peer[i]);

		if (i == r->rank)
			continue;
		print_geometry(r->rank, i, "as the GPU reads it", &seen[i]);
		if (!same_geometry(&set, &seen[i])) {
			print_geometry(r->rank, i, "as the host set it ", &set);
			mismatched = 1;
		}
	}
	printf("rank %u: [%s] the GPU reads the queue sizes the host set\n", r->rank,
	       mismatched ? "FAIL" : " ok ");

	free(seen);
	return unusable + mismatched;
}

/*
 * One token each way with every peer, sent and received by the GPU. Returns
 * the number of failed checks.
 */
static int ping(const struct a2a_rank *r)
{
	struct a2a_ping_result *res;
	int failed = 0;

	res = (struct a2a_ping_result *)calloc(r->nranks, sizeof(*res));
	if (!res)
		return 1;
	if (a2a_gpu_ping(&r->job, res) != 0) {
		free(res);
		return 1;
	}

	for (uint32_t i = 0; i < r->nranks; i++) {
		uint32_t want_imm = pack_imm(0, i, A2A_KIND_DISPATCH_DATA);
		bool sent, received, intact;

		if (i == r->rank)
			continue;

		sent = res[i].send_completed && res[i].send_error == 0 &&
		       res[i].send_req_id == A2A_PING_REQ_ID(i);
		received = res[i].recv_completed && res[i].recv_error == 0 &&
			   res[i].recv_is_write_imm && res[i].recv_unsolicited &&
			   res[i].recv_imm == want_imm;

		printf("rank %u -> rank %u: [%s] send completed: seen %u, error %u, "
		       "request id %#llx\n",
		       r->rank, i, sent ? " ok " : "FAIL", res[i].send_completed, res[i].send_error,
		       (unsigned long long)res[i].send_req_id);
		printf("rank %u <- rank %u: [%s] write arrived: seen %u, error %u, write-with-"
		       "immediate %u, without a posted receive %u, immediate %#x (want %#x), "
		       "%u B reported; %llu polls\n",
		       r->rank, i, received ? " ok " : "FAIL", res[i].recv_completed,
		       res[i].recv_error, res[i].recv_is_write_imm, res[i].recv_unsolicited,
		       res[i].recv_imm, want_imm, res[i].recv_bytes,
		       (unsigned long long)res[i].polls);
		intact = res[i].payload_checked && res[i].payload_bad_bytes == 0;
		if (intact)
			printf("rank %u <- rank %u: [ ok ] all %u B of the token are in the slot "
			       "for rank %u and match what it sends\n",
			       r->rank, i, A2A_TOKEN_BYTES, i);
		else if (res[i].payload_checked)
			printf("rank %u <- rank %u: [FAIL] %u of %u B in the slot for rank %u are "
			       "not what it sends, the first at offset %u\n",
			       r->rank, i, res[i].payload_bad_bytes, A2A_TOKEN_BYTES, i,
			       res[i].payload_first_bad);
		else
			printf("rank %u <- rank %u: [FAIL] nothing arrived, so the slot for rank "
			       "%u was not compared\n",
			       r->rank, i, i);
		failed += !sent + !received + !intact;
	}

	free(res);
	return failed;
}

/* Print and check one direction of the exchange with rank `i`. Returns the failed checks. */
static int check_phase(const struct a2a_rank *r, uint32_t i, const char *name,
		       const struct a2a_phase_result *p, uint32_t out, uint32_t in)
{
	bool sent, received, intact;

	if (p->writes_wanted == 0) {
		printf("rank %u <> rank %u, %s: [FAIL] not started, because the direction before "
		       "it failed\n",
		       r->rank, i, name);
		return 1;
	}

	sent = p->writes_wanted == 1 + a2a_data_writes(out) &&
	       p->writes_posted == p->writes_wanted && p->send_completed == p->writes_posted &&
	       !p->send_error && !p->place_error;
	received = p->count_arrived && p->tokens_expected == in &&
		   p->data_writes_arrived == a2a_data_writes(in) && !p->recv_error;

	printf("rank %u -> rank %u, %s: [%s] %u tokens: %u of %u writes posted with %u doorbells "
	       "(largest batch %u, at most %u outstanding), %u completed\n",
	       r->rank, i, name, sent ? " ok " : "FAIL", out, p->writes_posted,
	       1 + a2a_data_writes(out), p->doorbells, p->largest_batch, p->max_outstanding,
	       p->send_completed);
	if (p->send_error)
		printf("rank %u -> rank %u, %s: the device failed write %#llx with error %u; "
		       "nothing was posted after that\n",
		       r->rank, i, name, (unsigned long long)p->send_error_req_id, p->send_error);
	if (p->place_error)
		printf("rank %u -> rank %u, %s: a work request could not be built or placed\n",
		       r->rank, i, name);

	if (p->count_arrived)
		printf("rank %u <- rank %u, %s: [%s] count arrived and says %u tokens (want %u); "
		       "%u of %u data writes arrived, %u of them before the count; %llu rounds\n",
		       r->rank, i, name, received ? " ok " : "FAIL", p->tokens_expected, in,
		       p->data_writes_arrived, a2a_data_writes(p->tokens_expected),
		       p->data_before_count, (unsigned long long)p->rounds);
	else
		printf("rank %u <- rank %u, %s: [FAIL] the count never arrived; %u data writes "
		       "did; %llu rounds\n",
		       r->rank, i, name, p->data_writes_arrived, (unsigned long long)p->rounds);
	if (p->recv_error)
		printf("rank %u <- rank %u, %s: the device reported error %u for an arrival\n",
		       r->rank, i, name, p->recv_error);
	if (p->timed_out)
		printf("rank %u, %s: gave up waiting for rank %u after %llu rounds\n", r->rank,
		       name, i, (unsigned long long)p->rounds);

	intact = p->payload_checked && p->payload_bad_bytes == 0;
	if (intact)
		printf("rank %u <- rank %u, %s: [ ok ] all %u B that arrived are what was due\n",
		       r->rank, i, name, in * A2A_TOKEN_BYTES);
	else if (p->payload_checked)
		printf("rank %u <- rank %u, %s: [FAIL] %u of %u B that arrived are not what was "
		       "due, the first at offset %u of the slot\n",
		       r->rank, i, name, p->payload_bad_bytes,
		       p->tokens_expected * A2A_TOKEN_BYTES, p->payload_first_bad);
	else
		printf("rank %u <- rank %u, %s: [FAIL] what arrived was not compared, because "
		       "the exchange did not get that far\n",
		       r->rank, i, name);
	return !sent + !received + !intact;
}

/*
 * The exchange: every rank sends every other rank its tokens and gets a
 * result back for each. Returns the number of failed checks.
 */
static int exchange(const struct a2a_rank *r)
{
	struct a2a_phase_result *res;
	int failed = 0;

	res = (struct a2a_phase_result *)calloc(r->nranks * A2A_NUM_DIRS, sizeof(*res));
	if (!res)
		return 1;
	if (a2a_gpu_exchange(&r->job, res) != 0) {
		free(res);
		return 1;
	}

	for (uint32_t i = 0; i < r->nranks; i++) {
		uint32_t mine = a2a_token_count(r->rank, i, r->nranks);
		uint32_t theirs = a2a_token_count(i, r->rank, r->nranks);

		if (i == r->rank)
			continue;
		/* Dispatch carries my tokens out; combine carries results for theirs back. */
		failed += check_phase(r, i, "dispatch", &res[i * A2A_NUM_DIRS + A2A_DIR_DISPATCH],
				      mine, theirs);
		failed += check_phase(r, i, "combine", &res[i * A2A_NUM_DIRS + A2A_DIR_COMBINE],
				      theirs, mine);
	}

	free(res);
	return failed;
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
	bool scramble = false;
	int opt;
	int failed;

	/* Line-buffered, so what was printed survives the process being killed. */
	setvbuf(stdout, NULL, _IOLBF, 0);

	while ((opt = getopt(argc, argv, "r:n:H:p:d:g:s")) != -1) {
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
		case 's':
			scramble = true;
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
			"[-d <efa-device>] [-g <gpu-index>] [-s]\n",
			argv[0]);
		return 2;
	}

	if (a2a_rank_setup(&r, (uint32_t)rank, (uint32_t)nranks, device_name, gpu_index, root_host,
			   (uint16_t)port) != 0) {
		printf("rank %ld: FAIL: setup did not complete\n", rank);
		return 1;
	}

	r.job.scramble = scramble;
	print_setup(&r);
	if (scramble)
		printf("rank %ld: posting writes and processing arrivals out of order on purpose\n",
		       rank);

	failed = check_on_gpu(&r);
	if (failed == 0)
		failed = ping(&r);
	if (failed == 0)
		failed = exchange(&r);

	a2a_rank_teardown(&r);
	printf("rank %ld: %s\n", rank, failed ? "FAIL" : "PASS");
	return failed != 0;
}
