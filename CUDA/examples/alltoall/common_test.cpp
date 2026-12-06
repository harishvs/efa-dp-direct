// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "common.h"

static int pass;
static int fail;

#define CHECK(cond, msg)                           \
    do                                             \
    {                                              \
        if (cond)                                  \
        {                                          \
            pass++;                                \
        }                                          \
        else                                       \
        {                                          \
            fail++;                                \
            printf("    failed check: %s\n", msg); \
        }                                          \
    } while (0)

int main()
{
    CHECK(pack_imm(1, 2, 3) == 0x00001023,"pack imm failed");

	/* Round trip: what goes in comes back out, at ordinary and at maximum values. */
	const uint32_t max_step = A2A_MASK(A2A_IMM_STEP_BITS);
	const uint32_t max_src = A2A_MASK(A2A_IMM_SRC_BITS);
	const uint32_t max_kind = A2A_MASK(A2A_IMM_KIND_BITS);

	uint32_t imm = pack_imm(0xABCDE, 0x5A, A2A_KIND_COMBINE_DATA);
	CHECK(imm_step(imm) == 0xABCDE, "round trip: step");
	CHECK(imm_src_rank(imm) == 0x5A, "round trip: src_rank");
	CHECK(imm_kind(imm) == A2A_KIND_COMBINE_DATA, "round trip: kind");

	imm = pack_imm(max_step, max_src, max_kind);
	CHECK(imm == 0xFFFFFFFF, "max values fill all 32 bits");
	CHECK(imm_step(imm) == max_step, "round trip: max step");
	CHECK(imm_src_rank(imm) == max_src, "round trip: max src_rank");
	CHECK(imm_kind(imm) == max_kind, "round trip: max kind");

	/* Isolation: a field at its maximum sets only its own bits. */
	CHECK(pack_imm(max_step, 0, 0) == 0xFFFFF000, "step occupies bits 31:12 only");
	CHECK(pack_imm(0, max_src, 0) == 0x00000FF0, "src_rank occupies bits 11:4 only");
	CHECK(pack_imm(0, 0, max_kind) == 0x0000000F, "kind occupies bits 3:0 only");

	imm = pack_imm(0, max_src, 0);
	CHECK(imm_step(imm) == 0 && imm_kind(imm) == 0, "src_rank does not leak into its neighbours");

	/* Isolation: a value too wide for its field is cut off, not carried upward. */
	CHECK(pack_imm(0, max_src + 1, 0) == 0, "oversized src_rank does not reach step");
	CHECK(pack_imm(0, 0, max_kind + 1) == 0, "oversized kind does not reach src_rank");

	/*
	 * Step wraps by design. The field is 20 bits, so step 2^20 encodes the
	 * same as step 0. A receiver must therefore never have two exchanges
	 * 2^20 steps apart outstanding at once, which no run of this example does.
	 */
	const uint32_t wrap = UINT32_C(1) << A2A_IMM_STEP_BITS;
	CHECK(pack_imm(wrap, 7, A2A_KIND_DISPATCH_DATA) == pack_imm(0, 7, A2A_KIND_DISPATCH_DATA),
	      "step wraps to 0 at 2^20");
	CHECK(imm_step(pack_imm(wrap + 5, 7, A2A_KIND_DISPATCH_DATA)) == 5, "step wraps modulo 2^20");
	CHECK(imm_src_rank(pack_imm(wrap + 5, 7, A2A_KIND_DISPATCH_DATA)) == 7,
	      "a wrapped step leaves src_rank intact");
	/*
	 * Memory layout. Every rank carves its receive memory up the same way, so
	 * a sender can compute a remote address from (direction, its own rank)
	 * alone.
	 */
	CHECK(A2A_MAX_RANKS == 256, "max ranks matches the 8-bit src_rank field");
	CHECK(A2A_SLOT_BYTES == (uint64_t)A2A_MAX_TOKENS_PER_PAIR * A2A_TOKEN_BYTES,
	      "a slot holds the worst-case token count for one pair");
	CHECK(sizeof(a2a_recv_slot_offset(A2A_DIR_DISPATCH, 0, 4)) == 8, "offsets are 64-bit");

	const uint32_t nranks = 4;

	CHECK(a2a_recv_slot_offset(A2A_DIR_DISPATCH, 0, nranks) == 0, "first dispatch slot is at 0");
	CHECK(a2a_recv_slot_offset(A2A_DIR_DISPATCH, 3, nranks) == 3 * A2A_SLOT_BYTES,
	      "dispatch slots are one slot apart");
	CHECK(a2a_recv_slot_offset(A2A_DIR_COMBINE, 0, nranks) == nranks * A2A_SLOT_BYTES,
	      "combine slots start after every dispatch slot");
	CHECK(a2a_recv_slot_offset(A2A_DIR_COMBINE, 3, nranks) + A2A_SLOT_BYTES ==
		      a2a_recv_slots_bytes(nranks),
	      "the last combine slot ends exactly at the end of the region");

	CHECK(a2a_recv_meta_offset(A2A_DIR_DISPATCH, 0, nranks) == 0, "first dispatch count is at 0");
	CHECK(a2a_recv_meta_offset(A2A_DIR_DISPATCH, 3, nranks) == 3 * A2A_META_BYTES,
	      "dispatch counts are one count apart");
	CHECK(a2a_recv_meta_offset(A2A_DIR_COMBINE, 0, nranks) == nranks * A2A_META_BYTES,
	      "combine counts start after every dispatch count");
	CHECK(a2a_recv_meta_offset(A2A_DIR_COMBINE, 3, nranks) + A2A_META_BYTES ==
		      a2a_recv_meta_bytes(nranks),
	      "the last combine count ends exactly at the end of the region");

	/* Walking every (direction, src) in order must step by exactly one slot: no gap, no overlap. */
	bool contiguous = true;
	uint64_t want = 0;
	for (uint32_t dir = 0; dir < A2A_NUM_DIRS; dir++) {
		for (uint32_t src = 0; src < nranks; src++) {
			if (a2a_recv_slot_offset(dir, src, nranks) != want)
				contiguous = false;
			want += A2A_SLOT_BYTES;
		}
	}
	CHECK(contiguous && want == a2a_recv_slots_bytes(nranks), "receive slots tile the region");

	CHECK(a2a_send_slot_offset(0) == 0, "first send slot is at 0");
	CHECK(a2a_send_slot_offset(3) == 3 * A2A_SLOT_BYTES, "send slots are grouped by destination");
	CHECK(a2a_send_buf_bytes(nranks) == nranks * A2A_SLOT_BYTES, "send buffer holds one slot per rank");

	/*
	 * peer_info goes over a socket as raw bytes, so its layout is part of the
	 * protocol: fixed offsets, and no padding for a compiler to place differently.
	 */
	CHECK(sizeof(struct peer_info) == 1072, "peer_info is 1072 bytes");
	CHECK(offsetof(struct peer_info, gid) == 0, "gid at 0");
	CHECK(offsetof(struct peer_info, recv_slots_addr) == 16, "recv_slots_addr at 16");
	CHECK(offsetof(struct peer_info, recv_meta_addr) == 24, "recv_meta_addr at 24");
	CHECK(offsetof(struct peer_info, rank) == 32, "rank at 32");
	CHECK(offsetof(struct peer_info, qkey) == 36, "qkey at 36");
	CHECK(offsetof(struct peer_info, recv_slots_rkey) == 40, "recv_slots_rkey at 40");
	CHECK(offsetof(struct peer_info, recv_meta_rkey) == 44, "recv_meta_rkey at 44");
	CHECK(offsetof(struct peer_info, qp_num) == 48, "qp_num at 48");
	CHECK(sizeof(((struct peer_info *)0)->qp_num) == A2A_MAX_RANKS * sizeof(uint32_t),
	      "one QP number per possible peer");
	CHECK(sizeof(((struct peer_info *)0)->gid) + 2 * sizeof(uint64_t) + 4 * sizeof(uint32_t) +
		      sizeof(((struct peer_info *)0)->qp_num) == sizeof(struct peer_info),
	      "the members account for every byte, so there is no padding");
	CHECK(std::is_trivially_copyable<struct peer_info>::value, "peer_info can be sent as raw bytes");

    if (pass + fail == 0) {
        printf("FATAL: no checks ran\n");
        return 1;
    }
    printf("\n%s: %d checks passed, %d failed\n", fail ? "FAIL" : "PASS", pass, fail);
    return fail != 0;
}
