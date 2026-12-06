// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#include <cstdio>
#include <cstdint>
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
    if (pass + fail == 0) {
        printf("FATAL: no checks ran\n");
        return 1;
    }
    printf("\n%s: %d checks passed, %d failed\n", fail ? "FAIL" : "PASS", pass, fail);
    return fail != 0;
}
