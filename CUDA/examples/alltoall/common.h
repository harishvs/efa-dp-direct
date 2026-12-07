// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#ifndef EFA_ALLTOALL_COMMON_H
#define EFA_ALLTOALL_COMMON_H

#include <stdint.h>

/*
 * Qualifier prefix for the inline helpers below, so one definition serves both
 * compilers. nvcc defines __CUDACC__ and needs __device__ to make these callable
 * from a kernel; plain g++ builds (the unit test, the host setup) would reject
 * those keywords outright. static inline keeps each translation unit's copy
 * internal, so a header included from several places does not multiply-define.
 *
 * The host and the GPU must agree bit-for-bit on the imm_data encoding, so they
 * share one implementation rather than two that can drift.
 */
#ifdef __CUDACC__
#define A2A_FN __host__ __device__ static inline
#else
#define A2A_FN static inline
#endif

/*
 * RDMA_WRITE_IMM delivers exactly 32 bits of immediate data per WR, and that
 * is the receiver's entire out-of-band budget: everything it learns about a
 * write besides the payload bytes themselves. Three fields share it.
 *
 *   [31:12] step      20 bits, wraps after ~1M exchanges - fine for an example
 *   [11:4]  src_rank   8 bits, 256 ranks; recoverable from the CQE's src_qp,
 *                      but carrying it explicitly makes traces readable
 *   [3:0]   kind       4 bits, only 4 message kinds today (§1); headroom free
 *
 * Host and device both include this header so the encoding cannot drift.
 */
#define A2A_IMM_KIND_SHIFT 0
#define A2A_IMM_KIND_BITS  4
#define A2A_IMM_SRC_SHIFT  4
#define A2A_IMM_SRC_BITS   8
#define A2A_IMM_STEP_SHIFT 12
#define A2A_IMM_STEP_BITS  20

/*
 * The fields must tile all 32 bits with no gap and no overlap, so that widening
 * one without moving the field above it fails the build instead of silently
 * corrupting the encoding at runtime.
 */
static_assert(A2A_IMM_KIND_SHIFT == 0, "kind must start at bit 0");
static_assert(A2A_IMM_SRC_SHIFT == A2A_IMM_KIND_SHIFT + A2A_IMM_KIND_BITS,
	      "src_rank must start where kind ends");
static_assert(A2A_IMM_STEP_SHIFT == A2A_IMM_SRC_SHIFT + A2A_IMM_SRC_BITS,
	      "step must start where src_rank ends");
static_assert(A2A_IMM_STEP_SHIFT + A2A_IMM_STEP_BITS == 32,
	      "the fields must fill imm_data exactly");

/* Low-`bits` mask. Valid for 1..31; the widest field here is 20. */
#define A2A_MASK(bits) ((uint32_t)((UINT32_C(1) << (bits)) - 1))

/*
 * What a write is, from the receiver's point of view. Dispatch carries tokens
 * out to the experts, combine brings results back; each direction announces a
 * count before it sends the payload it is counting.
 */
enum a2a_kind {
	A2A_KIND_DISPATCH_META = 0,
	A2A_KIND_DISPATCH_DATA = 1,
	A2A_KIND_COMBINE_META = 2,
	A2A_KIND_COMBINE_DATA = 3,
};

static_assert(A2A_KIND_COMBINE_DATA <= (int)A2A_MASK(A2A_IMM_KIND_BITS),
	      "every kind must fit the kind field");

/*
 * Each argument is masked to its field width rather than validated. Device code
 * has no error path to take, and step is specified to wrap rather than to fail.
 */
A2A_FN uint32_t pack_imm(uint32_t step, uint32_t src_rank, uint32_t kind)
{
	return ((step & A2A_MASK(A2A_IMM_STEP_BITS)) << A2A_IMM_STEP_SHIFT) |
	       ((src_rank & A2A_MASK(A2A_IMM_SRC_BITS)) << A2A_IMM_SRC_SHIFT) |
	       ((kind & A2A_MASK(A2A_IMM_KIND_BITS)) << A2A_IMM_KIND_SHIFT);
}

/*
 * The reverse: shift the field down to bit 0, then mask off everything above
 * it. Three separate accessors rather than one call returning all three,
 * because the receiver reads kind first to decide what to do and often needs
 * nothing else.
 */
A2A_FN uint32_t imm_step(uint32_t imm)
{
	return (imm >> A2A_IMM_STEP_SHIFT) & A2A_MASK(A2A_IMM_STEP_BITS);
}

A2A_FN uint32_t imm_src_rank(uint32_t imm)
{
	return (imm >> A2A_IMM_SRC_SHIFT) & A2A_MASK(A2A_IMM_SRC_BITS);
}

A2A_FN uint32_t imm_kind(uint32_t imm)
{
	return (imm >> A2A_IMM_KIND_SHIFT) & A2A_MASK(A2A_IMM_KIND_BITS);
}

/*
 * Memory layout.
 *
 * Every rank partitions its receive memory identically and in advance: one
 * fixed-size slot per (direction, sending rank). A sender can then compute the
 * exact remote address for its bytes from its own rank and the direction, with
 * no allocator on the remote side and no exchange of messages. The price is
 * space: each slot is sized for the worst case, and most of it usually goes
 * unused.
 *
 * Dispatch and combine get separate slots. A rank that finishes receiving
 * early starts sending its combine results at once; if those landed in the
 * same slot its peer is still reading dispatch tokens from, they would
 * overwrite them. Nothing in the protocol tells a sender when the receiver is
 * done reading, so the two directions never share memory.
 */
#define A2A_TOKEN_BYTES         1024
#define A2A_MAX_TOKENS_PER_PAIR 1024
#define A2A_SLOT_BYTES          ((uint64_t)A2A_MAX_TOKENS_PER_PAIR * A2A_TOKEN_BYTES)

/*
 * Tokens travel several to a write. One direction of one pair is then at most
 * A2A_MAX_DATA_WRITES data writes plus one for the count, and that bounds what
 * a receiver's completion queue has to hold: a sender's writes complete when
 * they are delivered, whether or not the receiver has looked yet, so nothing
 * else limits how many can be waiting there.
 */
#define A2A_TOKENS_PER_WRITE 4
#define A2A_MAX_DATA_WRITES  (A2A_MAX_TOKENS_PER_PAIR / A2A_TOKENS_PER_WRITE)

/* How many data writes carry `tokens` tokens. */
A2A_FN uint32_t a2a_data_writes(uint32_t tokens)
{
	return (tokens + A2A_TOKENS_PER_WRITE - 1) / A2A_TOKENS_PER_WRITE;
}

/* A token count, written once per (direction, sending rank) ahead of the data. */
#define A2A_META_BYTES 4

/* The src_rank field of imm_data is what bounds the number of ranks. */
#define A2A_MAX_RANKS (1 << A2A_IMM_SRC_BITS)

enum a2a_dir {
	A2A_DIR_DISPATCH = 0,
	A2A_DIR_COMBINE = 1,
	A2A_NUM_DIRS = 2,
};

/* The two kinds of write a direction is made of, and the way back. */
A2A_FN uint32_t a2a_meta_kind(uint32_t dir)
{
	return dir == A2A_DIR_DISPATCH ? A2A_KIND_DISPATCH_META : A2A_KIND_COMBINE_META;
}

A2A_FN uint32_t a2a_data_kind(uint32_t dir)
{
	return dir == A2A_DIR_DISPATCH ? A2A_KIND_DISPATCH_DATA : A2A_KIND_COMBINE_DATA;
}

A2A_FN uint32_t a2a_kind_dir(uint32_t kind)
{
	return kind == A2A_KIND_DISPATCH_META || kind == A2A_KIND_DISPATCH_DATA ?
		       A2A_DIR_DISPATCH :
		       A2A_DIR_COMBINE;
}

A2A_FN int a2a_kind_is_meta(uint32_t kind)
{
	return kind == A2A_KIND_DISPATCH_META || kind == A2A_KIND_COMBINE_META;
}

/*
 * Receive slots: all dispatch slots, then all combine slots, each group
 * indexed by the sending rank.
 *
 *   [ dispatch from 0 ] ... [ dispatch from R-1 ][ combine from 0 ] ... [ combine from R-1 ]
 *
 * Offsets are from the start of the registered region. Add the region's base
 * address, which each rank publishes, to get the remote address for a write.
 */
A2A_FN uint64_t a2a_recv_slot_offset(uint32_t dir, uint32_t src_rank, uint32_t nranks)
{
	return ((uint64_t)dir * nranks + src_rank) * A2A_SLOT_BYTES;
}

A2A_FN uint64_t a2a_recv_slots_bytes(uint32_t nranks)
{
	return (uint64_t)A2A_NUM_DIRS * nranks * A2A_SLOT_BYTES;
}

/* Token counts, laid out the same way as the slots they describe. */
A2A_FN uint64_t a2a_recv_meta_offset(uint32_t dir, uint32_t src_rank, uint32_t nranks)
{
	return ((uint64_t)dir * nranks + src_rank) * A2A_META_BYTES;
}

A2A_FN uint64_t a2a_recv_meta_bytes(uint32_t nranks)
{
	return (uint64_t)A2A_NUM_DIRS * nranks * A2A_META_BYTES;
}

/*
 * Send buffer: one slot per destination rank. Both directions reuse it. That
 * is safe only once every dispatch send has completed, because until then the
 * device may still be reading the slot; the sender must see those completions
 * before it writes combine results into the same memory.
 */
A2A_FN uint64_t a2a_send_slot_offset(uint32_t dst_rank)
{
	return (uint64_t)dst_rank * A2A_SLOT_BYTES;
}

A2A_FN uint64_t a2a_send_buf_bytes(uint32_t nranks)
{
	return (uint64_t)nranks * A2A_SLOT_BYTES;
}

/*
 * What each rank tells every other rank before any data moves. It is exchanged
 * once at startup over an ordinary socket, as raw bytes.
 *
 * Because it is sent as raw bytes, the layout is part of the protocol. The
 * members are ordered widest first so that no padding is needed, and the size
 * is asserted so a change that introduces padding fails the build. Values are
 * in host byte order: every rank must run on the same kind of machine.
 *
 * There is no address handle here on purpose. A handle is created locally, by
 * the sender, from the receiver's gid; its number means nothing to anyone else.
 */
struct peer_info {
	uint8_t gid[16];          /* address of this rank's device */
	uint64_t recv_slots_addr; /* base of the receive slots, see a2a_recv_slot_offset() */
	uint64_t recv_meta_addr;  /* base of the token counts, see a2a_recv_meta_offset() */
	uint32_t rank;            /* who this is */
	uint32_t qkey;            /* shared by all of this rank's queue pairs */
	uint32_t recv_slots_rkey;
	uint32_t recv_meta_rkey;
	/*
	 * This rank uses one queue pair per peer. qp_num[i] is the one it uses
	 * with rank i, so rank i sends to qp_num[i] and nothing else. Entries at
	 * and beyond the number of ranks are zero.
	 */
	uint32_t qp_num[A2A_MAX_RANKS];
};

static_assert(sizeof(struct peer_info) == 48 + 4 * A2A_MAX_RANKS,
	      "peer_info must have no padding: it is sent as raw bytes");

/*
 * The queue descriptions a kernel works from, in GPU memory. Each is an array
 * with one element per rank, indexed by peer rank; the element for this rank
 * itself is zero. The element types are the DP Direct device types
 * (struct efa_cuda_qp and struct efa_cuda_cq), whose sizes the host learns
 * from the library instead of from a header.
 */
struct a2a_gpu_queues {
	uint64_t qps;      /* device address of nranks queue pair structures */
	uint64_t send_cqs; /* device address of nranks completion queue structures */
	uint64_t recv_cqs; /* likewise */
	uint32_t qp_bytes; /* size of one queue pair structure */
	uint32_t cq_bytes; /* size of one completion queue structure */
};

/*
 * How this rank reaches one peer: everything a work request built on the GPU
 * has to name. The first four members come from the peer's peer_info; the
 * address handle number is this rank's own and is never sent anywhere.
 */
struct a2a_route {
	uint64_t recv_slots_addr;
	uint64_t recv_meta_addr;
	uint32_t recv_slots_rkey;
	uint32_t recv_meta_rkey;
	uint32_t qp_num;
	uint32_t qkey;
	uint16_t ah_num;
};

/* What every kernel of one rank is handed. All addresses are GPU addresses. */
struct a2a_gpu_job {
	uint32_t rank;
	uint32_t nranks;
	struct a2a_gpu_queues queues;
	uint64_t routes;      /* nranks struct a2a_route, indexed by peer rank */
	uint64_t send_buf;    /* this rank's send buffer */
	uint64_t recv_slots;  /* this rank's receive slots */
	uint64_t recv_meta;   /* this rank's receive counts */
	uint32_t send_buf_lkey;
	uint64_t poll_limit;  /* the ping gives up waiting after this many polls */
	uint64_t round_limit; /* the exchange gives up after this many rounds of its loop */
	uint32_t scramble;    /* nonzero: post and process out of order on purpose */
};

#endif
