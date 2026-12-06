// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#ifndef EFA_ALLTOALL_BOOTSTRAP_H
#define EFA_ALLTOALL_BOOTSTRAP_H

#include <stdint.h>

#include "common.h"

/*
 * Startup exchange: every rank contributes one peer_info and ends up holding
 * everybody's. This is the only place the example uses ordinary networking,
 * and it is over before any data moves. It is plain TCP rather than MPI so
 * that the example builds with nothing but a C++ compiler.
 *
 * Rank 0 listens on `port`. Every other rank connects to `root_host`:`port`,
 * sends its own record, and waits. Once rank 0 has one record from each rank
 * it sends the complete array back to all of them.
 *
 * `mine` is this rank's record; its `rank` member must equal `rank`. `all`
 * must have room for `nranks` records and is filled so that all[i] is the
 * record of rank i. `root_host` is ignored on rank 0.
 *
 * Returns 0 on success and a negative errno value on failure. It does not
 * wait forever: a peer that never shows up turns into -ETIMEDOUT.
 */
int a2a_allgather(uint32_t rank, uint32_t nranks, const char *root_host, uint16_t port,
		  const struct peer_info *mine, struct peer_info *all);

#endif
