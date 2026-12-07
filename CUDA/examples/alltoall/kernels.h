// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#ifndef EFA_ALLTOALL_KERNELS_H
#define EFA_ALLTOALL_KERNELS_H

#include <stdint.h>

#include "common.h"

/*
 * The GPU side of the example. Each function here launches a kernel and waits
 * for it; the kernels themselves are in kernels.cu. They run in the GPU
 * context that a2a_gpu_init() made current.
 */

/*
 * First contact: have the GPU look at every queue description the host
 * uploaded and say whether the device code can use it. This moves no data. It
 * is the device code's half of the version handshake, and it is called once,
 * at startup, because the answer cannot change afterwards.
 *
 * Returns 0 when every description is usable, and a negative errno value
 * otherwise, after printing which one is not.
 */
int a2a_gpu_check_queues(const struct a2a_gpu_queues *queues, uint32_t rank, uint32_t nranks);

#endif
