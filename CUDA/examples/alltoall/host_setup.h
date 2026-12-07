// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#ifndef EFA_ALLTOALL_HOST_SETUP_H
#define EFA_ALLTOALL_HOST_SETUP_H

#include <stdint.h>

#include <infiniband/efadv.h>
#include <infiniband/verbs.h>

/*
 * Host-side setup. Everything here runs on the CPU, once, before any data
 * moves: it creates the resources the GPU will drive and then stays off the
 * data path. It uses ibverbs and the EFA extension calls in efadv.h directly.
 */

/* An opened EFA device and what it reported about itself. */
struct a2a_device {
	struct ibv_context *ctx;
	struct ibv_pd *pd;
	struct efadv_device_attr attr;
	union ibv_gid gid;
	char name[64];
};

/*
 * Open an EFA device and allocate a protection domain on it. `name` selects a
 * device by its ibverbs name; NULL takes the first EFA device found. Returns 0
 * or a negative errno value, and prints the reason for a failure to stderr.
 */
int a2a_device_open(struct a2a_device *dev, const char *name);
void a2a_device_close(struct a2a_device *dev);

/*
 * Check that the device can do what the example needs: RDMA write, and
 * delivery of a write-with-immediate without a posted receive. Prints one line
 * per check to `out` and returns the number of checks that failed.
 */
int a2a_device_check_caps(const struct a2a_device *dev, FILE *out);

#endif
