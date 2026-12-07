// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

/*
 * Reports whether this machine can run the example, and why not if it cannot.
 * Run it first on any new machine: it takes a second and needs no peer.
 *
 *   capcheck [device-name]
 *
 * Exit status is 0 when every check passed.
 */

#include <cstdio>

#include "host_setup.h"

#define CQ_DEPTH 1024

static int try_cq(const struct a2a_device *dev, bool in_gpu_memory)
{
	struct a2a_cq cq;

	if (a2a_cq_create(dev, &cq, CQ_DEPTH, in_gpu_memory) != 0)
		return 1;
	printf("         ring at %p, %u entries of %u B\n", (void *)cq.buffer, cq.num_entries,
	       cq.entry_size);
	a2a_cq_destroy(&cq);
	return 0;
}

/*
 * The GPU polls completions itself, so the completion ring should be in GPU
 * memory. A device that cannot place it there still works with the ring in
 * host memory, so only failing both ways counts as a failed check.
 */
static int check_cqs(const struct a2a_device *dev)
{
	bool can_place = dev->attr.device_caps & EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF;
	int gpu_failed = 1;
	int host_failed;

	if (a2a_gpu_init(0) != 0) {
		printf("  [FAIL] GPU 0 is usable\n");
		return 1;
	}

	if (can_place) {
		gpu_failed = try_cq(dev, true);
		printf("  [%s] completion queue with its ring in GPU memory\n",
		       gpu_failed ? "FAIL" : " ok ");
	} else {
		printf("  [skip] completion queue with its ring in GPU memory: "
		       "the device does not offer it\n");
	}

	host_failed = try_cq(dev, false);
	printf("  [%s] completion queue with its ring in host memory\n",
	       host_failed ? "FAIL" : " ok ");

	a2a_gpu_fini();
	return gpu_failed && host_failed;
}

int main(int argc, char **argv)
{
	struct a2a_device dev;
	int failed;

	if (a2a_device_open(&dev, argc > 1 ? argv[1] : NULL) != 0) {
		printf("FAIL: no usable EFA device\n");
		return 1;
	}

	failed = a2a_device_check_caps(&dev, stdout);
	if (failed == 0)
		failed += check_cqs(&dev);
	a2a_device_close(&dev);

	printf("%s: %d check(s) failed\n", failed ? "FAIL" : "PASS", failed);
	return failed != 0;
}
