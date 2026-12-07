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

int main(int argc, char **argv)
{
	struct a2a_device dev;
	int failed;

	if (a2a_device_open(&dev, argc > 1 ? argv[1] : NULL) != 0) {
		printf("FAIL: no usable EFA device\n");
		return 1;
	}

	failed = a2a_device_check_caps(&dev, stdout);
	a2a_device_close(&dev);

	printf("%s: %d check(s) failed\n", failed ? "FAIL" : "PASS", failed);
	return failed != 0;
}
