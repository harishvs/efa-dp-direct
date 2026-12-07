// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#include <cerrno>
#include <cstdio>
#include <cstring>

#include "host_setup.h"

/*
 * An EFA device is one that answers the EFA-specific device query. Any other
 * RDMA device rejects it, which is how the two are told apart.
 */
static int query_efa(struct ibv_context *ctx, struct efadv_device_attr *attr)
{
	memset(attr, 0, sizeof(*attr));
	return efadv_query_device(ctx, attr, sizeof(*attr));
}

int a2a_device_open(struct a2a_device *dev, const char *name)
{
	struct ibv_device **list;
	int num = 0;
	int ret = -ENODEV;

	memset(dev, 0, sizeof(*dev));

	list = ibv_get_device_list(&num);
	if (!list || num == 0) {
		fprintf(stderr, "no RDMA devices found; is the EFA driver loaded?\n");
		if (list)
			ibv_free_device_list(list);
		return -ENODEV;
	}

	for (int i = 0; i < num && !dev->ctx; i++) {
		const char *this_name = ibv_get_device_name(list[i]);
		struct ibv_context *ctx;

		if (name && strcmp(name, this_name) != 0)
			continue;

		ctx = ibv_open_device(list[i]);
		if (!ctx) {
			ret = -errno;
			continue;
		}
		if (query_efa(ctx, &dev->attr) != 0) {
			/* Not an EFA device. Keep looking unless it was asked for by name. */
			ibv_close_device(ctx);
			ret = -ENOTSUP;
			continue;
		}
		dev->ctx = ctx;
		snprintf(dev->name, sizeof(dev->name), "%s", this_name);
	}
	ibv_free_device_list(list);

	if (!dev->ctx) {
		if (name)
			fprintf(stderr, "device %s is missing or is not an EFA device\n", name);
		else
			fprintf(stderr, "none of the %d RDMA devices is an EFA device\n", num);
		return ret;
	}

	/* EFA has one port, numbered 1, and its address is GID index 0. */
	if (ibv_query_gid(dev->ctx, 1, 0, &dev->gid) != 0) {
		ret = -errno;
		fprintf(stderr, "%s: cannot read the device address: %s\n", dev->name, strerror(-ret));
		a2a_device_close(dev);
		return ret;
	}

	dev->pd = ibv_alloc_pd(dev->ctx);
	if (!dev->pd) {
		ret = -errno;
		fprintf(stderr, "%s: cannot allocate a protection domain: %s\n", dev->name,
			strerror(-ret));
		a2a_device_close(dev);
		return ret;
	}
	return 0;
}

void a2a_device_close(struct a2a_device *dev)
{
	if (dev->pd)
		ibv_dealloc_pd(dev->pd);
	if (dev->ctx)
		ibv_close_device(dev->ctx);
	memset(dev, 0, sizeof(*dev));
}

static int check(FILE *out, bool ok, const char *what, const char *if_missing)
{
	fprintf(out, "  [%s] %s\n", ok ? " ok " : "FAIL", what);
	if (!ok)
		fprintf(out, "         %s\n", if_missing);
	return ok ? 0 : 1;
}

int a2a_device_check_caps(const struct a2a_device *dev, FILE *out)
{
	uint32_t caps = dev->attr.device_caps;
	int failed = 0;

	fprintf(out, "%s: device_caps 0x%x, max_sq_wr %u, max_rq_wr %u, max_sq_sge %u, "
		     "inline %u B (wide %u B), max_rdma_size %u B\n",
		dev->name, caps, dev->attr.max_sq_wr, dev->attr.max_rq_wr, dev->attr.max_sq_sge,
		dev->attr.inline_buf_size, dev->attr.inline_buf_size_ex, dev->attr.max_rdma_size);

	failed += check(out, caps & EFADV_DEVICE_ATTR_CAPS_RDMA_WRITE, "RDMA write",
			"The example moves all data with RDMA write. This device cannot do it.");
	failed += check(out, caps & EFADV_DEVICE_ATTR_CAPS_UNSOLICITED_WRITE_RECV,
			"write-with-immediate delivered without a posted receive",
			"The example never posts receives, so arriving writes would be dropped.");
	return failed;
}
