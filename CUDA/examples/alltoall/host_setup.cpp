// SPDX-License-Identifier: Apache-2.0
// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

#include <cerrno>
#include <cstdio>
#include <cstring>

#include <sys/random.h>
#include <unistd.h>

#include <cuda.h>

#include <cstdlib>

#include "bootstrap.h"
#include "common.h"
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

static CUdevice gpu_device;
static CUcontext gpu_context;

static const char *cu_name(CUresult res)
{
	const char *name = NULL;

	cuGetErrorName(res, &name);
	return name ? name : "unknown CUDA error";
}

int a2a_gpu_init(int gpu_index)
{
	CUresult res;
	int dmabuf = 0;

	res = cuInit(0);
	if (res == CUDA_SUCCESS)
		res = cuDeviceGet(&gpu_device, gpu_index);
	if (res == CUDA_SUCCESS)
		res = cuDevicePrimaryCtxRetain(&gpu_context, gpu_device);
	if (res != CUDA_SUCCESS) {
		fprintf(stderr, "cannot use GPU %d: %s\n", gpu_index, cu_name(res));
		gpu_context = NULL;
		return -ENODEV;
	}

	res = cuCtxSetCurrent(gpu_context);
	if (res != CUDA_SUCCESS) {
		fprintf(stderr, "cannot use GPU %d: %s\n", gpu_index, cu_name(res));
		a2a_gpu_fini();
		return -ENODEV;
	}

	/* Every queue and buffer the example places in GPU memory is handed over as a DMA-BUF. */
	cuDeviceGetAttribute(&dmabuf, CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED, gpu_device);
	if (!dmabuf) {
		fprintf(stderr, "GPU %d cannot export its memory as a DMA-BUF\n", gpu_index);
		a2a_gpu_fini();
		return -ENOTSUP;
	}
	return 0;
}

void a2a_gpu_fini(void)
{
	if (gpu_context) {
		cuCtxSetCurrent(NULL);
		cuDevicePrimaryCtxRelease(gpu_device);
	}
	gpu_context = NULL;
}

/*
 * cuMemAlloc memory cannot be exported as a DMA-BUF, so this uses the
 * virtual memory management calls instead: create physical memory, reserve an
 * address range, map one onto the other, then export the range.
 */
int a2a_gpu_buf_alloc(struct a2a_gpu_buf *buf, uint64_t bytes)
{
	CUmemAllocationProp prop = {};
	CUmemAccessDesc access = {};
	CUmemGenericAllocationHandle handle;
	CUdeviceptr addr = 0;
	size_t granularity = 0;
	const char *step;
	CUresult res;
	int rdma_capable = 0;
	int fd = -1;

	memset(buf, 0, sizeof(*buf));
	buf->dmabuf_fd = -1;

	prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
	prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
	prop.location.id = gpu_device;
	cuDeviceGetAttribute(&rdma_capable,
			     CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, gpu_device);
	if (rdma_capable)
		prop.allocFlags.gpuDirectRDMACapable = 1;

	step = "cuMemGetAllocationGranularity";
	res = cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
	if (res != CUDA_SUCCESS)
		goto err;
	bytes = (bytes + granularity - 1) / granularity * granularity;

	step = "cuMemCreate";
	res = cuMemCreate(&handle, bytes, &prop, 0);
	if (res != CUDA_SUCCESS)
		goto err;

	step = "cuMemAddressReserve";
	res = cuMemAddressReserve(&addr, bytes, granularity, 0, 0);
	if (res != CUDA_SUCCESS) {
		cuMemRelease(handle);
		goto err;
	}

	step = "cuMemMap";
	res = cuMemMap(addr, bytes, 0, handle, 0);
	/* The mapping keeps the memory alive, so the handle is not needed again. */
	cuMemRelease(handle);
	if (res != CUDA_SUCCESS) {
		cuMemAddressFree(addr, bytes);
		goto err;
	}

	access.location = prop.location;
	access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
	step = "cuMemSetAccess";
	res = cuMemSetAccess(addr, bytes, &access, 1);
	if (res == CUDA_SUCCESS) {
		step = "cuMemsetD8";
		res = cuMemsetD8(addr, 0, bytes);
	}
	if (res == CUDA_SUCCESS) {
		step = "cuMemGetHandleForAddressRange (DMA-BUF export)";
		res = cuMemGetHandleForAddressRange(&fd, addr, bytes,
						    CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
	}
	if (res != CUDA_SUCCESS) {
		cuMemUnmap(addr, bytes);
		cuMemAddressFree(addr, bytes);
		goto err;
	}

	buf->addr = addr;
	buf->bytes = bytes;
	buf->dmabuf_fd = fd;
	return 0;

err:
	fprintf(stderr, "GPU memory allocation failed at %s: %s\n", step, cu_name(res));
	return res == CUDA_ERROR_OUT_OF_MEMORY ? -ENOMEM : -EIO;
}

void a2a_gpu_buf_free(struct a2a_gpu_buf *buf)
{
	if (buf->dmabuf_fd >= 0)
		close(buf->dmabuf_fd);
	if (buf->addr) {
		cuMemUnmap(buf->addr, buf->bytes);
		cuMemAddressFree(buf->addr, buf->bytes);
	}
	memset(buf, 0, sizeof(*buf));
	buf->dmabuf_fd = -1;
}

int a2a_cq_create(const struct a2a_device *dev, struct a2a_cq *cq, uint32_t depth,
		  bool in_gpu_memory)
{
	struct ibv_cq_init_attr_ex attr = {};
	struct efadv_cq_init_attr efa_attr = {};
	struct efadv_cq_attr where = {};
	int ret;

	memset(cq, 0, sizeof(*cq));
	cq->mem.dmabuf_fd = -1;

	attr.cqe = depth;
	attr.wc_flags = IBV_WC_STANDARD_FLAGS;

	if (in_gpu_memory) {
		/*
		 * The device reports the entry size only after the queue exists, so
		 * size the ring for the largest entry. The allocation is rounded up
		 * to the GPU's granularity anyway, which is far larger than this.
		 */
		ret = a2a_gpu_buf_alloc(&cq->mem, (uint64_t)depth * 64);
		if (ret != 0)
			return ret;

		/*
		 * `buffer` is the pointer the host library would poll through. The
		 * host never polls this queue, and GPU memory is not readable from
		 * the host, so it is left NULL.
		 */
		efa_attr.flags = EFADV_CQ_INIT_FLAGS_EXT_MEM_DMABUF;
		efa_attr.ext_mem_dmabuf.buffer = NULL;
		efa_attr.ext_mem_dmabuf.length = cq->mem.bytes;
		efa_attr.ext_mem_dmabuf.offset = 0;
		efa_attr.ext_mem_dmabuf.fd = cq->mem.dmabuf_fd;
	}

	cq->cq = efadv_create_cq(dev->ctx, &attr, &efa_attr, sizeof(efa_attr));
	if (!cq->cq) {
		ret = -errno;
		fprintf(stderr, "%s: cannot create a completion queue in %s memory: %s\n", dev->name,
			in_gpu_memory ? "GPU" : "host", strerror(-ret));
		a2a_cq_destroy(cq);
		return ret;
	}

	ret = efadv_query_cq(ibv_cq_ex_to_cq(cq->cq), &where, sizeof(where));
	if (ret != 0) {
		fprintf(stderr, "%s: cannot query the completion queue: %s\n", dev->name,
			strerror(ret));
		a2a_cq_destroy(cq);
		return -ret;
	}

	cq->in_gpu_memory = in_gpu_memory;
	cq->buffer = in_gpu_memory ? (uint8_t *)(uintptr_t)cq->mem.addr : where.buffer;
	cq->num_entries = where.num_entries;
	cq->entry_size = where.entry_size;
	return 0;
}

void a2a_cq_destroy(struct a2a_cq *cq)
{
	/* The queue goes first: until then the device may still write to the ring. */
	if (cq->cq)
		ibv_destroy_cq(ibv_cq_ex_to_cq(cq->cq));
	if (cq->mem.addr)
		a2a_gpu_buf_free(&cq->mem);
	memset(cq, 0, sizeof(*cq));
	cq->mem.dmabuf_fd = -1;
}

/*
 * A new queue pair cannot send or receive until it has been walked through
 * three states. The first step is where its qkey is set.
 */
static int qp_make_ready(struct ibv_qp *qp, uint32_t qkey)
{
	struct ibv_qp_attr attr = {};
	int ret;

	attr.qp_state = IBV_QPS_INIT;
	attr.pkey_index = 0;
	attr.port_num = 1;
	attr.qkey = qkey;
	ret = ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_QKEY);
	if (ret != 0)
		return ret;

	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_RTR;
	ret = ibv_modify_qp(qp, &attr, IBV_QP_STATE);
	if (ret != 0)
		return ret;

	memset(&attr, 0, sizeof(attr));
	attr.qp_state = IBV_QPS_RTS;
	attr.sq_psn = 0;
	return ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_SQ_PSN);
}

uint32_t a2a_random_qkey(void)
{
	uint32_t qkey = 0;

	while (qkey == 0) {
		if (getrandom(&qkey, sizeof(qkey), 0) != sizeof(qkey)) {
			fprintf(stderr, "cannot get a random qkey: %s\n", strerror(errno));
			return 0;
		}
		/* The kernel keeps qkeys with the top bit set for privileged processes. */
		qkey &= 0x7fffffff;
	}
	return qkey;
}

int a2a_qp_create(const struct a2a_device *dev, struct a2a_qp *qp, struct a2a_cq *send_cq,
		  struct a2a_cq *recv_cq, uint32_t sq_depth, uint32_t qkey)
{
	struct ibv_qp_init_attr_ex attr = {};
	struct efadv_qp_init_attr efa_attr = {};
	int ret;

	memset(qp, 0, sizeof(*qp));

	attr.qp_type = IBV_QPT_DRIVER;
	attr.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
	attr.pd = dev->pd;
	attr.send_cq = ibv_cq_ex_to_cq(send_cq->cq);
	attr.recv_cq = ibv_cq_ex_to_cq(recv_cq->cq);
	attr.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM;
	attr.sq_sig_all = 1;
	attr.cap.max_send_wr = sq_depth;
	attr.cap.max_send_sge = 1;
	attr.cap.max_inline_data = A2A_META_BYTES;
	/* Nothing is ever posted to the receive queue, so it is as small as allowed. */
	attr.cap.max_recv_wr = 1;
	attr.cap.max_recv_sge = 1;

	efa_attr.driver_qp_type = EFADV_QP_DRIVER_TYPE_SRD;
	efa_attr.flags = EFADV_QP_FLAGS_UNSOLICITED_WRITE_RECV | EFADV_QP_FLAGS_INLINE_WRITE;

	qp->qp = efadv_create_qp_ex(dev->ctx, &attr, &efa_attr, sizeof(efa_attr));
	if (!qp->qp) {
		ret = -errno;
		fprintf(stderr, "%s: cannot create a queue pair: %s\n", dev->name, strerror(-ret));
		return ret;
	}

	ret = qp_make_ready(qp->qp, qkey);
	if (ret != 0) {
		fprintf(stderr, "%s: cannot make the queue pair ready: %s\n", dev->name,
			strerror(ret));
		a2a_qp_destroy(qp);
		return -ret;
	}

	qp->qp_num = qp->qp->qp_num;
	return 0;
}

/*
 * Make a range of the network device's registers reachable from a kernel and
 * return the address a kernel uses for it.
 */
static int map_device_registers(void *host, size_t bytes, void **gpu)
{
	CUdeviceptr addr = 0;
	CUresult res;

	res = cuMemHostRegister(host, bytes,
				CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_DEVICEMAP);
	if (res != CUDA_SUCCESS) {
		fprintf(stderr,
			"cannot map the network device's registers into the GPU: %s\n"
			"This needs the NVIDIA driver loaded with\n"
			"  NVreg_RegistryDwords=\"PeerMappingOverride=1\"\n"
			"Check with: grep RegistryDwords /proc/driver/nvidia/params\n",
			cu_name(res));
		return -EIO;
	}

	res = cuMemHostGetDevicePointer(&addr, host, 0);
	if (res != CUDA_SUCCESS) {
		fprintf(stderr, "cannot get the GPU address of a mapped register: %s\n",
			cu_name(res));
		cuMemHostUnregister(host);
		return -EIO;
	}
	*gpu = (void *)(uintptr_t)addr;
	return 0;
}

int a2a_qp_map_to_gpu(const struct a2a_device *dev, struct a2a_qp *qp)
{
	void *gpu;
	int ret;

	ret = efadv_query_qp_wqs(qp->qp, &qp->sq, &qp->rq, sizeof(qp->sq));
	if (ret != 0) {
		fprintf(stderr, "%s: cannot query the queue pair's rings: %s\n", dev->name,
			strerror(ret));
		return -ret;
	}

	ret = map_device_registers(qp->sq.buffer, (size_t)qp->sq.num_entries * qp->sq.entry_size,
				   &gpu);
	if (ret != 0)
		return ret;
	qp->sq_buffer_gpu = (uint8_t *)gpu;

	/*
	 * Only the doorbell's own four bytes are mapped, not its page. Doorbells
	 * of different queue pairs can share a page, and a page cannot be
	 * registered twice.
	 */
	ret = map_device_registers(qp->sq.doorbell, sizeof(*qp->sq.doorbell), &gpu);
	if (ret != 0) {
		cuMemHostUnregister(qp->sq.buffer);
		qp->sq_buffer_gpu = NULL;
		return ret;
	}
	qp->sq_doorbell_gpu = (uint32_t *)gpu;
	return 0;
}

void a2a_qp_unmap_from_gpu(struct a2a_qp *qp)
{
	if (qp->sq_doorbell_gpu)
		cuMemHostUnregister(qp->sq.doorbell);
	if (qp->sq_buffer_gpu)
		cuMemHostUnregister(qp->sq.buffer);
	qp->sq_doorbell_gpu = NULL;
	qp->sq_buffer_gpu = NULL;
}

void a2a_qp_destroy(struct a2a_qp *qp)
{
	/* The mappings go first: they stop being valid once the queue pair is gone. */
	a2a_qp_unmap_from_gpu(qp);
	if (qp->qp)
		ibv_destroy_qp(qp->qp);
	memset(qp, 0, sizeof(*qp));
}

static void region_destroy(struct a2a_region *region)
{
	/* The registration goes first: it refers to the memory. */
	if (region->mr)
		ibv_dereg_mr(region->mr);
	if (region->mem.addr)
		a2a_gpu_buf_free(&region->mem);
	memset(region, 0, sizeof(*region));
	region->mem.dmabuf_fd = -1;
}

static int region_create(const struct a2a_device *dev, struct a2a_region *region, uint64_t bytes,
			 int access)
{
	int ret;

	memset(region, 0, sizeof(*region));
	ret = a2a_gpu_buf_alloc(&region->mem, bytes);
	if (ret != 0)
		return ret;

	/*
	 * The region's address is set to the GPU address, so the same number
	 * works in a kernel and in a work request, here and on a peer.
	 */
	region->mr = ibv_reg_dmabuf_mr(dev->pd, 0, region->mem.bytes, region->mem.addr,
				       region->mem.dmabuf_fd, access);
	if (!region->mr) {
		ret = -errno;
		fprintf(stderr, "%s: cannot register %llu bytes of GPU memory: %s\n", dev->name,
			(unsigned long long)region->mem.bytes, strerror(-ret));
		region_destroy(region);
		return ret;
	}
	return 0;
}

int a2a_buffers_create(const struct a2a_device *dev, struct a2a_buffers *bufs, uint32_t nranks)
{
	int remote = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
	int ret;

	memset(bufs, 0, sizeof(*bufs));

	ret = region_create(dev, &bufs->recv_slots, a2a_recv_slots_bytes(nranks), remote);
	if (ret == 0)
		ret = region_create(dev, &bufs->recv_meta, a2a_recv_meta_bytes(nranks), remote);
	if (ret == 0)
		ret = region_create(dev, &bufs->send_buf, a2a_send_buf_bytes(nranks),
				    IBV_ACCESS_LOCAL_WRITE);
	if (ret != 0)
		a2a_buffers_destroy(bufs);
	return ret;
}

void a2a_buffers_destroy(struct a2a_buffers *bufs)
{
	region_destroy(&bufs->send_buf);
	region_destroy(&bufs->recv_meta);
	region_destroy(&bufs->recv_slots);
}

struct efa_cuda_host_context *a2a_dp_open(int major, int minor, int subminor)
{
	struct efa_cuda_host_context *dp = efa_cuda_host_context_create(major, minor, subminor);
	int lib_major = 0, lib_minor = 0, lib_subminor = 0;

	if (!dp) {
		efa_cuda_get_version(&lib_major, &lib_minor, &lib_subminor);
		fprintf(stderr,
			"the DP Direct host library (version %d.%d.%d) cannot serve device code "
			"built against version %d.%d.%d; rebuild both from the same tree\n",
			lib_major, lib_minor, lib_subminor, major, minor, subminor);
	}
	return dp;
}

/* The queues this rank uses with one peer: a queue pair on its own two completion queues. */
static int peer_create_queues(const struct a2a_rank *r, struct a2a_peer *peer)
{
	bool in_gpu = r->dev.attr.device_caps & EFADV_DEVICE_ATTR_CAPS_CQ_WITH_EXT_MEM_DMABUF;
	int ret;

	ret = a2a_cq_create(&r->dev, &peer->send_cq, A2A_CQ_DEPTH, in_gpu);
	if (ret == 0)
		ret = a2a_cq_create(&r->dev, &peer->recv_cq, A2A_CQ_DEPTH, in_gpu);
	if (ret == 0)
		ret = a2a_qp_create(&r->dev, &peer->qp, &peer->send_cq, &peer->recv_cq,
				    A2A_SQ_DEPTH, r->qkey);
	if (ret == 0)
		ret = a2a_qp_map_to_gpu(&r->dev, &peer->qp);
	return ret;
}

/*
 * Turn a peer's address into an address handle, then ask for the handle's
 * number. The number is what a work request built on the GPU carries. The
 * kernel assigned it to this rank's handle, so it means nothing to any other
 * rank and is never sent anywhere.
 */
static int peer_create_ah(const struct a2a_rank *r, struct a2a_peer *peer,
			  const struct peer_info *info)
{
	struct ibv_ah_attr attr = {};
	struct efadv_ah_attr efa_attr = {};
	int ret;

	attr.port_num = 1;
	attr.is_global = 1;
	memcpy(attr.grh.dgid.raw, info->gid, sizeof(info->gid));

	peer->ah = ibv_create_ah(r->dev.pd, &attr);
	if (!peer->ah) {
		ret = -errno;
		fprintf(stderr, "cannot create an address handle for rank %u: %s\n", info->rank,
			strerror(-ret));
		return ret;
	}

	ret = efadv_query_ah(peer->ah, &efa_attr, sizeof(efa_attr));
	if (ret != 0) {
		fprintf(stderr, "cannot query the address handle for rank %u: %s\n", info->rank,
			strerror(ret));
		return -ret;
	}
	peer->ah_num = efa_attr.ahn;
	return 0;
}

/* Describe a completion queue to the DP Direct library, which lays out `out` for a kernel. */
static int describe_cq(const struct a2a_rank *r, const struct a2a_cq *cq, void *out)
{
	struct efa_cuda_cq_attrs attrs = {};

	attrs.buffer = cq->buffer;
	attrs.num_entries = cq->num_entries;
	attrs.entry_size = cq->entry_size;
	return efa_cuda_init_cq(r->dp, out, r->gpu.cq_bytes, &attrs, sizeof(attrs));
}

/*
 * Describe a queue pair. The send ring and send doorbell are given by their
 * GPU addresses, because a kernel writes to them. The receive ring is given
 * as the device reported it and is never touched.
 */
static int describe_qp(const struct a2a_rank *r, const struct a2a_qp *qp, void *out)
{
	struct efa_cuda_qp_attrs attrs = {};

	attrs.sq_buffer = qp->sq_buffer_gpu;
	attrs.sq_doorbell = qp->sq_doorbell_gpu;
	attrs.sq_num_entries = qp->sq.num_entries;
	attrs.sq_entry_size = qp->sq.entry_size;
	attrs.sq_max_batch = qp->sq.max_batch;
	attrs.sq_max_inline_data = A2A_META_BYTES;
	attrs.sq_max_rdma_sges = 1;
	if (qp->sq.caps & EFADV_WQ_CAPS_64_BIT_REQ_ID)
		attrs.sq_caps |= EFA_CUDA_WQ_CAPS_64_BIT_REQ_ID;

	attrs.rq_buffer = qp->rq.buffer;
	attrs.rq_doorbell = qp->rq.doorbell;
	attrs.rq_num_entries = qp->rq.num_entries;
	attrs.rq_entry_size = qp->rq.entry_size;
	return efa_cuda_init_qp(r->dp, out, r->gpu.qp_bytes, &attrs, sizeof(attrs));
}

/* Allocate GPU memory and copy `bytes` from the host into it. */
static int upload(const void *host, size_t bytes, uint64_t *gpu)
{
	CUdeviceptr addr = 0;
	CUresult res;

	res = cuMemAlloc(&addr, bytes);
	if (res == CUDA_SUCCESS) {
		*gpu = addr;
		res = cuMemcpyHtoD(addr, host, bytes);
	}
	if (res != CUDA_SUCCESS) {
		fprintf(stderr, "cannot copy %zu bytes to the GPU: %s\n", bytes, cu_name(res));
		return -EIO;
	}
	return 0;
}

static void gpu_queues_free(struct a2a_gpu_queues *gpu)
{
	if (gpu->qps)
		cuMemFree(gpu->qps);
	if (gpu->send_cqs)
		cuMemFree(gpu->send_cqs);
	if (gpu->recv_cqs)
		cuMemFree(gpu->recv_cqs);
	memset(gpu, 0, sizeof(*gpu));
}

/*
 * The DP Direct library fills in a description of each queue in host memory.
 * Getting those descriptions to the GPU is left to the caller, so this builds
 * the three arrays on the host and copies each one over.
 */
static int gpu_queues_create(struct a2a_rank *r)
{
	uint8_t *qps, *send_cqs, *recv_cqs;
	int qp_bytes = efa_cuda_get_qp_size(r->dp);
	int cq_bytes = efa_cuda_get_cq_size(r->dp);
	int ret = 0;

	if (qp_bytes <= 0 || cq_bytes <= 0)
		return -ENOTSUP;
	r->gpu.qp_bytes = qp_bytes;
	r->gpu.cq_bytes = cq_bytes;

	qps = (uint8_t *)calloc(r->nranks, qp_bytes);
	send_cqs = (uint8_t *)calloc(r->nranks, cq_bytes);
	recv_cqs = (uint8_t *)calloc(r->nranks, cq_bytes);
	if (!qps || !send_cqs || !recv_cqs)
		ret = -ENOMEM;

	for (uint32_t i = 0; ret == 0 && i < r->nranks; i++) {
		const struct a2a_peer *peer = &r->peer[i];

		if (i == r->rank)
			continue;
		ret = describe_qp(r, &peer->qp, qps + (size_t)i * qp_bytes);
		if (ret == 0)
			ret = describe_cq(r, &peer->send_cq, send_cqs + (size_t)i * cq_bytes);
		if (ret == 0)
			ret = describe_cq(r, &peer->recv_cq, recv_cqs + (size_t)i * cq_bytes);
		if (ret != 0)
			fprintf(stderr, "cannot describe the queues for rank %u to the GPU: %s\n", i,
				strerror(-ret));
	}

	if (ret == 0)
		ret = upload(qps, (size_t)r->nranks * qp_bytes, &r->gpu.qps);
	if (ret == 0)
		ret = upload(send_cqs, (size_t)r->nranks * cq_bytes, &r->gpu.send_cqs);
	if (ret == 0)
		ret = upload(recv_cqs, (size_t)r->nranks * cq_bytes, &r->gpu.recv_cqs);

	free(recv_cqs);
	free(send_cqs);
	free(qps);
	return ret;
}

/*
 * Put together what the kernels are handed: where the queue descriptions and
 * this rank's buffers are, and how to reach each peer.
 */
static int gpu_job_create(struct a2a_rank *r)
{
	struct a2a_route *routes;
	int ret;

	routes = (struct a2a_route *)calloc(r->nranks, sizeof(*routes));
	if (!routes)
		return -ENOMEM;

	for (uint32_t i = 0; i < r->nranks; i++) {
		const struct peer_info *info = &r->info[i];

		if (i == r->rank)
			continue;
		routes[i].recv_slots_addr = info->recv_slots_addr;
		routes[i].recv_meta_addr = info->recv_meta_addr;
		routes[i].recv_slots_rkey = info->recv_slots_rkey;
		routes[i].recv_meta_rkey = info->recv_meta_rkey;
		/* The queue pair that peer i dedicated to this rank, and peer i's qkey. */
		routes[i].qp_num = info->qp_num[r->rank];
		routes[i].qkey = info->qkey;
		routes[i].ah_num = r->peer[i].ah_num;
	}

	r->job.rank = r->rank;
	r->job.nranks = r->nranks;
	r->job.queues = r->gpu;
	r->job.send_buf = r->bufs.send_buf.mem.addr;
	r->job.recv_slots = r->bufs.recv_slots.mem.addr;
	r->job.recv_meta = r->bufs.recv_meta.mem.addr;
	r->job.send_buf_lkey = r->bufs.send_buf.mr->lkey;
	r->job.poll_limit = A2A_POLL_LIMIT;
	r->job.round_limit = A2A_ROUND_LIMIT;
	ret = upload(routes, r->nranks * sizeof(*routes), &r->job.routes);

	free(routes);
	return ret;
}

/* This rank's record for the startup exchange: how every other rank reaches it. */
static void fill_my_info(const struct a2a_rank *r, struct peer_info *mine)
{
	memset(mine, 0, sizeof(*mine));
	memcpy(mine->gid, r->dev.gid.raw, sizeof(mine->gid));
	mine->recv_slots_addr = r->bufs.recv_slots.mem.addr;
	mine->recv_meta_addr = r->bufs.recv_meta.mem.addr;
	mine->rank = r->rank;
	mine->qkey = r->qkey;
	mine->recv_slots_rkey = r->bufs.recv_slots.mr->rkey;
	mine->recv_meta_rkey = r->bufs.recv_meta.mr->rkey;
	for (uint32_t i = 0; i < r->nranks; i++) {
		if (i != r->rank)
			mine->qp_num[i] = r->peer[i].qp.qp_num;
	}
}

int a2a_rank_setup(struct a2a_rank *r, uint32_t rank, uint32_t nranks, const char *device_name,
		   int gpu_index, const char *root_host, uint16_t port)
{
	struct peer_info mine;
	int ret;

	memset(r, 0, sizeof(*r));
	if (nranks < 2 || nranks > A2A_MAX_RANKS || rank >= nranks) {
		fprintf(stderr, "rank %u of %u is not valid (2 to %d ranks)\n", rank, nranks,
			A2A_MAX_RANKS);
		return -EINVAL;
	}
	r->rank = rank;
	r->nranks = nranks;

	r->peer = (struct a2a_peer *)calloc(nranks, sizeof(*r->peer));
	r->info = (struct peer_info *)calloc(nranks, sizeof(*r->info));
	r->qkey = a2a_random_qkey();
	if (!r->peer || !r->info || r->qkey == 0) {
		ret = -ENOMEM;
		goto err;
	}

	r->dp = a2a_dp_open(EFA_CUDA_DP_VERSION_MAJOR, EFA_CUDA_DP_VERSION_MINOR,
			    EFA_CUDA_DP_VERSION_SUBMINOR);
	if (!r->dp) {
		ret = -ENOTSUP;
		goto err;
	}

	ret = a2a_device_open(&r->dev, device_name);
	if (ret != 0)
		goto err;
	if (a2a_device_check_caps(&r->dev, stderr) != 0) {
		ret = -ENOTSUP;
		goto err;
	}
	ret = a2a_gpu_init(gpu_index);
	if (ret != 0)
		goto err;
	r->gpu_ready = true;

	ret = a2a_buffers_create(&r->dev, &r->bufs, nranks);
	for (uint32_t i = 0; ret == 0 && i < nranks; i++) {
		if (i != rank)
			ret = peer_create_queues(r, &r->peer[i]);
	}
	if (ret != 0)
		goto err;

	fill_my_info(r, &mine);
	ret = a2a_allgather(rank, nranks, root_host, port, &mine, r->info);
	if (ret != 0) {
		fprintf(stderr, "rank %u: the startup exchange failed: %s\n", rank, strerror(-ret));
		goto err;
	}

	for (uint32_t i = 0; ret == 0 && i < nranks; i++) {
		if (i != rank)
			ret = peer_create_ah(r, &r->peer[i], &r->info[i]);
	}
	if (ret == 0)
		ret = gpu_queues_create(r);
	if (ret == 0)
		ret = gpu_job_create(r);
	if (ret != 0)
		goto err;
	return 0;

err:
	a2a_rank_teardown(r);
	return ret;
}

void a2a_rank_teardown(struct a2a_rank *r)
{
	uint32_t n = r->peer ? r->nranks : 0;

	/* 1. Nothing on the GPU may reach a send ring or doorbell from here on. */
	for (uint32_t i = 0; i < n; i++)
		a2a_qp_unmap_from_gpu(&r->peer[i].qp);

	/* 2. The queue descriptions the kernels used, and the library that wrote them. */
	if (r->gpu_ready) {
		if (r->job.routes)
			cuMemFree(r->job.routes);
		gpu_queues_free(&r->gpu);
	}
	if (r->dp)
		efa_cuda_host_context_destroy(r->dp);

	/* 3. Address handles. */
	for (uint32_t i = 0; i < n; i++) {
		if (r->peer[i].ah)
			ibv_destroy_ah(r->peer[i].ah);
	}

	/* 4. Data buffers: each registration first, then the GPU memory under it. */
	a2a_buffers_destroy(&r->bufs);

	/* 5. Queue pairs, then their completion queues and the GPU memory of the rings. */
	for (uint32_t i = 0; i < n; i++)
		a2a_qp_destroy(&r->peer[i].qp);
	for (uint32_t i = 0; i < n; i++) {
		a2a_cq_destroy(&r->peer[i].recv_cq);
		a2a_cq_destroy(&r->peer[i].send_cq);
	}

	/* 6. The GPU context, then the protection domain and the device. */
	if (r->gpu_ready)
		a2a_gpu_fini();
	a2a_device_close(&r->dev);

	free(r->info);
	free(r->peer);
	memset(r, 0, sizeof(*r));
}
