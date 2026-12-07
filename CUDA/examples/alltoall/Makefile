# SPDX-License-Identifier: Apache-2.0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

# Two parts of the example need neither a CUDA toolkit nor an EFA device, so
# they are unit-tested here: the layout helpers in common.h, which the host
# setup and the device kernels share, and the startup exchange in bootstrap.cpp,
# which is plain TCP. `make test` builds and runs only those, so it works on a
# machine with no GPU. The programs that need an EFA device, a GPU and nvcc are
# built by `make` and only where those are present.

CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
INCLUDES = -I.

BUILDDIR = build

TESTS = $(BUILDDIR)/common_test $(BUILDDIR)/bootstrap_test

# The host setup needs the EFA extension header from rdma-core. Build it only
# where that header exists, so the tests above still build everywhere else.
HAVE_EFADV := $(shell echo '\#include <infiniband/efadv.h>' | $(CXX) -E -x c++ - >/dev/null 2>&1 && echo yes)

# It also places queues in GPU memory, which needs the CUDA driver header and
# library. Neither nvcc nor the CUDA runtime is involved yet.
CUDA_HOME ?= /usr/local/cuda
HAVE_CUDA := $(shell test -f $(CUDA_HOME)/include/cuda.h && echo yes)

# The example itself also has kernels, which need nvcc.
NVCC := $(shell command -v nvcc 2>/dev/null || ls $(CUDA_HOME)/bin/nvcc 2>/dev/null)

ifeq ($(HAVE_EFADV)$(HAVE_CUDA),yesyes)
HOST_PROGS = $(BUILDDIR)/capcheck
ifneq ($(NVCC),)
HOST_PROGS += $(BUILDDIR)/alltoall
endif
endif

all: $(TESTS) $(HOST_PROGS)
ifneq ($(HAVE_EFADV)$(HAVE_CUDA),yesyes)
	@echo "alltoall: built the unit tests only; capcheck and alltoall need" \
	      "<infiniband/efadv.h> and a CUDA toolkit under $(CUDA_HOME)"
else ifeq ($(NVCC),)
	@echo "alltoall: built capcheck only; alltoall also needs nvcc"
endif

HOST_SETUP = host_setup.cpp bootstrap.cpp
HOST_SETUP_DEPS = $(HOST_SETUP) host_setup.h bootstrap.h common.h
HOST_FLAGS = $(CXXFLAGS) $(INCLUDES) -I$(DP_DIR)/host -I$(CUDA_HOME)/include
HOST_LIBS = -L$(DP_DIR)/build -lefacudadp -Wl,-rpath,'$$ORIGIN/../$(DP_DIR)/build' \
	    -libverbs -lefa -lcuda

# The DP Direct host library, built by its own Makefile two directories up.
DP_DIR = ../..
DP_LIB = $(DP_DIR)/build/libefacudadp.so

$(DP_LIB):
	$(MAKE) -C $(DP_DIR) all

$(BUILDDIR)/capcheck: capcheck.cpp $(HOST_SETUP_DEPS) $(DP_LIB) | $(BUILDDIR)
	$(CXX) $(HOST_FLAGS) capcheck.cpp $(HOST_SETUP) -o $@ $(HOST_LIBS)

$(BUILDDIR)/kernels.o: kernels.cu kernels.h common.h $(DP_DIR)/device/efa_cuda_dp_impl.cuh | $(BUILDDIR)
	$(NVCC) -O2 $(INCLUDES) -I$(DP_DIR)/device -c kernels.cu -o $@

$(BUILDDIR)/alltoall: main.cpp kernels.h $(BUILDDIR)/kernels.o $(HOST_SETUP_DEPS) $(DP_LIB) | $(BUILDDIR)
	$(CXX) $(HOST_FLAGS) main.cpp $(HOST_SETUP) $(BUILDDIR)/kernels.o -o $@ $(HOST_LIBS) \
		-L$(CUDA_HOME)/lib64 -lcudart -Wl,-rpath,$(CUDA_HOME)/lib64

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/common_test: common_test.cpp common.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< -o $@

$(BUILDDIR)/bootstrap_test: bootstrap_test.cpp bootstrap.cpp bootstrap.h common.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) bootstrap_test.cpp bootstrap.cpp -o $@

test: $(TESTS)
	$(BUILDDIR)/common_test
	$(BUILDDIR)/bootstrap_test

clean:
	rm -rf $(BUILDDIR)

.PHONY: all test clean
