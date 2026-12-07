# SPDX-License-Identifier: Apache-2.0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

# Two parts of the example need neither a CUDA toolkit nor an EFA device, so
# they are unit-tested here: the layout helpers in common.h, which the host
# setup and the device kernels share, and the startup exchange in bootstrap.cpp,
# which is plain TCP. Those tests are all this Makefile builds today; the
# kernels need nvcc and are added separately, so that `make test` keeps working
# on a machine with no GPU.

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

ifeq ($(HAVE_EFADV)$(HAVE_CUDA),yesyes)
HOST_PROGS = $(BUILDDIR)/capcheck $(BUILDDIR)/alltoall
endif

all: $(TESTS) $(HOST_PROGS)

HOST_SETUP = host_setup.cpp bootstrap.cpp
HOST_SETUP_DEPS = $(HOST_SETUP) host_setup.h bootstrap.h common.h
HOST_FLAGS = $(CXXFLAGS) $(INCLUDES) -I$(CUDA_HOME)/include
HOST_LIBS = -libverbs -lefa -lcuda

$(BUILDDIR)/capcheck: capcheck.cpp $(HOST_SETUP_DEPS) | $(BUILDDIR)
	$(CXX) $(HOST_FLAGS) capcheck.cpp $(HOST_SETUP) -o $@ $(HOST_LIBS)

$(BUILDDIR)/alltoall: main.cpp $(HOST_SETUP_DEPS) | $(BUILDDIR)
	$(CXX) $(HOST_FLAGS) main.cpp $(HOST_SETUP) -o $@ $(HOST_LIBS)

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
