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

ifeq ($(HAVE_EFADV),yes)
HOST_PROGS = $(BUILDDIR)/capcheck
endif

all: $(TESTS) $(HOST_PROGS)

$(BUILDDIR)/capcheck: capcheck.cpp host_setup.cpp host_setup.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) capcheck.cpp host_setup.cpp -o $@ -libverbs -lefa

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
