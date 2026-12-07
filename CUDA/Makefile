CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
INCLUDES = -Ihost -Icommon -Idevice

BUILDDIR = build

all: $(BUILDDIR)/libefacudadp.so

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/libefacudadp.so: $(BUILDDIR)/efa_cuda_dp.o | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -shared -o $@ $^

$(BUILDDIR)/efa_cuda_dp.o: host/efa_cuda_dp.cpp host/efa_cuda_dp.h \
			   common/efa_cuda_dp_types.h \
			   common/efa_cuda_dp_version.h common/efa_io_defs.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -fPIC -c $< -o $@

$(BUILDDIR)/efa_cuda_dp_test: tests/efa_cuda_dp_test.cpp $(BUILDDIR)/efa_cuda_dp.o \
			      host/efa_cuda_dp.h common/efa_cuda_dp_types.h \
			      common/efa_cuda_dp_version.h | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) $(INCLUDES) $(filter %.cpp %.o,$^) -o $@

test: $(BUILDDIR)/efa_cuda_dp_test
	$(BUILDDIR)/efa_cuda_dp_test

# Not part of `all`. The examples need more than the library does (the EFA
# headers of rdma-core, a CUDA toolkit with nvcc) and EFA hardware to run.
# Each example's Makefile builds what the machine it is on can build.
examples: $(BUILDDIR)/libefacudadp.so
	$(MAKE) -C examples/alltoall

clean:
	rm -rf $(BUILDDIR)
	$(MAKE) -C examples/alltoall clean

.PHONY: all test examples clean
