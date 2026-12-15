# SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
# Shared build rules for every probe in probes/<name>/.
# Adapted from bpftime example/gpu/cuda_api_trace/Makefile and uses the
# libbpf, bpftool, and vmlinux.h copies shipped with bpftime.
#
# A probe Makefile sets APP (the loader name, also <APP>.bpf.c and <APP>.h)
# and includes this file:
#
#   APP := host_events
#   include ../common.mk
#
# Build (clang, libelf, and zlib are needed):
#   make BPFTIME_SRC=/path/to/bpftime

BPFTIME_SRC ?= $(HOME)/bpftime
THIRD_PARTY := $(BPFTIME_SRC)/third_party

OUTPUT := .output
CLANG ?= clang
LIBBPF_SRC := $(THIRD_PARTY)/libbpf/src
BPFTOOL_SRC := $(THIRD_PARTY)/bpftool/src
LIBBPF_OBJ := $(abspath $(OUTPUT)/libbpf.a)
BPFTOOL_OUTPUT ?= $(abspath $(OUTPUT)/bpftool)
BPFTOOL ?= $(BPFTOOL_OUTPUT)/bootstrap/bpftool
ARCH ?= $(shell uname -m | sed 's/x86_64/x86/' | sed 's/aarch64/arm64/')
VMLINUX := $(THIRD_PARTY)/vmlinux/$(ARCH)/vmlinux.h
INCLUDES := -I$(OUTPUT) -I. -I$(THIRD_PARTY)/libbpf/include/uapi -I$(dir $(VMLINUX))
CFLAGS := -g -Wall
BPF_CFLAGS ?=
EXTRA_DEPS ?=
ALL_LDFLAGS := $(LDFLAGS) $(EXTRA_LDFLAGS)

# If a conda or micromamba environment is active, libelf and zlib are taken
# from it (useful when the system has no development headers).
ifneq ($(CONDA_PREFIX),)
ENV_CFLAGS := -I$(CONDA_PREFIX)/include
ENV_LDFLAGS := -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
CFLAGS += $(ENV_CFLAGS)
ALL_LDFLAGS += $(ENV_LDFLAGS)
endif

APPS = $(APP)

CLANG_BPF_SYS_INCLUDES ?= $(shell $(CLANG) -v -E - </dev/null 2>&1 \
	| sed -n '/<...> search starts here:/,/End of search list./{ s| \(/.*\)|-idirafter \1|p }')

ifeq ($(V),1)
	Q =
	msg =
else
	Q = @
	msg = @printf '  %-8s %s%s\n' "$(1)" "$(patsubst $(abspath $(OUTPUT))/%,%,$(2))" "$(if $(3), $(3))";
	MAKEFLAGS += --no-print-directory
endif

.PHONY: all clean check-src
all: check-src $(APPS)

check-src:
	@test -f $(VMLINUX) || { echo "bpftime source not found at $(BPFTIME_SRC)"; exit 1; }

clean:
	$(call msg,CLEAN)
	$(Q)rm -rf $(OUTPUT) $(APPS)

$(OUTPUT) $(OUTPUT)/libbpf $(BPFTOOL_OUTPUT):
	$(call msg,MKDIR,$@)
	$(Q)mkdir -p $@

$(LIBBPF_OBJ): $(wildcard $(LIBBPF_SRC)/*.[ch] $(LIBBPF_SRC)/Makefile) | $(OUTPUT)/libbpf
	$(call msg,LIB,$@)
	$(Q)$(MAKE) -C $(LIBBPF_SRC) BUILD_STATIC_ONLY=1 \
		    OBJDIR=$(dir $@)/libbpf DESTDIR=$(dir $@) \
		    INCLUDEDIR= LIBDIR= UAPIDIR= \
		    EXTRA_CFLAGS="$(ENV_CFLAGS)" \
		    install

$(BPFTOOL): | $(BPFTOOL_OUTPUT)
	$(call msg,BPFTOOL,$@)
	$(Q)$(MAKE) ARCH= CROSS_COMPILE= OUTPUT=$(BPFTOOL_OUTPUT)/ -C $(BPFTOOL_SRC) \
		    EXTRA_CFLAGS="$(ENV_CFLAGS)" EXTRA_LDFLAGS="$(ENV_LDFLAGS)" bootstrap

$(OUTPUT)/%.bpf.o: %.bpf.c $(APP).h $(EXTRA_DEPS) $(LIBBPF_OBJ) $(VMLINUX) | $(OUTPUT) $(BPFTOOL)
	$(call msg,BPF,$@)
	$(Q)$(CLANG) -g -O2 -target bpf $(BPF_CFLAGS) -D__TARGET_ARCH_$(ARCH) \
		     $(INCLUDES) $(CLANG_BPF_SYS_INCLUDES) \
		     -c $(filter %.c,$^) -o $(patsubst %.bpf.o,%.tmp.bpf.o,$@)
	$(Q)$(BPFTOOL) gen object $@ $(patsubst %.bpf.o,%.tmp.bpf.o,$@)

$(OUTPUT)/%.skel.h: $(OUTPUT)/%.bpf.o | $(OUTPUT) $(BPFTOOL)
	$(call msg,GEN-SKEL,$@)
	$(Q)$(BPFTOOL) gen skeleton $< > $@

$(OUTPUT)/$(APP).o: $(OUTPUT)/$(APP).skel.h

$(OUTPUT)/%.o: %.c $(APP).h $(EXTRA_DEPS) | $(OUTPUT)
	$(call msg,CC,$@)
	$(Q)$(CC) $(CFLAGS) $(INCLUDES) -c $(filter %.c,$^) -o $@

$(APPS): %: $(OUTPUT)/%.o $(LIBBPF_OBJ) | $(OUTPUT)
	$(call msg,BINARY,$@)
	$(Q)$(CC) $(CFLAGS) $^ $(ALL_LDFLAGS) -lelf -lz -o $@

.DELETE_ON_ERROR:
.SECONDARY:
