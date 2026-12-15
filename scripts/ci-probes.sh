#!/usr/bin/env bash
# Compile every probe without a bpftime checkout: the eBPF programs with clang
# for the BPF target, their skeletons with bpftool, and the loaders against
# the system libbpf. Used by CI to catch build errors; it does not run them.
#
# Usage: bash scripts/ci-probes.sh
# Needs: clang, bpftool, libbpf-dev, libelf-dev, zlib1g-dev, and a kernel with
# BTF (/sys/kernel/btf/vmlinux) to generate vmlinux.h. VMLINUX=<file> uses a
# given vmlinux.h instead.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
BPFTOOL=${BPFTOOL:-bpftool}
ARCH=$(uname -m | sed 's/x86_64/x86/; s/aarch64/arm64/')

if [ -n "${VMLINUX:-}" ]; then
  cp "$VMLINUX" "$WORK/vmlinux.h"
else
  "$BPFTOOL" btf dump file /sys/kernel/btf/vmlinux format c >"$WORK/vmlinux.h"
fi

fail=0
for dir in "$ROOT"/probes/*/; do
  name=$(basename "$dir")
  app=${name//-/_}
  [ -f "$dir/$app.bpf.c" ] || continue
  out="$dir/.output"
  mkdir -p "$out"
  echo "== $name"
  # Extra clang flags a probe asks for in its Makefile (BPF_CFLAGS := ...).
  bpf_cflags=$(sed -n 's/^BPF_CFLAGS *:= *//p' "$dir/Makefile")
  # vmlinux.h from bpftool has anonymous members clang warns about.
  if clang -g -O2 -Wall -Wno-missing-declarations -target bpf $bpf_cflags -D__TARGET_ARCH_"$ARCH" \
       -I"$WORK" -I"$dir" -c "$dir/$app.bpf.c" -o "$out/$app.bpf.o" &&
     "$BPFTOOL" gen skeleton "$out/$app.bpf.o" >"$out/$app.skel.h" &&
     cc -g -Wall -I"$out" -I"$dir" "$dir/$app.c" -o "$WORK/$app" -lbpf -lelf -lz; then
    progs=$(llvm-objdump -h "$out/$app.bpf.o" 2>/dev/null | grep -cE ' (kretprobe|kprobe|uretprobe|uprobe)' || true)
    echo "   ok: $progs probe sections"
  else
    echo "   FAILED"
    fail=1
  fi
done
exit $fail
