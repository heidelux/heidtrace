#!/usr/bin/env bash
# Build the heidtrace CLI as one Linux binary and install it.
#
# Usage: bash scripts/build-cli.sh [install-dir]
#
# Needs a Rust toolchain (rustup). The binary depends only on glibc, so it can
# be built on one machine and copied to another with the same or a newer
# glibc. It is not linked statically because launch-mix opens libcuda.so.1
# with dlopen. The default install directory is ~/.local/bin. Nothing outside
# it changes.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HOME/.local/bin}
TARGET=x86_64-unknown-linux-gnu

cargo build --release --target "$TARGET" --manifest-path "$ROOT/cli/Cargo.toml"
BIN=${CARGO_TARGET_DIR:-$ROOT/cli/target}/$TARGET/release/heidtrace
mkdir -p "$DEST"
install -m 755 "$BIN" "$DEST/heidtrace"
echo "installed $DEST/heidtrace ($("$DEST/heidtrace" --version))"
