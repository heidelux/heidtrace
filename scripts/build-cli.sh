#!/usr/bin/env bash
# Build the heidtrace CLI as one static Linux binary and install it.
#
# Usage: bash scripts/build-cli.sh [install-dir]
#
# Needs a Rust toolchain with the x86_64-unknown-linux-musl target
# (rustup target add x86_64-unknown-linux-musl). The binary has no runtime
# dependencies, so it can be built on one machine and copied to another.
# The default install directory is ~/.local/bin. Nothing outside it changes.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${1:-$HOME/.local/bin}
TARGET=x86_64-unknown-linux-musl

cargo build --release --target "$TARGET" --manifest-path "$ROOT/cli/Cargo.toml"
BIN=${CARGO_TARGET_DIR:-$ROOT/cli/target}/$TARGET/release/heidtrace
mkdir -p "$DEST"
install -m 755 "$BIN" "$DEST/heidtrace"
echo "installed $DEST/heidtrace ($("$DEST/heidtrace" --version))"
