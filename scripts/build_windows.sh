#!/usr/bin/env bash
# Cross-compiles ember.exe for Windows from this Linux workspace.
# The workspace can't download rustup's Windows target, so this uses Ubuntu's
# packaged Rust 1.89 + its standard library source, built for Windows on the fly.
#
# One-time setup (already done if the files exist):
#   apt-get install -y rustc-1.89 cargo-1.89 rust-1.89-src gcc-mingw-w64-x86-64
#   cp -r /usr/src/rustc-1.89.0/library ~/rustsrc/   # then re-add windows-targets to std/Cargo.toml
#   build rsbegin.o / rsend.o from library/rtstartup into the 1.89 sysroot
set -euo pipefail
cd "$(dirname "$0")/.."
CPU="${1:-x86-64-v3}"  # AVX2: the user's i3-1115G4 supports it; pass x86-64-v2 for older PCs
export RUSTC=/usr/bin/rustc-1.89
export RUSTC_BOOTSTRAP=1
export __CARGO_TESTS_ONLY_SRC_ROOT=/home/claude/rustsrc/library
export CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc
export RUSTFLAGS="-C target-cpu=$CPU -C link-arg=-static"
cargo-1.89 build --release -Zbuild-std=std,panic_abort --target x86_64-pc-windows-gnu \
  --target-dir /home/claude/winbuild
mkdir -p dist
cp /home/claude/winbuild/x86_64-pc-windows-gnu/release/ember.exe "dist/ember.exe"
echo "built dist/ember.exe ($CPU)"
