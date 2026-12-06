# Locked dependencies and licenses

The project is licensed under [GPL-3.0-or-later](../LICENSE). The Cargo dependencies below are resolved by [Cargo.lock](../Cargo.lock) and retain their own licenses. The inventory reproduces Cargo package license metadata. See the linked crate versions for complete notices and the terms for bundled native source. Source builds use the Rust standard library from the installed toolchain and `FindBin` from the local Perl installation.

| Crate | Version | License declared by the crate |
| --- | --- | --- |
| [adler2](https://crates.io/crates/adler2/2.0.1) | 2.0.1 | `0BSD OR MIT OR Apache-2.0` |
| [bitflags](https://crates.io/crates/bitflags/2.13.1) | 2.13.1 | `MIT OR Apache-2.0` |
| [cc](https://crates.io/crates/cc/1.4.4) | 1.4.4 | `MIT OR Apache-2.0` |
| [cfg-if](https://crates.io/crates/cfg-if/1.0.4) | 1.0.4 | `MIT OR Apache-2.0` |
| [crc32fast](https://crates.io/crates/crc32fast/1.5.0) | 1.5.0 | `MIT OR Apache-2.0` |
| [find-msvc-tools](https://crates.io/crates/find-msvc-tools/0.1.11) | 0.1.11 | `MIT OR Apache-2.0` |
| [flate2](https://crates.io/crates/flate2/1.1.9) | 1.1.9 | `MIT OR Apache-2.0` |
| [libc](https://crates.io/crates/libc/0.2.185) | 0.2.185 | `MIT OR Apache-2.0` |
| [libmimalloc-sys](https://crates.io/crates/libmimalloc-sys/0.1.49) | 0.1.49 | `MIT` |
| [libz-sys](https://crates.io/crates/libz-sys/1.1.29) | 1.1.29 | `MIT OR Apache-2.0` |
| [lock_api](https://crates.io/crates/lock_api/0.4.14) | 0.4.14 | `MIT OR Apache-2.0` |
| [mimalloc](https://crates.io/crates/mimalloc/0.1.52) | 0.1.52 | `MIT` |
| [miniz_oxide](https://crates.io/crates/miniz_oxide/0.8.9) | 0.8.9 | `MIT OR Zlib OR Apache-2.0` |
| [parking_lot](https://crates.io/crates/parking_lot/0.12.5) | 0.12.5 | `MIT OR Apache-2.0` |
| [parking_lot_core](https://crates.io/crates/parking_lot_core/0.9.12) | 0.9.12 | `MIT OR Apache-2.0` |
| [pkg-config](https://crates.io/crates/pkg-config/0.3.34) | 0.3.34 | `MIT OR Apache-2.0` |
| [redox_syscall](https://crates.io/crates/redox_syscall/0.5.18) | 0.5.18 | `MIT` |
| [scopeguard](https://crates.io/crates/scopeguard/1.2.0) | 1.2.0 | `MIT OR Apache-2.0` |
| [shlex](https://crates.io/crates/shlex/2.0.1) | 2.0.1 | `MIT OR Apache-2.0` |
| [simd-adler32](https://crates.io/crates/simd-adler32/0.3.9) | 0.3.9 | `MIT` |
| [smallvec](https://crates.io/crates/smallvec/1.16.0) | 1.16.0 | `MIT OR Apache-2.0` |
| [vcpkg](https://crates.io/crates/vcpkg/0.2.15) | 0.2.15 | `MIT/Apache-2.0` |
| [windows-link](https://crates.io/crates/windows-link/0.2.1) | 0.2.1 | `MIT OR Apache-2.0` |

`libmimalloc-sys` builds the upstream mimalloc C implementation, which retains its MIT license. `libz-sys` provides zlib bindings. Follow the linked package and system zlib notices for native dependencies.
