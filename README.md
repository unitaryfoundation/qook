# qook
Pure language standard, "safe" Rust bindings for the pure C++11/OpenCL Qrack quantum computer simulator library

(**Qook** is just pure Qrack.)

To use this package, it's helpful to be familiar with [unitaryfund/qrack](https://github.com/unitaryfund/qrack). Users gain **much** more control over options by building **unitaryfund/qrack** from source.

**Performance can benefit greatly from following the [Qrack repository "Quick Start" and "Power user considerations."](https://github.com/unitaryfund/qrack/blob/main/README.md#quick-start)**

You must install the Qrack library in order to use this library crate. (See the [Qrack releases page](https://github.com/unitaryfund/qrack/releases) for details.) `cargo` will dynamically link [`qook`](https://github.com/unitaryfund/qook) against your system installation of Qrack.

Import and instantiate [`QrackSimulator`](https://github.com/unitaryfund/qook/blob/main/src/qrack_simulator.rs) instances. This simulator can perform arbitrary single qubit and controlled-single-qubit gates, as well as other specific gates like `SWAP`.

Any 2x2 bit operator matrix is represented by an array of 8 (real) floating point numbers, grouped in immediate pairs of real then imaginary components of complex numbers, then in [**row-major order**](https://en.wikipedia.org/wiki/Row-_and_column-major_order).

Primitive and vector "`b`" parameters represent [**Pauli operator bases**](https://en.wikipedia.org/wiki/Pauli_matrices). They are specified according to the enumeration of the [`Pauli`](https://github.com/unitaryfund/qook/blob/main/src/pauli.rs) class.

`MC[x]` and `MAC[x]` methods are controlled single bit gates, with as many control qubits as you specify via the Rust vector `c` argument. `MCX` is multiply-controlled Pauli X, and `MACX` is "anti-"controlled Pauli X, i.e. "anti-control" activates the gate if all control bits are specifically **off**, as opposed to **on**.

The Qrack installation binary directory contains a `qrack_cl_precompile` executable for your platform, to compile OpenCL kernels once, beforehand, avoiding the need to recompile "just-in-time" every time that you load this library in a binary executable. If you no longer want to use precompiled kernels, or if precompilation fails, just delete the `~/.qrack` directory, or the equivalent `.qrack` sub-directory in the user home folder of your operating system.

[`QrackBridge`](https://github.com/unitaryfund/qook/blob/main/src/qrack_bridge.rs) wraps Qrack's `QBridge` ("bridged patching": a matrix product state whose sites are whole Qrack simulators), mirroring PyQrack's `QrackBridge`. Construct one with `QrackBridge::new(qubit_count, max_bonds, patches)`, or `QrackBridge::new_with_options(qubit_count, QrackBridgeOptions { .. })` for the full set of options (`Default` matches PyQrack's defaults). It supports single-qubit gates, controlled gates (one control may cross patches; several controls only when all qubits share a patch), `swap`/`iswap`/`fsim`, `deferred(|b| { .. })` blocks that truncate once at their end, exact sampling (`measure_shots`, and `measure_shots_words` past 64 qubits), mid-circuit measurement, Pauli expectation values, and bond and truncation statistics. Unlike the simulator API, `QrackBridge` gate matrices are always `f64`.

The Rust bindings to the shared library are generated at build time (with `bindgen`) from `include/pinvoke_api.hpp` and your installed Qrack's `qrack/common/config.h`, so they match its build options. If Qrack is installed outside the default include path, pass it with, e.g., `BINDGEN_EXTRA_CLANG_ARGS="-I/path/to/qrack/include"` (and `RUSTFLAGS="-L /path/to/qrack/lib"` to link). Build against a double-precision (`FPPOW=6`) Qrack with `--no-default-features --features use_f64`. Run the integration tests with `cargo test`.

The API is meant to exactly mirror (Python-based) PyQrack. See [https://pyqrack.readthedocs.io/en/latest/](https://pyqrack.readthedocs.io/en/latest/) for an API reference.

Please feel welcome to open an issue, if you'd like help. 😃

**For their work on PyQrack, special thanks go to Zeeshan Ahmed, for bug fixes and design suggestions, Ashish Panigrahi, for documentation and design suggestions, WingCode, for documentation, and to the broader community of Qrack contributors, for years of happy Qracking! You rock!**
