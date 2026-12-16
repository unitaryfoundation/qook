extern crate bindgen;

fn main() {
    // Tell cargo to tell rustc to link the system qrack
    // shared library.
    println!("cargo:rustc-link-lib=qrack_pinvoke");

    // Tell cargo to invalidate the built crate whenever the wrapper changes
    println!("cargo:rerun-if-changed=include/pinvoke_api.hpp", );
    // (Include paths for a Qrack installation outside the system default go through this variable.)
    println!("cargo:rerun-if-env-changed=BINDGEN_EXTRA_CLANG_ARGS");

    // The bindgen::Builder is the main entry point
    // to bindgen, and lets you build up options for
    // the resulting bindings.
    let bindings = bindgen::Builder::default()
        // The input header we would like to generate
        // bindings for.
        .header("include/pinvoke_api.hpp")
        // Tell cargo to invalidate the built crate whenever any of the
        // included header files changed.
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        // Finish the builder and generate the bindings.A
        .generate()
        // Unwrap the Result and panic on failure.
        .expect("Unable to generate bindings");

    // Write the bindings to $OUT_DIR/qrack_system.rs (included by src/qrack_system.rs). They depend on the
    // installed Qrack's qrack/common/config.h (e.g. FPPOW sets real1_s), so they are generated per build, and
    // never written into the source tree (which also lets `cargo publish` verify the package).
    let out_path = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("qrack_system.rs");
    bindings
        .write_to_file(out_path)
        .expect("Couldn't write bindings!");
}
