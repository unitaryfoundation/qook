// Raw FFI bindings to the Qrack shared library ("qrack_pinvoke").
//
// Generated at build time by build.rs (bindgen) from include/pinvoke_api.hpp and the installed Qrack's
// qrack/common/config.h, so they always match the linked library's build options (e.g. FPPOW, for real1_s).

#![allow(non_upper_case_globals, non_camel_case_types, non_snake_case, dead_code)]

include!(concat!(env!("OUT_DIR"), "/qrack_system.rs"));
