// (C) Daniel Strano and the Qrack contributors 2017-2026. All rights reserved.
//
// QrackBridge: Rust bindings for Qrack's QBridge ("bridged patching": an MPS whose sites are whole Qrack
// simulators), mirroring PyQrack's pyqrack.QrackBridge.
//
// By (Anthropic) Claude and Dan Strano
//
// Use of this source code is governed by an MIT-style license that can be
// found in the LICENSE file or at https://opensource.org/licenses/MIT.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};

use pauli::Pauli;
use qrack_error::QrackError;
use qrack_system;

#[cfg(feature = "use_f32")]
type Float = f32;

#[cfg(feature = "use_f64")]
type Float = f64;

const X_MTRX: [f64; 8] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];
const Y_MTRX: [f64; 8] = [0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0];
const Z_MTRX: [f64; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0];
const H_MTRX: [f64; 8] = [
    std::f64::consts::FRAC_1_SQRT_2, 0.0, std::f64::consts::FRAC_1_SQRT_2, 0.0,
    std::f64::consts::FRAC_1_SQRT_2, 0.0, -std::f64::consts::FRAC_1_SQRT_2, 0.0,
];
const S_MTRX: [f64; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
const ADJS_MTRX: [f64; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0];
const T_MTRX: [f64; 8] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2,
];
const ADJT_MTRX: [f64; 8] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, std::f64::consts::FRAC_1_SQRT_2, -std::f64::consts::FRAC_1_SQRT_2,
];

/// How a bond is truncated when it exceeds `max_bonds`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Truncation {
    /// Keep the largest Schmidt values.
    Greedy,
    /// Sample which Schmidt values to keep, by the Born rule.
    Born,
}

/// Construction options for `QrackBridge` (defaults match PyQrack's `QrackBridge`).
#[derive(Clone, Debug)]
pub struct QrackBridgeOptions {
    /// Maximum bond qubits per cut (bond dimension 2^max_bonds).
    pub max_bonds: u64,
    /// Number of patches (1 <= patches <= qubit_count).
    pub patches: u64,
    /// Close the chain into a ring (only takes effect for 3 or more patches).
    pub wrap: bool,
    pub truncation: Truncation,
    /// Bonds allowed to accumulate past max_bonds before a flush (0: flush eagerly).
    pub lazy_bonds: u64,
    /// Maximum qubits per patch engine, data plus bonds (0: no limit).
    pub max_patch_qubits: u64,
    /// Sampler seed (None: random).
    pub seed: Option<u64>,
    // Patch engine layer stack, as for QrackSimulator::new_layers():
    pub is_tensor_network: bool,
    pub is_schmidt_decompose: bool,
    pub is_schmidt_decompose_multi: bool,
    pub is_stabilizer_hybrid: bool,
    pub is_binary_decision_tree: bool,
    pub is_paged: bool,
    pub is_cpu_gpu_hybrid: bool,
    pub is_gpu: bool,
}

impl Default for QrackBridgeOptions {
    fn default() -> Self {
        Self {
            max_bonds: 6,
            patches: 2,
            wrap: false,
            truncation: Truncation::Greedy,
            lazy_bonds: 0,
            max_patch_qubits: 0,
            seed: None,
            is_tensor_network: true,
            is_schmidt_decompose: true,
            is_schmidt_decompose_multi: false,
            is_stabilizer_hybrid: false,
            is_binary_decision_tree: false,
            is_paged: true,
            is_cpu_gpu_hybrid: true,
            is_gpu: true,
        }
    }
}

pub struct QrackBridge {
    // Interface to Qrack's QBridge.
    //
    // Logical qubits are split into `patches` contiguous blocks, each its own Qrack simulator; entanglement
    // between neighboring patches is carried by "bond" qubits, truncated to `max_bonds` per cut.
    //
    // Attributes:
    //     bid(u64): Corresponding bridge id (a separate id space from QrackSimulator's).
    bid: u64,
    n: u64,
    patches: u64,
}

impl Clone for QrackBridge {
    fn clone(&self) -> Self {
        let bid;
        unsafe {
            bid = qrack_system::init_qbridge_clone(self.bid);
        }
        Self { bid, n: self.n, patches: self.patches }
    }
}

impl Drop for QrackBridge {
    fn drop(&mut self) {
        unsafe {
            qrack_system::destroy_qbridge(self.bid);
        }
    }
}

fn random_seed() -> u64 {
    let mut h = RandomState::new().build_hasher();
    if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        h.write_u128(d.as_nanos());
    }
    h.finish()
}

impl QrackBridge {
    // constructors

    pub fn new(qubit_count: u64, max_bonds: u64, patches: u64) -> Result<Self, QrackError> {
        // QrackBridge with the default options otherwise (see QrackBridgeOptions).
        Self::new_with_options(qubit_count, QrackBridgeOptions { max_bonds, patches, ..Default::default() })
    }

    pub fn new_with_options(qubit_count: u64, o: QrackBridgeOptions) -> Result<Self, QrackError> {
        if (o.patches < 1) || (o.patches > qubit_count) {
            return Err(QrackError{});
        }
        let seed = o.seed.unwrap_or_else(random_seed);
        let bid;
        unsafe {
            bid = qrack_system::init_qbridge(
                qubit_count,
                o.max_bonds,
                o.patches,
                o.wrap,
                o.truncation == Truncation::Born,
                o.lazy_bonds,
                o.max_patch_qubits,
                seed,
                o.is_tensor_network,
                o.is_schmidt_decompose_multi,
                o.is_schmidt_decompose,
                o.is_stabilizer_hybrid,
                o.is_binary_decision_tree,
                o.is_paged,
                o.is_cpu_gpu_hybrid,
                o.is_gpu,
            );
            if qrack_system::get_qbridge_error(bid) != 0 {
                // (A failed construction still reserves an id.)
                qrack_system::destroy_qbridge(bid);
                return Err(QrackError{});
            }
        }
        Ok(Self { bid, n: qubit_count, patches: o.patches })
    }

    // non-quantum

    pub fn get_error(&self) -> i32 {
        unsafe { qrack_system::get_qbridge_error(self.bid) }
    }

    pub fn check_error(&self) -> Result<(), QrackError> {
        if self.get_error() != 0 {
            return Err(QrackError{});
        }
        Ok(())
    }

    pub fn get_bid(&self) -> u64 {
        self.bid
    }

    pub fn num_qubits(&self) -> u64 {
        self.n
    }

    pub fn num_patches(&self) -> u64 {
        self.patches
    }

    pub fn patch_of(&self, q: u64) -> Result<(u64, u64), QrackError> {
        // (patch, index within patch) of logical qubit q. Patches are contiguous blocks; when the qubit count
        // does not divide evenly, the last patches are one qubit larger (as in PyQrack).
        if q >= self.n {
            return Err(QrackError{});
        }
        let base = self.n / self.patches;
        let rem = self.n % self.patches;
        let mut start = 0u64;
        for p in 0..self.patches {
            let size = base + if p >= (self.patches - rem) { 1 } else { 0 };
            if q < (start + size) {
                return Ok((p, q - start));
            }
            start += size;
        }
        Err(QrackError{})
    }

    // statistics

    pub fn fidelity_estimate(&self) -> f64 {
        // Product of kept Schmidt weight over all truncations so far.
        unsafe { qrack_system::qbridge_get_fidelity_estimate(self.bid) }
    }

    pub fn truncations(&self) -> u64 {
        unsafe { qrack_system::qbridge_get_truncations(self.bid) }
    }

    pub fn flushes(&self) -> u64 {
        unsafe { qrack_system::qbridge_get_flushes(self.bid) }
    }

    pub fn peak_bonds(&self) -> u64 {
        unsafe { qrack_system::qbridge_get_peak_bonds(self.bid) }
    }

    pub fn peak_patch_qubits(&self) -> u64 {
        unsafe { qrack_system::qbridge_get_peak_patch_qubits(self.bid) }
    }

    pub fn bonds(&self) -> Result<Vec<u64>, QrackError> {
        // Live bond qubits per cut (cut c joins patch c to patch c + 1, mod patches on a ring).
        let c;
        unsafe {
            c = qrack_system::qbridge_get_cut_count(self.bid);
        }
        let mut out = vec![0u64; std::cmp::max(c, 1) as usize];
        unsafe {
            qrack_system::qbridge_get_bonds(self.bid, out.as_mut_ptr());
        }
        out.truncate(c as usize);
        self.check_error()?;
        Ok(out)
    }

    // single-qubit gates

    pub fn mtrx(&self, m: &[f64; 8], q: u64) -> Result<(), QrackError> {
        // Arbitrary single-qubit operator: row-major, interleaved (real, imaginary) pairs.
        let mut _m = *m;
        unsafe {
            qrack_system::qbridge_mtrx(self.bid, _m.as_mut_ptr(), q);
        }
        self.check_error()
    }

    pub fn u(&self, q: u64, th: f64, ph: f64, la: f64) -> Result<(), QrackError> {
        unsafe {
            qrack_system::qbridge_u(self.bid, q, th, ph, la);
        }
        self.check_error()
    }

    pub fn x(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&X_MTRX, q) }
    pub fn y(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&Y_MTRX, q) }
    pub fn z(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&Z_MTRX, q) }
    pub fn h(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&H_MTRX, q) }
    pub fn s(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&S_MTRX, q) }
    pub fn adjs(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&ADJS_MTRX, q) }
    pub fn t(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&T_MTRX, q) }
    pub fn adjt(&self, q: u64) -> Result<(), QrackError> { self.mtrx(&ADJT_MTRX, q) }

    // controlled gates
    //
    // One control may cross patches; several controls only when all qubits share a patch.

    pub fn mcmtrx(&self, c: Vec<u64>, m: &[f64; 8], q: u64) -> Result<(), QrackError> {
        let mut _c = c.to_vec();
        let mut _m = *m;
        unsafe {
            qrack_system::qbridge_mcmtrx(self.bid, _c.len() as u64, _c.as_mut_ptr(), _m.as_mut_ptr(), q);
        }
        self.check_error()
    }

    pub fn macmtrx(&self, c: Vec<u64>, m: &[f64; 8], q: u64) -> Result<(), QrackError> {
        // Anti-controlled: fires when every control is |0>.
        let mut _c = c.to_vec();
        let mut _m = *m;
        unsafe {
            qrack_system::qbridge_macmtrx(self.bid, _c.len() as u64, _c.as_mut_ptr(), _m.as_mut_ptr(), q);
        }
        self.check_error()
    }

    pub fn mcx(&self, c: Vec<u64>, q: u64) -> Result<(), QrackError> { self.mcmtrx(c, &X_MTRX, q) }
    pub fn mcy(&self, c: Vec<u64>, q: u64) -> Result<(), QrackError> { self.mcmtrx(c, &Y_MTRX, q) }
    pub fn mcz(&self, c: Vec<u64>, q: u64) -> Result<(), QrackError> { self.mcmtrx(c, &Z_MTRX, q) }
    pub fn macx(&self, c: Vec<u64>, q: u64) -> Result<(), QrackError> { self.macmtrx(c, &X_MTRX, q) }
    pub fn macy(&self, c: Vec<u64>, q: u64) -> Result<(), QrackError> { self.macmtrx(c, &Y_MTRX, q) }
    pub fn macz(&self, c: Vec<u64>, q: u64) -> Result<(), QrackError> { self.macmtrx(c, &Z_MTRX, q) }
    pub fn cx(&self, c: u64, q: u64) -> Result<(), QrackError> { self.mcx(vec![c], q) }
    pub fn cy(&self, c: u64, q: u64) -> Result<(), QrackError> { self.mcy(vec![c], q) }
    pub fn cz(&self, c: u64, q: u64) -> Result<(), QrackError> { self.mcz(vec![c], q) }

    // two-qubit gates

    pub fn swap(&self, q1: u64, q2: u64) -> Result<(), QrackError> {
        unsafe {
            qrack_system::qbridge_swap(self.bid, q1, q2);
        }
        self.check_error()
    }

    pub fn iswap(&self, q1: u64, q2: u64) -> Result<(), QrackError> {
        unsafe {
            qrack_system::qbridge_iswap(self.bid, q1, q2);
        }
        self.check_error()
    }

    pub fn adjiswap(&self, q1: u64, q2: u64) -> Result<(), QrackError> {
        unsafe {
            qrack_system::qbridge_adjiswap(self.bid, q1, q2);
        }
        self.check_error()
    }

    pub fn fsim(&self, th: f64, ph: f64, q1: u64, q2: u64) -> Result<(), QrackError> {
        unsafe {
            qrack_system::qbridge_fsim(self.bid, th, ph, q1, q2);
        }
        self.check_error()
    }

    // truncation control

    pub fn deferred<R, F>(&self, f: F) -> Result<R, QrackError>
    where
        F: FnOnce(&Self) -> Result<R, QrackError>,
    {
        // Run "f" as one deferred block: buffered bonds are truncated once, after the whole block, never inside
        // it. (Blocks nest; the block is closed even if "f" returns an error.)
        unsafe {
            qrack_system::qbridge_begin_deferred(self.bid);
        }
        let result = f(self);
        unsafe {
            qrack_system::qbridge_end_deferred(self.bid);
        }
        let r = result?;
        self.check_error()?;
        Ok(r)
    }

    pub fn flush(&self) -> Result<(), QrackError> {
        // Truncate any buffered bonds now.
        unsafe {
            qrack_system::qbridge_flush(self.bid);
        }
        self.check_error()
    }

    // sampling

    pub fn measure_shots(&self, q: Vec<u64>, s: u64) -> Result<Vec<u64>, QrackError> {
        // Exact samples of the stored state (not collapsed); bit j of each result is q[j]. At most 64 qubits
        // (see measure_shots_words() for more).
        if q.len() > 64 {
            return Err(QrackError{});
        }
        let mut _q = q.to_vec();
        let mut out = vec![0u64; s as usize];
        unsafe {
            qrack_system::qbridge_measure_shots(self.bid, _q.len() as u64, _q.as_mut_ptr(), s, out.as_mut_ptr());
        }
        self.check_error()?;
        Ok(out)
    }

    pub fn measure_shots_words(&self, q: Vec<u64>, s: u64) -> Result<Vec<Vec<u64>>, QrackError> {
        // As measure_shots(), for any number of qubits: each shot is ceil(len(q) / 64) little-endian 64-bit
        // words (bit j of the shot is bit (j % 64) of word (j / 64)).
        let words = (q.len() + 63) / 64;
        let mut _q = q.to_vec();
        let mut out = vec![0u64; (s as usize) * std::cmp::max(words, 1)];
        unsafe {
            qrack_system::qbridge_measure_shots_words(self.bid, _q.len() as u64, _q.as_mut_ptr(), s, out.as_mut_ptr());
        }
        self.check_error()?;
        if words == 0 {
            return Ok(vec![Vec::new(); s as usize]);
        }
        Ok(out.chunks(words).map(|w| w.to_vec()).collect())
    }

    // mid-circuit measurement

    pub fn prob(&self, q: u64) -> Result<f64, QrackError> {
        // Exact probability that qubit q measures |1> (flushes buffered bonds).
        let result;
        unsafe {
            result = qrack_system::qbridge_prob(self.bid, q);
        }
        self.check_error()?;
        Ok(result)
    }

    pub fn m(&self, q: u64) -> Result<u64, QrackError> {
        // Measure qubit q in the Z basis and collapse the stored state; returns 0 or 1.
        let result;
        unsafe {
            result = qrack_system::qbridge_m(self.bid, q);
        }
        self.check_error()?;
        Ok(result)
    }

    pub fn force_m(&self, q: u64, r: bool) -> Result<u64, QrackError> {
        // Post-select qubit q on result r (renormalizing); returns r.
        let result;
        unsafe {
            result = qrack_system::qbridge_force_m(self.bid, q, r);
        }
        self.check_error()?;
        Ok(result)
    }

    // expectation values

    pub fn pauli_expectation(&self, q: Vec<u64>, b: Vec<Pauli>) -> Result<f64, QrackError> {
        // Exact <P> for the Pauli product with basis b[i] on qubit q[i].
        if q.len() != b.len() {
            return Err(QrackError{});
        }
        let mut _q = q.to_vec();
        let mut _b: Vec<u64> = b.iter().map(|x| *x as u64).collect();
        let result;
        unsafe {
            result = qrack_system::qbridge_pauli_expectation(self.bid, _q.len() as u64, _q.as_mut_ptr(), _b.as_mut_ptr());
        }
        self.check_error()?;
        Ok(result)
    }

    // state output

    pub fn out_ket(&self, ket: &mut [Float]) -> Result<(), QrackError> {
        // Dense contracted state (for testing): interleaved (real, imaginary) pairs, little-endian over logical
        // qubits; length 2 * 2^num_qubits().
        if (ket.len() as u64) != (2u64 << self.n) {
            return Err(QrackError{});
        }
        unsafe {
            qrack_system::qbridge_out_ket(self.bid, ket.as_mut_ptr());
        }
        self.check_error()
    }
}
