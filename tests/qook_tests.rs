// Integration tests: regressions for wrapper bugs, and QrackBridge against QrackSimulator.
//
// These need the Qrack shared library at link and run time (as the crate itself does). Run single-threaded
// if your Qrack build is not thread-safe across simulators: `cargo test -- --test-threads=1`.

extern crate qook;

use qook::neuron_activation_fn::NeuronActivationFn;
use qook::pauli::Pauli;
use qook::qrack_bridge::{QrackBridge, QrackBridgeOptions, Truncation};
use qook::qrack_neuron::QrackNeuron;
use qook::qrack_simulator::QrackSimulator;

#[cfg(feature = "use_f32")]
type Float = f32;
#[cfg(feature = "use_f64")]
type Float = f64;

const TOL: f64 = 1e-4;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < TOL
}

// A small deterministic PRNG, so the tests need no extra crates.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn angle(&mut self) -> f64 {
        (self.next() as f64 / (1u64 << 31) as f64) * std::f64::consts::PI * 2.0
    }
}

// A QrackSimulator whose state-vector layer is the plain CPU engine, so dense ket I/O works on any Qrack build
// (the default stack asks for the CPU/GPU hybrid engine, which CPU-only builds do not have).
fn cpu_sim(n: u64) -> QrackSimulator {
    QrackSimulator::new_layers(n, true, false, true, false, false, false, false, false, false, false, false).unwrap()
}

fn ket_of_sim(s: &QrackSimulator) -> Vec<Float> {
    let n = s.num_qubits().unwrap();
    let mut k = vec![0 as Float; (2u64 << n) as usize];
    s.out_ket(&mut k).unwrap();
    k
}

fn ket_of_bridge(b: &QrackBridge) -> Vec<Float> {
    let mut k = vec![0 as Float; (2u64 << b.num_qubits()) as usize];
    b.out_ket(&mut k).unwrap();
    k
}

// |<a|b>|^2 for interleaved (re, im) kets
fn fidelity(a: &[Float], b: &[Float]) -> f64 {
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for i in 0..(a.len() / 2) {
        let (ar, ai) = (a[2 * i] as f64, a[2 * i + 1] as f64);
        let (br, bi) = (b[2 * i] as f64, b[2 * i + 1] as f64);
        re += ar * br + ai * bi;
        im += ar * bi - ai * br;
    }
    re * re + im * im
}

// ---------------------------------------------------------------------------------------------------------------
// QrackSimulator regressions
// ---------------------------------------------------------------------------------------------------------------

#[test]
fn pauli_bases_reach_the_library_intact() {
    // (Pauli is a 1-byte enum; it used to be passed as if it were 4- or 8-byte integers.)
    let s = QrackSimulator::new(3).unwrap();
    s.h(0).unwrap();
    s.x(1).unwrap();
    s.h(2).unwrap();
    s.s(2).unwrap(); // |+i>
    let b = vec![Pauli::PauliX, Pauli::PauliZ, Pauli::PauliY];
    assert!(close(s.pauli_expectation(vec![0, 1, 2], b.clone()).unwrap(), -1.0));
    assert!(close(s.pauli_variance(vec![0, 1, 2], b.clone()).unwrap(), 0.0));
    // <X0> = 1, <Z1> = -1, <Y2> = 1 separately
    assert!(close(s.pauli_expectation(vec![0], vec![Pauli::PauliX]).unwrap(), 1.0));
    assert!(close(s.pauli_expectation(vec![1], vec![Pauli::PauliZ]).unwrap(), -1.0));
    assert!(close(s.pauli_expectation(vec![2], vec![Pauli::PauliY]).unwrap(), 1.0));
    // Odd parity of the Pauli product (X0 Z1 Y2 = -1 eigenstate): certain
    assert!(close(s.joint_ensemble_probability(b.clone(), vec![0, 1, 2]).unwrap(), 1.0));
    for _ in 0..10 {
        let c = s.clone();
        assert_eq!(c.measure_pauli(b.clone(), vec![0, 1, 2]).unwrap(), 1);
    }
}

#[test]
fn exp_and_mcexp_use_the_given_basis() {
    // exp(X, theta) on |0> = cos(theta)|0> + i sin(theta)|1>: P(1) = sin^2(theta)
    let th = 0.3f64;
    let s = QrackSimulator::new(2).unwrap();
    s.exp(vec![Pauli::PauliX], th, vec![0]).unwrap();
    assert!(close(s.prob(0).unwrap(), th.sin().powi(2)));
    // Controlled on |1>
    let s = QrackSimulator::new(2).unwrap();
    s.x(1).unwrap();
    s.mcexp(vec![Pauli::PauliY], th, vec![1], vec![0]).unwrap();
    assert!(close(s.prob(0).unwrap(), th.sin().powi(2)));
}

#[test]
fn factorized_expectation_and_variance_take_two_entries_per_qubit() {
    let s = QrackSimulator::new(2).unwrap();
    s.x(1).unwrap();
    // q0 = |0> contributes c[0]; q1 = |1> contributes c[3]
    assert!(close(s.factorized_expectation(vec![0, 1], vec![1, 0, 0, 4]).unwrap(), 5.0));
    assert!(close(s.factorized_variance(vec![0, 1], vec![1, 0, 0, 4]).unwrap(), 0.0));
    assert!(close(s.factorized_expectation_rdm(vec![0, 1], vec![1, 0, 0, 4], true).unwrap(), 5.0));
    assert!(close(s.factorized_variance_rdm(vec![0, 1], vec![1, 0, 0, 4], true).unwrap(), 0.0));
    // Wrong lengths are errors, not panics
    assert!(s.factorized_expectation(vec![0, 1], vec![1, 2, 3]).is_err());
    assert!(s.factorized_expectation(vec![], vec![]).is_err());
    assert!(s.factorized_variance(vec![0], vec![1]).is_err());
}

#[test]
fn lookup_tables_are_sized_in_whole_bytes_per_entry() {
    // 2-qubit index, 3-qubit value: 4 entries of 1 byte (a 2-byte table used to be accepted, and over-read)
    let s = QrackSimulator::new(6).unwrap();
    assert!(s.lda(vec![0, 1], vec![2, 3, 4], vec![5, 6]).is_err());
    s.x(0).unwrap(); // index 1
    s.lda(vec![0, 1], vec![2, 3, 4], vec![5, 6, 7, 1]).unwrap();
    assert_eq!(s.m(2).unwrap() + 2 * s.m(3).unwrap() + 4 * s.m(4).unwrap(), 6);

    // 9-qubit value: 2 bytes per entry
    let s = QrackSimulator::new(11).unwrap();
    assert!(s.lda(vec![0], (1..10).collect(), vec![0x34, 0x01]).is_err());
    s.x(0).unwrap();
    s.lda(vec![0], (1..10).collect(), vec![0x00, 0x00, 0x34, 0x01]).unwrap();
    let mut v = 0u64;
    for i in 0..9 {
        v |= s.m(1 + i).unwrap() << i;
    }
    assert_eq!(v, 0x134);

    // adc / sbc: value 5 + t[0] = 5 + 2, carry clear
    let s = QrackSimulator::new(6).unwrap();
    s.x(2).unwrap();
    s.x(4).unwrap(); // value register (2, 3, 4) = 5
    assert!(s.adc(5, vec![0, 1], vec![2, 3, 4], vec![2, 0]).is_err());
    s.adc(5, vec![0, 1], vec![2, 3, 4], vec![2, 0, 0, 0]).unwrap();
    assert_eq!(s.m(2).unwrap() + 2 * s.m(3).unwrap() + 4 * s.m(4).unwrap(), 7);
    s.x(5).unwrap(); // carry set: no borrow
    s.sbc(5, vec![0, 1], vec![2, 3, 4], vec![3, 0, 0, 0]).unwrap();
    assert_eq!(s.m(2).unwrap() + 2 * s.m(3).unwrap() + 4 * s.m(4).unwrap(), 4);

    // hash: 3 qubits, 8 one-byte entries (a 1-byte table used to be accepted)
    let s = QrackSimulator::new(3).unwrap();
    assert!(s.hash(vec![0, 1, 2], vec![1]).is_err());
    s.x(0).unwrap(); // 1
    s.hash(vec![0, 1, 2], vec![3, 6, 0, 7, 1, 5, 2, 4]).unwrap();
    assert_eq!(s.m(0).unwrap() + 2 * s.m(1).unwrap() + 4 * s.m(2).unwrap(), 6);
}

#[test]
fn kets_round_trip_and_reading_does_not_consume_the_simulator() {
    let s = cpu_sim(3);
    s.h(0).unwrap();
    s.mcx(vec![0], 2).unwrap();
    let k = ket_of_sim(&s);
    // out_ket() used to take `self`, destroying the simulator; it must still be usable
    s.x(1).unwrap();
    let t = cpu_sim(3);
    t.in_ket(&k).unwrap();
    assert!(close(fidelity(&ket_of_sim(&t), &k), 1.0));
    let mut p = vec![0 as Float; 8];
    t.out_probs(&mut p).unwrap();
    assert!(close(p[0] as f64, 0.5) && close(p[5] as f64, 0.5));
    // Wrong lengths are errors
    assert!(t.in_ket(&k[..4]).is_err());
    assert!(t.out_probs(&mut p[..4]).is_err());
}

#[test]
fn configuration_setters_do_not_consume_the_simulator() {
    let s = QrackSimulator::new(2).unwrap();
    s.set_t_injection(true).unwrap();
    s.set_use_exact_near_clifford(true).unwrap();
    s.normalize().unwrap();
    s.h(0).unwrap();
    assert!(close(s.prob(0).unwrap(), 0.5));
}

#[test]
fn compose_checks_its_qubit_map() {
    let s = QrackSimulator::new(1).unwrap();
    let o = QrackSimulator::new(2).unwrap();
    o.x(1).unwrap();
    assert!(s.compose(o.clone(), vec![1]).is_err());
    s.compose(o, vec![1, 2]).unwrap();
    assert_eq!(s.num_qubits().unwrap(), 3);
    assert_eq!(s.m(2).unwrap(), 1);
}

#[test]
fn neuron_angles_live_in_rust_and_setters_keep_the_neuron() {
    let s = QrackSimulator::new(2).unwrap();
    let mut n = QrackNeuron::new(&s, vec![0], 1, NeuronActivationFn::Sigmoid, 1.0).unwrap();
    assert_eq!(n.get_angles().unwrap().len(), 2);
    assert!(n.set_angles(vec![0.0]).is_err());
    // angle pi/2 on input |0>: the target ends up |1> (sigmoid with alpha 1 -> plain rotation)
    n.set_angles(vec![std::f64::consts::PI as Float, 0.0]).unwrap();
    assert_eq!(n.get_angles().unwrap()[0], std::f64::consts::PI as Float);
    n.set_alpha(1.0).unwrap();
    n.set_activation_fn(NeuronActivationFn::Sigmoid).unwrap();
    let p = n.predict(true, false).unwrap();
    assert!(close(p, 1.0), "predict = {}", p);
}

// ---------------------------------------------------------------------------------------------------------------
// QrackBridge
// ---------------------------------------------------------------------------------------------------------------

fn exact_bridge(n: u64, patches: u64) -> QrackBridge {
    QrackBridge::new_with_options(
        n,
        QrackBridgeOptions { max_bonds: n, patches, seed: Some(7), ..Default::default() },
    )
    .unwrap()
}

#[test]
fn bridge_matches_simulator_on_random_cross_patch_circuits() {
    let mut rng = Lcg(2026);
    for &(n, patches) in &[(4u64, 2u64), (6, 2), (6, 3), (7, 3)] {
        for _ in 0..3 {
            let b = exact_bridge(n, patches);
            let s = cpu_sim(n);
            for _layer in 0..4 {
                for q in 0..n {
                    let (th, ph, la) = (rng.angle(), rng.angle(), rng.angle());
                    b.u(q, th, ph, la).unwrap();
                    s.u(q, th, ph, la).unwrap();
                }
                let a = rng.next() % n;
                let c = (a + 1 + rng.next() % (n - 1)) % n;
                match rng.next() % 6 {
                    0 => {
                        b.cx(a, c).unwrap();
                        s.mcx(vec![a], c).unwrap();
                    }
                    1 => {
                        b.cz(a, c).unwrap();
                        s.mcz(vec![a], c).unwrap();
                    }
                    2 => {
                        b.swap(a, c).unwrap();
                        s.swap(a, c).unwrap();
                    }
                    3 => {
                        b.iswap(a, c).unwrap();
                        s.iswap(a, c).unwrap();
                    }
                    4 => {
                        let (th, ph) = (rng.angle(), rng.angle());
                        b.fsim(th, ph, a, c).unwrap();
                        s.fsim(th, ph, a, c).unwrap();
                    }
                    _ => {
                        b.macx(vec![a], c).unwrap();
                        s.macx(vec![a], c).unwrap();
                    }
                }
            }
            let f = fidelity(&ket_of_bridge(&b), &ket_of_sim(&s));
            assert!(f > 1.0 - 1e-3, "n={} patches={} fidelity={}", n, patches, f);
            assert_eq!(b.truncations(), 0);
            assert!(close(b.fidelity_estimate(), 1.0));
        }
    }
}

#[test]
fn bridge_single_qubit_gate_helpers_match_simulator() {
    let b = exact_bridge(3, 3);
    let s = cpu_sim(3);
    for q in 0..3 {
        b.h(q).unwrap();
        s.h(q).unwrap();
    }
    b.t(0).unwrap();
    s.t(0).unwrap();
    b.adjs(1).unwrap();
    s.adjs(1).unwrap();
    b.y(2).unwrap();
    s.y(2).unwrap();
    b.s(0).unwrap();
    s.s(0).unwrap();
    b.adjt(2).unwrap();
    s.adjt(2).unwrap();
    b.z(1).unwrap();
    s.z(1).unwrap();
    b.mtrx(&[0.6, 0.0, 0.0, 0.8, 0.0, 0.8, 0.6, 0.0], 0).unwrap();
    s.mtrx(&[0.6, 0.0, 0.0, 0.8, 0.0, 0.8, 0.6, 0.0], 0).unwrap();
    assert!(fidelity(&ket_of_bridge(&b), &ket_of_sim(&s)) > 1.0 - 1e-3);
}

#[test]
fn bridge_in_patch_multi_controls_and_cross_patch_limits() {
    // Patches of 3: [0, 1, 2] [3, 4, 5]
    let b = exact_bridge(6, 2);
    b.x(0).unwrap();
    b.x(1).unwrap();
    b.mcx(vec![0, 1], 2).unwrap(); // in-patch Toffoli
    assert_eq!(b.measure_shots(vec![2], 4).unwrap(), vec![1, 1, 1, 1]);
    b.cx(2, 4).unwrap(); // one control across patches
    assert!(close(b.prob(4).unwrap(), 1.0));
    // Several controls across patches are not supported, and are reported
    let c = exact_bridge(6, 2);
    assert!(c.mcx(vec![0, 3], 5).is_err());
}

#[test]
fn bridge_sampling_and_expectations_on_a_cross_patch_ghz() {
    let n = 6u64;
    let b = exact_bridge(n, 3);
    b.h(0).unwrap();
    for q in 1..n {
        b.cx(q - 1, q).unwrap();
    }
    let all: Vec<u64> = (0..n).collect();
    for shot in b.measure_shots(all.clone(), 64).unwrap() {
        assert!(shot == 0 || shot == (1 << n) - 1, "shot {:b}", shot);
    }
    assert!(close(b.pauli_expectation(vec![0, 5], vec![Pauli::PauliZ, Pauli::PauliZ]).unwrap(), 1.0));
    assert!(close(b.pauli_expectation(all.clone(), vec![Pauli::PauliX; 6]).unwrap(), 1.0));
    assert!(close(b.pauli_expectation(vec![2], vec![Pauli::PauliZ]).unwrap(), 0.0));
    assert!(b.pauli_expectation(vec![0, 1], vec![Pauli::PauliZ]).is_err());
    assert!(close(b.prob(3).unwrap(), 0.5));
    let bonds = b.bonds().unwrap();
    assert_eq!(bonds.len(), 2);
    assert!(bonds.iter().all(|&x| x >= 1));
    // Sampling does not collapse the state
    assert!(close(b.prob(3).unwrap(), 0.5));
}

#[test]
fn bridge_measurement_collapses_and_force_m_post_selects() {
    let n = 4u64;
    let b = exact_bridge(n, 2);
    b.h(0).unwrap();
    for q in 1..n {
        b.cx(q - 1, q).unwrap();
    }
    let r = b.m(1).unwrap();
    for q in 0..n {
        assert!(close(b.prob(q).unwrap(), r as f64));
    }
    let c = exact_bridge(n, 2);
    c.h(0).unwrap();
    for q in 1..n {
        c.cx(q - 1, q).unwrap();
    }
    assert_eq!(c.force_m(3, true).unwrap(), 1);
    assert_eq!(c.measure_shots((0..n).collect(), 8).unwrap(), vec![(1 << n) - 1; 8]);
}

#[test]
fn bridge_wide_sampling_past_64_qubits() {
    // 70 qubits in 10 patches of 7, as a product state: deterministic 2-word shots
    let n = 70u64;
    let b = QrackBridge::new_with_options(n, QrackBridgeOptions { max_bonds: 2, patches: 10, ..Default::default() }).unwrap();
    let ones = [0u64, 5, 63, 64, 69];
    for &q in &ones {
        b.x(q).unwrap();
    }
    let all: Vec<u64> = (0..n).collect();
    assert!(b.measure_shots(all.clone(), 1).is_err()); // past 64: use the words form
    let shots = b.measure_shots_words(all, 3).unwrap();
    assert_eq!(shots.len(), 3);
    for w in shots {
        assert_eq!(w, vec![1 | (1 << 5) | (1 << 63), 1 | (1 << 5)]);
    }
}

#[test]
fn bridge_deferred_blocks_clone_and_patch_layout() {
    let b = exact_bridge(6, 2);
    let r = b
        .deferred(|b| {
            b.h(0)?;
            b.cx(0, 3)?;
            b.cx(3, 5)?;
            Ok(42)
        })
        .unwrap();
    assert_eq!(r, 42);
    b.flush().unwrap();
    let c = b.clone();
    c.x(0).unwrap(); // the clone is independent
    assert!(close(b.pauli_expectation(vec![0, 3, 5], vec![Pauli::PauliZ; 3]).unwrap(), 0.0));
    assert!(close(c.pauli_expectation(vec![0, 3], vec![Pauli::PauliZ; 2]).unwrap(), -1.0));
    assert!(b.peak_bonds() >= 1);
    assert!(b.peak_patch_qubits() >= 3);
    // An error inside the block still closes it, and is returned
    let e: Result<(), _> = b.deferred(|b| b.mcx(vec![0, 3], 5));
    assert!(e.is_err());

    // Layout: uneven sizes put the larger patches last, as in PyQrack
    let d = QrackBridge::new(7, 2, 3).unwrap();
    assert_eq!(d.num_patches(), 3);
    let layout: Vec<(u64, u64)> = (0..7).map(|q| d.patch_of(q).unwrap()).collect();
    assert_eq!(layout, vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2)]);
    assert!(d.patch_of(7).is_err());
}

#[test]
fn bridge_truncation_is_reported() {
    // A GHZ chain needs 1 bond qubit per cut; max_bonds 0 forces truncation.
    let b = QrackBridge::new_with_options(
        6,
        QrackBridgeOptions { max_bonds: 0, patches: 3, truncation: Truncation::Greedy, seed: Some(1), ..Default::default() },
    )
    .unwrap();
    b.h(0).unwrap();
    for q in 1..6 {
        b.cx(q - 1, q).unwrap();
    }
    assert!(b.truncations() > 0);
    assert!(b.fidelity_estimate() < 1.0 - 1e-3);
}

#[test]
fn bridge_rejects_bad_construction() {
    assert!(QrackBridge::new(4, 2, 0).is_err());
    assert!(QrackBridge::new(4, 2, 5).is_err());
    let b = exact_bridge(4, 2);
    let mut short = vec![0 as Float; 4];
    assert!(b.out_ket(&mut short).is_err());
}
