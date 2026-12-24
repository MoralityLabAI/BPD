use std::collections::BTreeSet;
use std::time::Instant;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use p3_field::PrimeCharacteristicRing;
use serde::{Deserialize, Serialize};

use crate::whir_core::{
    add_bit_range, blake3_domain_hex, fill_bit_ranges, next_pow2_min, prove_generic_whir_logup,
    verify_generic_whir_logup, BaseF, GenericSystem, LogUpEntry, SparseGate,
};

pub const DISJOINT_SCHEMA_VERSION: &str = "gauge-whir-04/disjointness-evidence/v1";
pub const DOMAIN_ITEM_CANON: &str = "GAUGE-WHIR-04/ITEM-PROMPT-CANON/V1";
pub const DOMAIN_SORTED_ROOT: &str = "GAUGE-WHIR-04/SORTED-ITEM-ROOT/V1";
pub const DOMAIN_DISJOINT_CERT: &str = "GAUGE-WHIR-04/DISJOINT-CERT/V1";
pub const DOMAIN_ED25519_DISJOINT: &str = "GAUGE-WHIR-04/ED25519-DISJOINT/V1";
pub const WHIR_DISJOINT_TAG: &[u8] = b"GAUGE-WHIR-04/WHIR-SORTED-UNION-DISJOINT/V1";

/// Canonicalize prompt text (trim + normalize CRLF -> LF) and derive domain-separated 256-bit BLAKE3 digest.
/// Intentionally hashes prompt CONTENT (not `root_id`) so renaming an ID cannot hide duplicate examples!
pub fn canonical_prompt_digest(prompt: &str) -> [u8; 32] {
    let norm = prompt.replace("\r\n", "\n");
    let trimmed = norm.trim();
    let mut h = blake3::Hasher::new_derive_key(DOMAIN_ITEM_CANON);
    h.update(trimmed.as_bytes());
    *h.finalize().as_bytes()
}

/// Extract deterministic 60-bit unsigned Goldilocks-safe tag (`< 2^60 << p`) from a 256-bit digest.
pub fn digest_to_u60(digest: &[u8; 32]) -> u64 {
    let raw = u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ]);
    raw >> 4 // strictly in [0, 2^60)
}

pub fn sorted_digests_root(sorted_digests: &[[u8; 32]]) -> String {
    let mut h = blake3::Hasher::new_derive_key(DOMAIN_SORTED_ROOT);
    h.update(&(sorted_digests.len() as u64).to_le_bytes());
    for d in sorted_digests {
        h.update(d);
    }
    h.finalize().to_hex().to_string()
}

pub fn raw_split_digest(prompts: &[String]) -> String {
    blake3_domain_hex("GAUGE-WHIR-04/RAW-SPLIT/V1", &prompts)
}

// ── Naive Anti-Pattern (Demonstrated Insufficient!) ──────────────────────

/// Explicitly demonstrates why `cal_hash != eval_hash` alone is INSUFFICIENT:
/// returns `true` whenever raw split hashes differ, even if 1..N prompts overlap!
pub fn naive_unequal_hash_only_check(cal_prompts: &[String], eval_prompts: &[String]) -> bool {
    raw_split_digest(cal_prompts) != raw_split_digest(eval_prompts)
}

// ── Method D1: Classical Canonical Set-Intersection Replay ───────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassicalDisjointnessReport {
    pub verdict: String,
    pub disjoint: bool,
    pub n_cal: usize,
    pub n_eval: usize,
    pub cal_internal_duplicates: usize,
    pub eval_internal_duplicates: usize,
    pub cross_split_overlap: usize,
    pub cal_sorted_root: String,
    pub eval_sorted_root: String,
    pub raw_payload_bytes: usize,
    pub verify_elapsed_us: u128,
}

pub fn verify_disjointness_classical_set_intersection(
    cal_prompts: &[String],
    eval_prompts: &[String],
) -> ClassicalDisjointnessReport {
    let t0 = Instant::now();
    let raw_payload_bytes: usize = cal_prompts
        .iter()
        .chain(eval_prompts.iter())
        .map(|s| s.len())
        .sum();

    let mut cal_set = BTreeSet::new();
    let mut cal_dups = 0usize;
    for p in cal_prompts {
        let d = canonical_prompt_digest(p);
        if !cal_set.insert(d) {
            cal_dups += 1;
        }
    }

    let mut eval_set = BTreeSet::new();
    let mut eval_dups = 0usize;
    let mut overlap = 0usize;
    for p in eval_prompts {
        let d = canonical_prompt_digest(p);
        if !eval_set.insert(d) {
            eval_dups += 1;
        }
        if cal_set.contains(&d) {
            overlap += 1;
        }
    }

    let cal_sorted: Vec<[u8; 32]> = cal_set.into_iter().collect();
    let eval_sorted: Vec<[u8; 32]> = eval_set.into_iter().collect();
    let cal_root = sorted_digests_root(&cal_sorted);
    let eval_root = sorted_digests_root(&eval_sorted);

    let (disjoint, verdict) = if overlap > 0 {
        (false, "REJECT_EXAMPLE_OVERLAP_DETECTED".to_string())
    } else if cal_dups > 0 || eval_dups > 0 {
        (false, "REJECT_INTERNAL_DUPLICATE_EXAMPLES".to_string())
    } else {
        (true, "ACCEPT_DISJOINT_VERIFIED".to_string())
    };

    ClassicalDisjointnessReport {
        verdict,
        disjoint,
        n_cal: cal_prompts.len(),
        n_eval: eval_prompts.len(),
        cal_internal_duplicates: cal_dups,
        eval_internal_duplicates: eval_dups,
        cross_split_overlap: overlap,
        cal_sorted_root: cal_root,
        eval_sorted_root: eval_root,
        raw_payload_bytes,
        verify_elapsed_us: t0.elapsed().as_micros(),
    }
}

// ── Method D2: Witness-Free Sorted-Union Strict-Monotonicity Certificate ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SortedUnionEntry {
    pub digest_hex: String,
    /// `0 = calibration`, `1 = evaluation`
    pub partition_bit: u8,
}

/// Compact witness-free disjointness certificate (`~33 B` binary / `~80 B` JSON per item).
/// Reveals ZERO raw prompt text; verifier checks strict 256-bit ascending order + partition roots!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SortedUnionDisjointnessCert {
    pub schema_version: String,
    pub n_cal: usize,
    pub n_eval: usize,
    pub cal_sorted_root: String,
    pub eval_sorted_root: String,
    pub sorted_union: Vec<SortedUnionEntry>,
    pub build_elapsed_us: u128,
}

impl SortedUnionDisjointnessCert {
    pub fn blake3_hex(&self) -> String {
        blake3_domain_hex(DOMAIN_DISJOINT_CERT, self)
    }

    pub fn compact_binary_bytes(&self) -> usize {
        // 32-byte digest + 1-byte partition bit per entry + 80 bytes header/roots
        80 + self.sorted_union.len() * 33
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedSortedUnionCert {
    pub cert: SortedUnionDisjointnessCert,
    pub cert_blake3: String,
    pub signer_vk_hex: String,
    pub signature_hex: String,
    pub sign_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SortedUnionCheckReport {
    pub verdict: String,
    pub disjoint: bool,
    pub cert_blake3: String,
    pub compact_binary_bytes: usize,
    pub json_bytes: usize,
    pub verify_elapsed_us: u128,
    pub reason: String,
}

pub fn build_sorted_union_disjointness_cert(
    cal_prompts: &[String],
    eval_prompts: &[String],
) -> Result<SortedUnionDisjointnessCert, String> {
    let t0 = Instant::now();
    let mut cal_digests: Vec<[u8; 32]> = cal_prompts.iter().map(|s| canonical_prompt_digest(s)).collect();
    let mut eval_digests: Vec<[u8; 32]> = eval_prompts.iter().map(|s| canonical_prompt_digest(s)).collect();
    cal_digests.sort_unstable();
    eval_digests.sort_unstable();

    let cal_root = sorted_digests_root(&cal_digests);
    let eval_root = sorted_digests_root(&eval_digests);

    let mut union: Vec<([u8; 32], u8)> = Vec::with_capacity(cal_digests.len() + eval_digests.len());
    for d in &cal_digests {
        union.push((*d, 0));
    }
    for d in &eval_digests {
        union.push((*d, 1));
    }
    union.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    for w in union.windows(2) {
        if w[0].0 == w[1].0 {
            if w[0].1 != w[1].1 {
                return Err("REJECT_EXAMPLE_OVERLAP_DETECTED: identical canonical prompt in both cal and eval splits".to_string());
            } else {
                return Err("REJECT_INTERNAL_DUPLICATE_EXAMPLES: duplicate canonical prompt within a split".to_string());
            }
        }
    }

    let entries = union
        .into_iter()
        .map(|(d, b)| SortedUnionEntry {
            digest_hex: hex::encode(d),
            partition_bit: b,
        })
        .collect();

    Ok(SortedUnionDisjointnessCert {
        schema_version: DISJOINT_SCHEMA_VERSION.to_string(),
        n_cal: cal_prompts.len(),
        n_eval: eval_prompts.len(),
        cal_sorted_root: cal_root,
        eval_sorted_root: eval_root,
        sorted_union: entries,
        build_elapsed_us: t0.elapsed().as_micros(),
    })
}

pub fn verify_sorted_union_disjointness_cert(
    cert: &SortedUnionDisjointnessCert,
    expected_cal_root: &str,
    expected_eval_root: &str,
) -> SortedUnionCheckReport {
    // Measure payload byte size outside verification timer so timing reflects actual verification work only
    let compact_binary_bytes = cert.compact_binary_bytes();
    let json_bytes = serde_json::to_vec(cert).map(|b| b.len()).unwrap_or(0);
    let t0 = Instant::now();
    let cert_blake3 = cert.blake3_hex();

    let fail = |verdict: &str, reason: String| SortedUnionCheckReport {
        verdict: verdict.to_string(),
        disjoint: false,
        cert_blake3: cert_blake3.clone(),
        compact_binary_bytes,
        json_bytes,
        verify_elapsed_us: t0.elapsed().as_micros(),
        reason,
    };

    if cert.schema_version != DISJOINT_SCHEMA_VERSION {
        return fail("REJECT_MALFORMED_DISJOINTNESS_CERT", "schema mismatch".to_string());
    }
    if cert.sorted_union.len() != cert.n_cal + cert.n_eval {
        return fail("REJECT_MALFORMED_DISJOINTNESS_CERT", "union length != n_cal + n_eval".to_string());
    }

    let mut prev: Option<[u8; 32]> = None;
    let mut cal_rec: Vec<[u8; 32]> = Vec::with_capacity(cert.n_cal);
    let mut eval_rec: Vec<[u8; 32]> = Vec::with_capacity(cert.n_eval);

    for (idx, e) in cert.sorted_union.iter().enumerate() {
        let bytes = match hex::decode(&e.digest_hex) {
            Ok(b) if b.len() == 32 => {
                let mut arr = [0u8; 32];
                arr.copy_from_slice(&b);
                arr
            }
            _ => {
                return fail(
                    "REJECT_MALFORMED_DISJOINTNESS_CERT",
                    format!("malformed 32-byte digest at index {idx}"),
                );
            }
        };
        if let Some(p) = prev {
            if bytes <= p {
                return fail(
                    "REJECT_EXAMPLE_OVERLAP_DETECTED",
                    format!("strict monotonicity violated at index {idx}"),
                );
            }
        }
        prev = Some(bytes);
        match e.partition_bit {
            0 => cal_rec.push(bytes),
            1 => eval_rec.push(bytes),
            _ => {
                return fail(
                    "REJECT_MALFORMED_DISJOINTNESS_CERT",
                    format!("invalid partition bit {} at index {idx}", e.partition_bit),
                );
            }
        }
    }

    if cal_rec.len() != cert.n_cal || eval_rec.len() != cert.n_eval {
        return fail(
            "REJECT_MALFORMED_DISJOINTNESS_CERT",
            "partition bit counts disagree with n_cal / n_eval".to_string(),
        );
    }
    let cal_root = sorted_digests_root(&cal_rec);
    let eval_root = sorted_digests_root(&eval_rec);
    if cal_root != cert.cal_sorted_root
        || eval_root != cert.eval_sorted_root
        || cal_root != expected_cal_root
        || eval_root != expected_eval_root
    {
        return fail(
            "REJECT_COMMITMENT_MISMATCH",
            "recomputed sorted partition root disagrees with committed split manifest".to_string(),
        );
    }

    SortedUnionCheckReport {
        verdict: "ACCEPT_DISJOINT_VERIFIED".to_string(),
        disjoint: true,
        cert_blake3,
        compact_binary_bytes,
        json_bytes,
        verify_elapsed_us: t0.elapsed().as_micros(),
        reason: "strictly ascending sorted union verified against both committed partition roots".to_string(),
    }
}

pub fn sign_sorted_union_cert_ed25519(
    sk: &SigningKey,
    cert: &SortedUnionDisjointnessCert,
) -> SignedSortedUnionCert {
    let t0 = Instant::now();
    let cert_blake3 = cert.blake3_hex();
    let mut msg = Vec::new();
    msg.extend_from_slice(DOMAIN_ED25519_DISJOINT.as_bytes());
    msg.extend_from_slice(cert_blake3.as_bytes());
    let sig: Signature = sk.sign(&msg);
    SignedSortedUnionCert {
        cert: cert.clone(),
        cert_blake3,
        signer_vk_hex: hex::encode(sk.verifying_key().to_bytes()),
        signature_hex: hex::encode(sig.to_bytes()),
        sign_elapsed_us: t0.elapsed().as_micros(),
    }
}

pub fn verify_signed_sorted_union_ed25519(
    vk: &VerifyingKey,
    signed: &SignedSortedUnionCert,
    expected_cal_root: &str,
    expected_eval_root: &str,
) -> SortedUnionCheckReport {
    let t0 = Instant::now();
    let base_ok = signed.cert.blake3_hex() == signed.cert_blake3
        && signed.signer_vk_hex == hex::encode(vk.to_bytes());
    let sig_ok = if base_ok {
        hex::decode(&signed.signature_hex)
            .ok()
            .and_then(|b| <[u8; 64]>::try_from(b).ok())
            .map(|arr| {
                let sig = Signature::from_bytes(&arr);
                let mut msg = Vec::new();
                msg.extend_from_slice(DOMAIN_ED25519_DISJOINT.as_bytes());
                msg.extend_from_slice(signed.cert_blake3.as_bytes());
                vk.verify(&msg, &sig).is_ok()
            })
            .unwrap_or(false)
    } else {
        false
    };
    if !sig_ok {
        return SortedUnionCheckReport {
            verdict: "REJECT_SIGNATURE_INVALID".to_string(),
            disjoint: false,
            cert_blake3: signed.cert_blake3.clone(),
            compact_binary_bytes: signed.cert.compact_binary_bytes(),
            json_bytes: serde_json::to_vec(signed).map(|b| b.len()).unwrap_or(0),
            verify_elapsed_us: t0.elapsed().as_micros(),
            reason: "Ed25519 disjointness signature verification failed".to_string(),
        };
    }
    // Also verify the underlying sorted union itself so attester cannot sign an overlapping union!
    verify_sorted_union_disjointness_cert(&signed.cert, expected_cal_root, expected_eval_root)
}

// ── Method D3: In-Circuit WHIR+LogUp Sorted-Union Strict-Monotonicity Proof ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhirDisjointnessReceipt {
    pub schema_version: String,
    pub zero_knowledge: bool,
    pub security_bits: usize,
    pub pow_bits: usize,
    pub n_cal: usize,
    pub n_eval: usize,
    pub cal_tags_u60: Vec<u64>,
    pub eval_tags_u60: Vec<u64>,
    pub statement_blake3: String,
    pub r1cs_gates: usize,
    pub logup_lookups: usize,
    pub proof_bytes_len: usize,
    pub proof_bytes_hex: String,
    pub prove_elapsed_us: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WhirDisjointnessCheckReport {
    pub verdict: String,
    pub disjoint: bool,
    pub proof_bytes_len: usize,
    pub verify_elapsed_us: u128,
    pub reasons: Vec<String>,
}

struct DisjointWhirLayout {
    one: usize,
    tag_slots: Vec<usize>,
    bit_slots: Vec<usize>,
    diff_lo_slots: Vec<usize>,
    diff_hi_slots: Vec<usize>,
}

fn compile_disjointness_whir_system(
    cal_tags: &[u64],
    eval_tags: &[u64],
) -> Result<(GenericSystem, DisjointWhirLayout), String> {
    let n_cal = cal_tags.len();
    let n_eval = eval_tags.len();
    let m = n_cal + n_eval;
    if m < 2 {
        return Err("disjointness requires at least 2 total items".to_string());
    }
    let mut next_var = 0usize;
    let mut alloc = || {
        let i = next_var;
        next_var += 1;
        i
    };
    let one = alloc();
    let mut gates = Vec::new();
    let mut bit_ranges = Vec::new();
    let mut logup_entries = Vec::with_capacity(m);

    // Public table 0: multiset of committed (tag_u60, partition_bit) pairs in original order!
    let mut pub_tbl = Vec::with_capacity(m);
    for &t in cal_tags {
        if t >= (1u64 << 60) {
            return Err("cal tag exceeds 60-bit anti-wraparound bound".to_string());
        }
        pub_tbl.push(vec![BaseF::from_u64(t), BaseF::ZERO]);
    }
    for &t in eval_tags {
        if t >= (1u64 << 60) {
            return Err("eval tag exceeds 60-bit anti-wraparound bound".to_string());
        }
        pub_tbl.push(vec![BaseF::from_u64(t), BaseF::ONE]);
    }

    // Witness: sorted union (tag_slots[i], bit_slots[i]) bound via Haböck LogUp to pub_tbl!
    let mut tag_slots = Vec::with_capacity(m);
    let mut bit_slots = Vec::with_capacity(m);
    let mut bit_sum_lin = Vec::with_capacity(m);
    for _ in 0..m {
        let ts = alloc();
        let bs = alloc();
        tag_slots.push(ts);
        bit_slots.push(bs);
        // bit booleanity: bs * bs = bs
        gates.push(SparseGate {
            a: vec![(bs, BaseF::ONE)],
            b: vec![(bs, BaseF::ONE)],
            c: vec![(bs, BaseF::ONE)],
        });
        bit_sum_lin.push((bs, BaseF::ONE));
        logup_entries.push(LogUpEntry {
            table_id: 0,
            wire_slots: vec![ts, bs],
        });
    }
    // Exact count check: sum_i bit_i == n_eval (which implies sum_i (1 - bit_i) == n_cal)
    gates.push(SparseGate {
        a: vec![(one, BaseF::ONE)],
        b: bit_sum_lin,
        c: vec![(one, BaseF::from_u64(n_eval as u64))],
    });

    // Strict ascending order for every adjacent pair: tag[i+1] - tag[i] - 1 = diff_lo + 2^30 * diff_hi
    // with diff_lo, diff_hi in [0, 2^30) -> strictly < 2^60 << p (zero Goldilocks wraparound!)
    let mut diff_lo_slots = Vec::with_capacity(m - 1);
    let mut diff_hi_slots = Vec::with_capacity(m - 1);
    let pow30 = BaseF::from_u64(1u64 << 30);
    for i in 0..(m - 1) {
        let lo = alloc();
        let hi = alloc();
        diff_lo_slots.push(lo);
        diff_hi_slots.push(hi);
        gates.push(SparseGate {
            a: vec![(one, BaseF::ONE)],
            b: vec![
                (tag_slots[i + 1], BaseF::ONE),
                (tag_slots[i], BaseF::ZERO - BaseF::ONE),
                (one, BaseF::ZERO - BaseF::ONE),
            ],
            c: vec![(lo, BaseF::ONE), (hi, pow30)],
        });
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, lo, 30);
        add_bit_range(&mut alloc, one, &mut gates, &mut bit_ranges, hi, 30);
    }

    let num_w1_vars = next_var;
    let (w1_len, w1_log2) = next_pow2_min(num_w1_vars, 4);
    let (_, r1cs_log2) = next_pow2_min(gates.len(), 4);
    let (w2_len, w2_log2) = next_pow2_min(logup_entries.len(), 4);

    let sys = GenericSystem {
        num_w1_vars,
        w1_len,
        w1_log2,
        gates,
        r1cs_log2,
        logup_entries,
        public_tables: vec![pub_tbl],
        w2_len,
        w2_log2,
        bit_ranges,
    };
    let lay = DisjointWhirLayout {
        one,
        tag_slots,
        bit_slots,
        diff_lo_slots,
        diff_hi_slots,
    };
    Ok((sys, lay))
}

pub fn prove_disjointness_whir(
    cal_prompts: &[String],
    eval_prompts: &[String],
    security_bits: usize,
    pow_bits: usize,
) -> Result<WhirDisjointnessReceipt, String> {
    let t0 = Instant::now();
    let cal_tags: Vec<u64> = cal_prompts
        .iter()
        .map(|s| digest_to_u60(&canonical_prompt_digest(s)))
        .collect();
    let eval_tags: Vec<u64> = eval_prompts
        .iter()
        .map(|s| digest_to_u60(&canonical_prompt_digest(s)))
        .collect();

    let (sys, lay) = compile_disjointness_whir_system(&cal_tags, &eval_tags)?;
    let mut union: Vec<(u64, u8)> = Vec::with_capacity(cal_tags.len() + eval_tags.len());
    for &t in &cal_tags {
        union.push((t, 0));
    }
    for &t in &eval_tags {
        union.push((t, 1));
    }
    union.sort_unstable();
    for w in union.windows(2) {
        if w[0].0 == w[1].0 {
            return Err(
                "REJECT_EXAMPLE_OVERLAP_DETECTED: cannot satisfy strict-monotonicity R1CS when tags collide/overlap"
                    .to_string(),
            );
        }
    }

    let mut w1 = vec![BaseF::ZERO; sys.w1_len];
    w1[lay.one] = BaseF::ONE;
    for (i, &(tag, bit)) in union.iter().enumerate() {
        w1[lay.tag_slots[i]] = BaseF::from_u64(tag);
        w1[lay.bit_slots[i]] = BaseF::from_u64(bit as u64);
    }
    let mask30 = (1u64 << 30) - 1;
    for i in 0..(union.len() - 1) {
        let diff = union[i + 1].0 - union[i].0 - 1;
        w1[lay.diff_lo_slots[i]] = BaseF::from_u64(diff & mask30);
        w1[lay.diff_hi_slots[i]] = BaseF::from_u64(diff >> 30);
    }
    fill_bit_ranges(&sys.bit_ranges, &mut w1)?;

    let stmt_b3 = blake3_domain_hex("GAUGE-WHIR-04/WHIR-DISJOINT-STMT/V1", &(&cal_tags, &eval_tags));
    let proof_bytes = prove_generic_whir_logup(
        &sys,
        &w1,
        WHIR_DISJOINT_TAG,
        &stmt_b3,
        security_bits,
        pow_bits,
    )?;

    Ok(WhirDisjointnessReceipt {
        schema_version: DISJOINT_SCHEMA_VERSION.to_string(),
        zero_knowledge: false,
        security_bits,
        pow_bits,
        n_cal: cal_tags.len(),
        n_eval: eval_tags.len(),
        cal_tags_u60: cal_tags,
        eval_tags_u60: eval_tags,
        statement_blake3: stmt_b3,
        r1cs_gates: sys.gates.len(),
        logup_lookups: sys.logup_entries.len(),
        proof_bytes_len: proof_bytes.len(),
        proof_bytes_hex: hex::encode(&proof_bytes),
        prove_elapsed_us: t0.elapsed().as_micros(),
    })
}

pub fn verify_disjointness_whir_independent(
    receipt: &WhirDisjointnessReceipt,
) -> WhirDisjointnessCheckReport {
    let t0 = Instant::now();
    let mut reasons = Vec::new();
    let mut ok = true;

    if receipt.schema_version != DISJOINT_SCHEMA_VERSION {
        ok = false;
        reasons.push("invalid disjointness schema_version".to_string());
    }
    if receipt.zero_knowledge {
        ok = false;
        reasons.push("false zero_knowledge=true rejected".to_string());
    }
    let exp_b3 = blake3_domain_hex(
        "GAUGE-WHIR-04/WHIR-DISJOINT-STMT/V1",
        &(&receipt.cal_tags_u60, &receipt.eval_tags_u60),
    );
    if exp_b3 != receipt.statement_blake3 {
        ok = false;
        reasons.push("disjointness statement_blake3 mismatch".to_string());
    }
    let raw = match hex::decode(&receipt.proof_bytes_hex) {
        Ok(b) if b.len() == receipt.proof_bytes_len => b,
        _ => {
            ok = false;
            reasons.push("malformed proof hex or length mismatch".to_string());
            Vec::new()
        }
    };

    if ok {
        match compile_disjointness_whir_system(&receipt.cal_tags_u60, &receipt.eval_tags_u60) {
            Ok((sys, _)) => {
                if let Err(e) = verify_generic_whir_logup(
                    &sys,
                    &raw,
                    WHIR_DISJOINT_TAG,
                    &receipt.statement_blake3,
                    receipt.security_bits,
                    receipt.pow_bits,
                ) {
                    ok = false;
                    reasons.extend(e);
                }
            }
            Err(e) => {
                ok = false;
                reasons.push(e);
            }
        }
    }

    WhirDisjointnessCheckReport {
        verdict: if ok {
            "ACCEPT_DISJOINT_WHIR_VERIFIED".to_string()
        } else {
            "REJECT_CRYPTO_PROOF_INVALID".to_string()
        },
        disjoint: ok,
        proof_bytes_len: raw.len(),
        verify_elapsed_us: t0.elapsed().as_micros(),
        reasons,
    }
}

// ── Adversarial Disjointness Suite (Proving Hash Inequality Alone Fails!) ─

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DisjointnessAdversarialCase {
    pub case_id: String,
    pub description: String,
    pub naive_hash_inequality_only_would_accept: bool,
    pub d1_classical_rejected: bool,
    pub d2_sorted_union_rejected: bool,
    pub d3_whir_rejected: bool,
    pub passed: bool,
}

pub fn run_disjointness_adversarial_suite(
    cal_prompts: &[String],
    eval_prompts: &[String],
    security_bits: usize,
    pow_bits: usize,
) -> Vec<DisjointnessAdversarialCase> {
    let mut out = Vec::new();

    // Case 1: Unequal split hashes YET 1 shared prompt copied from cal into eval!
    {
        let mut bad_eval = eval_prompts.to_vec();
        bad_eval[0] = cal_prompts[0].clone(); // copied prompt content; remaining 95 differ -> different split hashes!
        let naive_accepts = naive_unequal_hash_only_check(cal_prompts, &bad_eval);
        let d1 = verify_disjointness_classical_set_intersection(cal_prompts, &bad_eval);
        let d2 = build_sorted_union_disjointness_cert(cal_prompts, &bad_eval);
        let d3 = prove_disjointness_whir(cal_prompts, &bad_eval, security_bits, pow_bits);
        out.push(DisjointnessAdversarialCase {
            case_id: "adv_01_unequal_hashes_1_shared_prompt".to_string(),
            description: "Eval split has distinct BLAKE3 hash from Cal split, yet shares 1 identical prompt content (renamed root_id).".to_string(),
            naive_hash_inequality_only_would_accept: naive_accepts,
            d1_classical_rejected: !d1.disjoint,
            d2_sorted_union_rejected: d2.is_err(),
            d3_whir_rejected: d3.is_err(),
            passed: naive_accepts && !d1.disjoint && d2.is_err() && d3.is_err(),
        });
    }

    // Case 2: Duplicate prompt inside calibration split itself
    {
        let mut dup_cal = cal_prompts.to_vec();
        dup_cal[1] = dup_cal[0].clone();
        let naive_accepts = naive_unequal_hash_only_check(&dup_cal, eval_prompts);
        let d1 = verify_disjointness_classical_set_intersection(&dup_cal, eval_prompts);
        let d2 = build_sorted_union_disjointness_cert(&dup_cal, eval_prompts);
        let d3 = prove_disjointness_whir(&dup_cal, eval_prompts, security_bits, pow_bits);
        out.push(DisjointnessAdversarialCase {
            case_id: "adv_02_internal_duplicate_within_cal".to_string(),
            description: "Duplicate prompt inside calibration split (inflating effective N_cal while hashes still differ).".to_string(),
            naive_hash_inequality_only_would_accept: naive_accepts,
            d1_classical_rejected: !d1.disjoint,
            d2_sorted_union_rejected: d2.is_err(),
            d3_whir_rejected: d3.is_err(),
            passed: naive_accepts && !d1.disjoint && d2.is_err() && d3.is_err(),
        });
    }

    // Case 3: Tamper 1 partition bit in D2 sorted-union cert
    {
        let good = build_sorted_union_disjointness_cert(cal_prompts, eval_prompts).expect("valid");
        let exp_cal = good.cal_sorted_root.clone();
        let exp_eval = good.eval_sorted_root.clone();
        let mut bad = good.clone();
        bad.sorted_union[0].partition_bit ^= 1;
        let rep = verify_sorted_union_disjointness_cert(&bad, &exp_cal, &exp_eval);
        out.push(DisjointnessAdversarialCase {
            case_id: "adv_03_tampered_sorted_union_partition_bit".to_string(),
            description: "Flip 1 partition_bit in D2 SortedUnionDisjointnessCert.".to_string(),
            naive_hash_inequality_only_would_accept: true,
            d1_classical_rejected: true,
            d2_sorted_union_rejected: !rep.disjoint,
            d3_whir_rejected: true,
            passed: !rep.disjoint,
        });
    }

    // Case 4: Flip 1 bit in D3 WHIR disjointness proof bytes
    {
        let mut rec =
            prove_disjointness_whir(&cal_prompts[..16], &eval_prompts[..16], security_bits, pow_bits)
                .expect("valid D3");
        let mut bytes = hex::decode(&rec.proof_bytes_hex).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0x01;
        rec.proof_bytes_hex = hex::encode(bytes);
        let rep = verify_disjointness_whir_independent(&rec);
        out.push(DisjointnessAdversarialCase {
            case_id: "adv_04_tampered_whir_disjoint_proof_bitflip".to_string(),
            description: "Flip 1 bit inside D3 WHIR sorted-union disjointness proof.".to_string(),
            naive_hash_inequality_only_would_accept: true,
            d1_classical_rejected: true,
            d2_sorted_union_rejected: true,
            d3_whir_rejected: !rep.disjoint,
            passed: !rep.disjoint,
        });
    }

    out
}
