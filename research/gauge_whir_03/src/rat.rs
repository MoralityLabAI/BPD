use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

use num_bigint::{BigInt, Sign};
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};

/// Exact canonical rational number `num / den` with `den > 0` and `gcd(|num|, den) == 1`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Rat {
    num: BigInt,
    den: BigInt,
}

fn bigint_gcd(a: &BigInt, b: &BigInt) -> BigInt {
    let mut x = if a.sign() == Sign::Minus { -a } else { a.clone() };
    let mut y = if b.sign() == Sign::Minus { -b } else { b.clone() };
    let zero = BigInt::from(0);
    while y != zero {
        let r = &x % &y;
        x = y;
        y = r;
    }
    if x == zero {
        BigInt::from(1)
    } else {
        x
    }
}

pub fn bigint_lcm(a: &BigInt, b: &BigInt) -> BigInt {
    let zero = BigInt::from(0);
    if a == &zero || b == &zero {
        return zero;
    }
    let aa = if a.sign() == Sign::Minus { -a } else { a.clone() };
    let bb = if b.sign() == Sign::Minus { -b } else { b.clone() };
    let g = bigint_gcd(&aa, &bb);
    (aa / g) * bb
}

impl Rat {
    pub fn zero() -> Self {
        Self {
            num: BigInt::from(0),
            den: BigInt::from(1),
        }
    }

    pub fn one() -> Self {
        Self {
            num: BigInt::from(1),
            den: BigInt::from(1),
        }
    }

    pub fn from_i64(n: i64) -> Self {
        Self {
            num: BigInt::from(n),
            den: BigInt::from(1),
        }
    }

    pub fn from_i128(n: i128) -> Self {
        Self {
            num: BigInt::from(n),
            den: BigInt::from(1),
        }
    }

    pub fn new(num: i64, den: i64) -> Self {
        Self::from_big(BigInt::from(num), BigInt::from(den))
    }

    pub fn from_big(mut num: BigInt, mut den: BigInt) -> Self {
        let zero = BigInt::from(0);
        assert!(den != zero, "Rat denominator must be nonzero");
        if num == zero {
            return Self::zero();
        }
        if den.sign() == Sign::Minus {
            num = -num;
            den = -den;
        }
        let g = bigint_gcd(&num, &den);
        Self {
            num: num / &g,
            den: den / g,
        }
    }

    pub fn try_from_big(num: BigInt, den: BigInt) -> Result<Self, String> {
        if den == BigInt::from(0) {
            return Err("zero denominator".to_string());
        }
        Ok(Self::from_big(num, den))
    }

    pub fn parse_str(s: &str) -> Result<Self, String> {
        let trimmed = s.trim();
        if let Some((n_str, d_str)) = trimmed.split_once('/') {
            let n = n_str
                .trim()
                .parse::<BigInt>()
                .map_err(|e| format!("invalid numerator '{n_str}': {e}"))?;
            let d = d_str
                .trim()
                .parse::<BigInt>()
                .map_err(|e| format!("invalid denominator '{d_str}': {e}"))?;
            Self::try_from_big(n, d)
        } else {
            let n = trimmed
                .parse::<BigInt>()
                .map_err(|e| format!("invalid integer '{trimmed}': {e}"))?;
            Ok(Self {
                num: n,
                den: BigInt::from(1),
            })
        }
    }

    pub fn num(&self) -> &BigInt {
        &self.num
    }

    pub fn den(&self) -> &BigInt {
        &self.den
    }

    pub fn is_zero(&self) -> bool {
        self.num == BigInt::from(0)
    }

    pub fn is_pos(&self) -> bool {
        self.num.sign() == Sign::Plus
    }

    pub fn is_neg(&self) -> bool {
        self.num.sign() == Sign::Minus
    }

    pub fn abs(&self) -> Self {
        if self.is_neg() {
            -self.clone()
        } else {
            self.clone()
        }
    }

    pub fn inv(&self) -> Option<Self> {
        if self.is_zero() {
            None
        } else {
            Some(Self::from_big(self.den.clone(), self.num.clone()))
        }
    }

    pub fn pow_u32(&self, exp: u32) -> Self {
        Self {
            num: self.num.pow(exp),
            den: self.den.pow(exp),
        }
    }

    pub fn max_val(&self, other: &Self) -> Self {
        if self >= other {
            self.clone()
        } else {
            other.clone()
        }
    }

    /// Exact integer value `self * common_denom` when `common_denom` is a multiple of `self.den`.
    pub fn to_scaled_i128(&self, common_denom: &BigInt) -> Option<i128> {
        if (common_denom % &self.den) != BigInt::from(0) {
            return None;
        }
        let mult = common_denom / &self.den;
        let scaled = &self.num * mult;
        i128::try_from(&scaled).ok()
    }

    pub fn to_f64(&self) -> f64 {
        // Convert via decimal string or high-precision limbs to avoid huge-integer f64 overflow.
        let sign = if self.is_neg() { -1.0 } else { 1.0 };
        let abs_num = if self.is_neg() {
            -&self.num
        } else {
            self.num.clone()
        };
        let n_bits = abs_num.bits();
        let d_bits = self.den.bits();
        if n_bits == 0 {
            return 0.0;
        }
        let shift = n_bits.max(d_bits).saturating_sub(53);
        let n_shifted: BigInt = abs_num >> shift;
        let d_shifted: BigInt = &self.den >> shift;
        let nf = n_shifted.to_string().parse::<f64>().unwrap_or(0.0);
        let df = d_shifted.to_string().parse::<f64>().unwrap_or(1.0);
        sign * (nf / df)
    }

    pub fn lcm_denoms<'a>(vals: impl IntoIterator<Item = &'a Rat>) -> BigInt {
        let mut acc = BigInt::from(1);
        for v in vals {
            acc = bigint_lcm(&acc, &v.den);
        }
        acc
    }
}

impl Default for Rat {
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Display for Rat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == BigInt::from(1) {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl fmt::Debug for Rat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl Ord for Rat {
    fn cmp(&self, other: &Self) -> Ordering {
        (&self.num * &other.den).cmp(&(&other.num * &self.den))
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Neg for Rat {
    type Output = Rat;
    fn neg(self) -> Self::Output {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

impl Neg for &Rat {
    type Output = Rat;
    fn neg(self) -> Self::Output {
        Rat {
            num: -&self.num,
            den: self.den.clone(),
        }
    }
}

impl Add for &Rat {
    type Output = Rat;
    fn add(self, rhs: &Rat) -> Rat {
        Rat::from_big(
            &self.num * &rhs.den + &rhs.num * &self.den,
            &self.den * &rhs.den,
        )
    }
}

impl Add for Rat {
    type Output = Rat;
    fn add(self, rhs: Rat) -> Rat {
        &self + &rhs
    }
}

impl Sub for &Rat {
    type Output = Rat;
    fn sub(self, rhs: &Rat) -> Rat {
        Rat::from_big(
            &self.num * &rhs.den - &rhs.num * &self.den,
            &self.den * &rhs.den,
        )
    }
}

impl Sub for Rat {
    type Output = Rat;
    fn sub(self, rhs: Rat) -> Rat {
        &self - &rhs
    }
}

impl Mul for &Rat {
    type Output = Rat;
    fn mul(self, rhs: &Rat) -> Rat {
        Rat::from_big(&self.num * &rhs.num, &self.den * &rhs.den)
    }
}

impl Mul for Rat {
    type Output = Rat;
    fn mul(self, rhs: Rat) -> Rat {
        &self * &rhs
    }
}

impl Div for &Rat {
    type Output = Rat;
    fn div(self, rhs: &Rat) -> Rat {
        Rat::from_big(&self.num * &rhs.den, &self.den * &rhs.num)
    }
}

impl Div for Rat {
    type Output = Rat;
    fn div(self, rhs: Rat) -> Rat {
        &self / &rhs
    }
}

impl Serialize for Rat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Rat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RatVisitor;
        impl<'de> de::Visitor<'de> for RatVisitor {
            type Value = Rat;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a rational string like \"3/4\" or integer")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Rat, E> {
                Rat::parse_str(v).map_err(E::custom)
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Rat, E> {
                Ok(Rat::from_i64(v))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Rat, E> {
                Ok(Rat::from_i128(v as i128))
            }
        }
        deserializer.deserialize_any(RatVisitor)
    }
}

// ── Exact Linear Algebra Helpers ─────────────────────────────────────────

pub type VecQ = Vec<Rat>;
pub type MatQ = Vec<Vec<Rat>>;

pub fn eye(n: usize) -> MatQ {
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { Rat::one() } else { Rat::zero() })
                .collect()
        })
        .collect()
}

pub fn mat_shape(m: &MatQ) -> Option<(usize, usize)> {
    let rows = m.len();
    if rows == 0 {
        return Some((0, 0));
    }
    let cols = m[0].len();
    if m.iter().all(|r| r.len() == cols) {
        Some((rows, cols))
    } else {
        None
    }
}

pub fn mat_transpose(m: &MatQ) -> MatQ {
    let (rows, cols) = mat_shape(m).expect("rectangular matrix");
    (0..cols)
        .map(|c| (0..rows).map(|r| m[r][c].clone()).collect())
        .collect()
}

pub fn mat_mul(a: &MatQ, b: &MatQ) -> MatQ {
    let (ra, ca) = mat_shape(a).expect("rectangular A");
    let (rb, cb) = mat_shape(b).expect("rectangular B");
    assert_eq!(ca, rb, "mat_mul dimension mismatch: {ca} != {rb}");
    let mut out = vec![vec![Rat::zero(); cb]; ra];
    for i in 0..ra {
        for j in 0..cb {
            let mut acc = Rat::zero();
            for k in 0..ca {
                acc = &acc + &(&a[i][k] * &b[k][j]);
            }
            out[i][j] = acc;
        }
    }
    out
}

pub fn mat_vec(a: &MatQ, x: &[Rat]) -> VecQ {
    let (ra, ca) = mat_shape(a).expect("rectangular A");
    assert_eq!(ca, x.len(), "mat_vec dimension mismatch");
    (0..ra)
        .map(|i| {
            let mut acc = Rat::zero();
            for k in 0..ca {
                acc = &acc + &(&a[i][k] * &x[k]);
            }
            acc
        })
        .collect()
}

pub fn dot(u: &[Rat], v: &[Rat]) -> Rat {
    assert_eq!(u.len(), v.len(), "dot length mismatch");
    let mut acc = Rat::zero();
    for (a, b) in u.iter().zip(v.iter()) {
        acc = &acc + &(a * b);
    }
    acc
}

pub fn vec_add(u: &[Rat], v: &[Rat]) -> VecQ {
    assert_eq!(u.len(), v.len());
    u.iter().zip(v.iter()).map(|(a, b)| a + b).collect()
}

pub fn vec_sub(u: &[Rat], v: &[Rat]) -> VecQ {
    assert_eq!(u.len(), v.len());
    u.iter().zip(v.iter()).map(|(a, b)| a - b).collect()
}

pub fn vec_linf(u: &[Rat]) -> Rat {
    u.iter()
        .map(Rat::abs)
        .fold(Rat::zero(), |acc, x| acc.max_val(&x))
}

pub fn vec_l1(u: &[Rat]) -> Rat {
    u.iter().fold(Rat::zero(), |acc, x| &acc + &x.abs())
}

/// Induced `ell_infinity` operator norm `max_i sum_j |A_{ij}|`.
pub fn mat_inf_op_norm(m: &MatQ) -> Rat {
    m.iter()
        .map(|row| vec_l1(row))
        .fold(Rat::zero(), |acc, x| acc.max_val(&x))
}

/// Induced `ell_infinity` operator norm of `A - B`.
pub fn mat_linf_diff(a: &MatQ, b: &MatQ) -> Rat {
    assert_eq!(a.len(), b.len());
    let diff: MatQ = a
        .iter()
        .zip(b.iter())
        .map(|(ra, rb)| vec_sub(ra, rb))
        .collect();
    mat_inf_op_norm(&diff)
}

/// Exact Gauss-Jordan determinant and inverse over `Rat`. Returns `None` if singular or non-square.
pub fn mat_det_and_inv(m: &MatQ) -> Option<(Rat, MatQ)> {
    let (n, c) = mat_shape(m)?;
    if n == 0 || n != c {
        return None;
    }
    let mut aug: Vec<Vec<Rat>> = (0..n)
        .map(|i| {
            let mut row = Vec::with_capacity(2 * n);
            row.extend(m[i].iter().cloned());
            for j in 0..n {
                row.push(if i == j { Rat::one() } else { Rat::zero() });
            }
            row
        })
        .collect();

    let mut det = Rat::one();
    for col in 0..n {
        let pivot_row = (col..n).find(|&r| !aug[r][col].is_zero())?;
        if pivot_row != col {
            aug.swap(col, pivot_row);
            det = -det;
        }
        let piv = aug[col][col].clone();
        det = &det * &piv;
        let inv_piv = piv.inv()?;
        for j in 0..(2 * n) {
            aug[col][j] = &aug[col][j] * &inv_piv;
        }
        for r in 0..n {
            if r != col && !aug[r][col].is_zero() {
                let factor = aug[r][col].clone();
                for j in 0..(2 * n) {
                    let sub = &factor * &aug[col][j];
                    aug[r][j] = &aug[r][j] - &sub;
                }
            }
        }
    }
    let inv = aug.into_iter().map(|row| row[n..].to_vec()).collect();
    Some((det, inv))
}
