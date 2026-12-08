// Q6 activations. All input-dependent operations below Tables::new are integer.
use crate::kernels::Rng;
pub const D: usize = 8;
const I: usize = 16;
const S: usize = 4;
const Q: i32 = 64;
const EMB: usize = 17 * D;
const TB: usize = 4 * D * D + 2 * I * D;
const MB: usize = 2 * I * D + 4 * I + (2 * S + 1) * I + 2 * I + I * S + I + D * I;
type VecD = [i16; D];
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Transformer,
    Mamba,
    Lag,
}
pub struct Tables {
    gelu: [i16; 1025],
    silu: [i16; 1025],
    exp: [i32; 1025],
    delta: [i16; 1025],
    decay: Vec<[i32; 3]>,
    rot: [[[i32; 2]; 2]; 128],
}
impl Tables {
    pub fn new() -> Self {
        let u = |i: usize| (i as f64 - 512.) / 64.;
        let act = |v: f64| (v * 64.).round() as i16;
        let gelu = std::array::from_fn(|i| {
            let v = u(i);
            act(0.5
                * v
                * (1. + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh()))
        });
        let silu = std::array::from_fn(|i| {
            let v = u(i);
            act(v / (1. + (-v).exp()))
        });
        let delta = std::array::from_fn(|i| act(u(i).exp().ln_1p()).max(1));
        let exp = std::array::from_fn(|i| ((-(i as f64) / 64.).exp() * 1_048_576.).round() as i32);
        let decay = (0..=2048)
            .map(|j| {
                std::array::from_fn(|k| {
                    ((-(j as f64) / 64. * ((k as f64 - 1.) * 0.5).exp()).exp() * 65536.).round()
                        as i32
                })
            })
            .collect();
        let rot = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let a = i as f64 / 100f64.powi(j as i32);
                [
                    (a.cos() * 16384.).round() as i32,
                    (a.sin() * 16384.).round() as i32,
                ]
            })
        });
        Self {
            gelu,
            silu,
            exp,
            delta,
            decay,
            rot,
        }
    }
}
#[inline(always)]
fn clip(x: i32) -> i16 {
    x.clamp(-512, 512) as i16
}
#[inline(always)]
fn idx(x: i32) -> usize {
    (x + 512).clamp(0, 1024) as usize
}
#[inline(always)]
fn add(a: VecD, b: VecD) -> VecD {
    std::array::from_fn(|j| clip(a[j] as i32 + b[j] as i32))
}
fn norm(x: VecD, center: bool) -> VecD {
    let sum = if center {
        x.iter().map(|&v| v as i32).sum()
    } else {
        0
    };
    let s = x.map(|v| v as i32 * 8 - sum);
    let energy = s.iter().map(|&v| v * v).sum::<i32>() / 8;
    let den = (energy + 3).isqrt().max(1);
    s.map(|v| clip(v * Q / den))
}
#[inline(always)]
fn proj<const IN: usize, const OUT: usize>(x: &[i16; IN], w: &[i8]) -> [i16; OUT] {
    let mut z = [0i32; OUT];
    for (a, b) in x.iter().zip(w.as_chunks::<OUT>().0) {
        for j in 0..OUT {
            z[j] += (*a as i32) * b[j] as i32;
        }
    }
    // Fixed gain 1/sqrt((2/3)*fan_in), to Q10.
    let gain = if IN == 8 { 443 } else { 314 };
    z.map(|v| clip(v * gain / 1024))
}
fn split<'a>(s: &mut &'a [i8], len: usize) -> &'a [i8] {
    let (a, b) = s.split_at(len);
    *s = b;
    a
}
fn rotate(x: &mut VecD, cs: &[[i32; 2]; 2]) {
    for (j, p) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let [c, s] = cs[j % 2];
        let a = p[0] as i32;
        let b = p[1] as i32;
        p[0] = clip((a * c - b * s) / 16384);
        p[1] = clip((a * s + b * c) / 16384);
    }
}
fn transformer(h: &mut [VecD], mut w: &[i8], t: &Tables) {
    let qkv = split(&mut w, 3 * D * D);
    let wo = split(&mut w, D * D);
    let ff1 = split(&mut w, D * I);
    let ff2 = split(&mut w, I * D);
    assert!(w.is_empty());
    let mut keys = [[0i16; D]; 128];
    let mut vals = keys;
    for (i, row) in h.iter_mut().enumerate() {
        let x = norm(*row, true);
        let a = proj::<D, 24>(&x, qkv);
        let mut q: VecD = a[..D].try_into().unwrap();
        keys[i].copy_from_slice(&a[D..2 * D]);
        vals[i].copy_from_slice(&a[2 * D..]);
        rotate(&mut q, &t.rot[i]);
        rotate(&mut keys[i], &t.rot[i]);
        let mut mixed = [0i16; D];
        for off in [0, 4] {
            let mut logits = [0i32; 128];
            let mut peak = i32::MIN;
            for j in 0..=i {
                let mut score = 0;
                for k in off..off + 4 {
                    score += q[k] as i32 * keys[j][k] as i32;
                }
                logits[j] = score / (Q * 2);
                peak = peak.max(logits[j]);
            }
            let mut z = [0i64; 4];
            let mut total = 0i64;
            for j in 0..=i {
                let prob = t.exp[(peak - logits[j]).min(1024) as usize] as i64;
                total += prob;
                for k in 0..4 {
                    z[k] += prob * vals[j][off + k] as i64;
                }
            }
            for k in 0..4 {
                mixed[off + k] = (z[k] / total) as i16;
            }
        }
        *row = add(*row, proj(&mixed, wo));
        let hidden = proj::<D, I>(&norm(*row, true), ff1).map(|v| t.gelu[idx(v as i32)]);
        *row = add(*row, proj(&hidden, ff2));
    }
}
fn mamba(h: &mut [VecD], mut w: &[i8], t: &Tables) {
    let input = split(&mut w, 2 * I * D);
    let conv = split(&mut w, 4 * I);
    let bc = split(&mut w, (1 + 2 * S) * I);
    let dt = split(&mut w, 2 * I);
    let a = split(&mut w, I * S);
    let skip = split(&mut w, I);
    let out = split(&mut w, I * D);
    assert!(w.is_empty());
    let mut state = [[0i32; S]; I];
    let mut prev = [0i16; I];
    let mut prev2 = prev;
    for row in h {
        let z = proj::<D, 32>(&norm(*row, false), input);
        let u: [i16; I] = std::array::from_fn(|j| {
            let v = (z[j] as i32 * conv[j] as i32
                + prev[j] as i32 * conv[I + j] as i32
                + prev2[j] as i32 * conv[2 * I + j] as i32)
                * 724
                / 1024
                + conv[3 * I + j] as i32 * 16;
            t.silu[idx(v)]
        });
        prev2 = prev;
        prev.copy_from_slice(&z[..I]);
        let p = proj::<I, 9>(&u, bc);
        let mixed: [i16; I] = std::array::from_fn(|j| {
            let step =
                t.delta[idx(p[0] as i32 * dt[j] as i32 - 2 * Q + dt[I + j] as i32 * Q)] as i32;
            let mut y = skip[j] as i32 * u[j] as i32;
            for k in 0..S {
                let decay = t.decay[step as usize * (k + 1)][(a[j * S + k] + 1) as usize];
                let write = step * p[1 + k] as i32 * u[j] as i32;
                // State Q12, step and both operands Q6. A = -(k+1) exp(trit/2).
                let old = state[j][k] as i64 * decay as i64 / 65536;
                state[j][k] = (old as i32 + write / Q).clamp(-131072, 131072);
                y += state[j][k] * p[1 + S + k] as i32 / (Q * Q);
            }
            let gate = t.silu[idx(z[I + j] as i32)] as i32;
            clip(y * gate / Q)
        });
        *row = add(*row, proj(&mixed, out));
    }
}
impl Kind {
    pub fn size(self) -> usize {
        match self {
            Self::Lag => 8 * 17,
            Self::Transformer => EMB + 2 * TB,
            Self::Mamba => EMB + 2 * MB,
        }
    }
    pub fn layer(self, j: usize) -> usize {
        if self == Self::Lag || j < EMB {
            0
        } else {
            1 + (j - EMB) / if self == Self::Transformer { TB } else { MB }
        }
    }
    pub fn init(self, r: &mut Rng) -> Vec<i8> {
        let mut w = vec![0; self.size() + D * 8];
        if self != Self::Lag {
            for x in &mut w[..self.size()] {
                *x = r.trit();
            }
        }
        w
    }
    pub fn run(self, x: &[u8], w: &[i8], t: &Tables, h: &mut [VecD]) {
        assert!(x.len() <= 128);
        assert_eq!(h.len(), x.len());
        if self == Self::Lag {
            for (i, &query) in x.iter().enumerate() {
                h[i] = [0; D];
                if !(1..=8).contains(&query) || i < 2 {
                    continue;
                }
                let base = (query as usize - 1) * 17;
                let j = (1..i).max_by_key(|&j| w[base + x[j - 1] as usize]).unwrap();
                if x[j] >= 9 {
                    h[i][(x[j] - 9) as usize] = 448;
                }
            }
            return;
        }
        for (row, &v) in h.iter_mut().zip(x) {
            let j = v as usize * D;
            for k in 0..D {
                row[k] = w[j + k] as i16 * 64;
            }
        }
        for block in w[EMB..self.size()].chunks_exact((self.size() - EMB) / 2) {
            if self == Self::Transformer {
                transformer(h, block, t);
            } else {
                mamba(h, block, t);
            }
        }
        for row in h {
            *row = norm(*row, self == Self::Transformer);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_prefix_and_state_reset() {
        let t = Tables::new();
        let mut r = Rng(1943);
        for kind in [Kind::Transformer, Kind::Mamba, Kind::Lag] {
            let mut w = kind.init(&mut r);
            let x: Vec<_> = (0..128).map(|_| r.pick(17) as u8).collect();
            if kind == Kind::Lag {
                for x in &mut w[..kind.size()] {
                    *x = r.trit();
                }
            }
            let mut h = vec![[0; D]; 128];
            kind.run(&x, &w, &t, &mut h);
            for l in [1, 2, 7, 16, 31, 70, 127] {
                let mut out = vec![[70; D]; l];
                kind.run(&x[..l], &w, &t, &mut out);
                assert_eq!(out, h[..l]);
            }
        }
    }
}
