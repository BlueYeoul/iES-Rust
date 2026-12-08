//! Reverse-mode differentiation and decoupled AdamW for the continuous-weight
//! benchmark architectures in experiments/backprop-plan.md.
mod tape;

use crate::Result;
use std::f64::consts::PI;
use tape::{Tape, V};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Linear,
    Cnn,
    Rnn,
    Gru,
    Lstm,
    Transformer,
    Mamba,
    Mamba2,
    Mamba3,
    Mamba3Mimo,
}

impl Arch {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "Linear" => Ok(Self::Linear),
            "CNN" => Ok(Self::Cnn),
            "RNN" => Ok(Self::Rnn),
            "GRU" => Ok(Self::Gru),
            "LSTM" => Ok(Self::Lstm),
            "Transformer" => Ok(Self::Transformer),
            "Mamba" => Ok(Self::Mamba),
            "Mamba2" => Ok(Self::Mamba2),
            "Mamba3" => Ok(Self::Mamba3),
            "Mamba3-MIMO" => Ok(Self::Mamba3Mimo),
            _ => Err("unknown architecture"),
        }
    }

    pub fn is_sequence(self) -> bool {
        !matches!(self, Self::Linear | Self::Cnn)
    }

    pub fn param_count(self, marked: bool) -> Result<usize> {
        if marked && !self.is_sequence() {
            return Err("marked task requires a sequence architecture");
        }
        let head = if marked {
            8 + 8 + 32 + 4
        } else {
            8 + 8 + 560 + 10
        };
        let n = match self {
            Self::Linear => 490 + 10,
            Self::Cnn => 36 + 4 + 360 + 10,
            Self::Rnn => 64 + 144 + head,
            Self::Gru => 64 + 432 + head,
            Self::Lstm => 64 + 576 + head,
            Self::Transformer => 64 + 600 + head,
            Self::Mamba => 64 + 360 + head,
            Self::Mamba2 => 64 + 366 + head,
            Self::Mamba3 => 64 + 340 + head,
            Self::Mamba3Mimo => 64 + 468 + head,
        };
        Ok(n)
    }
}

struct Cursor<'p, 't> {
    params: &'p [V<'t>],
    pos: usize,
}

impl<'p, 't> Cursor<'p, 't> {
    fn new(params: &'p [V<'t>]) -> Self {
        Self { params, pos: 0 }
    }

    fn take(&mut self, n: usize) -> &'p [V<'t>] {
        let start = self.pos;
        self.pos += n;
        &self.params[start..self.pos]
    }
}

fn dot<'a>(tape: &'a Tape, x: &[V<'a>], w: &[V<'a>]) -> V<'a> {
    let mut it = x.iter().zip(w);
    let Some((&a, &b)) = it.next() else {
        return tape.constant(0.);
    };
    it.fold(a * b, |acc, (&a, &b)| acc + a * b)
}

fn affine<'a>(
    tape: &'a Tape,
    x: &[V<'a>],
    w: &[V<'a>],
    b: Option<&[V<'a>]>,
    out: usize,
) -> Vec<V<'a>> {
    let width = x.len();
    let mut y = Vec::with_capacity(out);
    for i in 0..out {
        let mut v = dot(tape, x, &w[i * width..(i + 1) * width]);
        if let Some(bias) = b {
            v = v + bias[i];
        }
        y.push(v);
    }
    y
}

fn layer_norm<'a>(x: &[V<'a>], w: &[V<'a>], b: &[V<'a>], eps: f64) -> Vec<V<'a>> {
    let inv_d = 1. / x.len() as f64;
    let sum = x.iter().skip(1).fold(x[0], |acc, &v| acc + v);
    let mean = sum * inv_d;
    let diffs: Vec<V<'a>> = x.iter().map(|&v| v - mean).collect();
    let sq_sum = diffs
        .iter()
        .skip(1)
        .fold(diffs[0] * diffs[0], |acc, &d| acc + d * d);
    let r = (sq_sum * inv_d + eps).rsqrt();
    diffs
        .into_iter()
        .enumerate()
        .map(|(i, d)| d * r * w[i] + b[i])
        .collect()
}

fn rms_norm<'a>(x: &[V<'a>], w: &[V<'a>], eps: f64) -> Vec<V<'a>> {
    let inv_d = 1. / x.len() as f64;
    let sq_sum = x.iter().skip(1).fold(x[0] * x[0], |acc, &v| acc + v * v);
    let r = (sq_sum * inv_d + eps).rsqrt();
    x.iter().enumerate().map(|(i, &v)| v * r * w[i]).collect()
}

fn cross_entropy<'a>(tape: &'a Tape, logits: &[V<'a>], target: usize) -> V<'a> {
    let max = logits
        .iter()
        .map(|v| v.value)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum = logits
        .iter()
        .skip(1)
        .fold((logits[0] + (-max)).exp(), |acc, &v| {
            acc + (v + (-max)).exp()
        });
    sum.log() + (tape.constant(max) - logits[target])
}

fn forward_example<'a>(
    tape: &'a Tape,
    arch: Arch,
    marked: bool,
    params: &[V<'a>],
    x_raw: &[f64],
) -> Vec<V<'a>> {
    let mut cur = Cursor::new(params);
    let x: Vec<V<'a>> = x_raw.iter().map(|&v| tape.constant(v)).collect();

    let logits = match arch {
        Arch::Linear => {
            let w = cur.take(490);
            let b = cur.take(10);
            affine(tape, &x, w, Some(b), 10)
        }
        Arch::Cnn => {
            let cw = cur.take(36);
            let cb = cur.take(4);
            let lw = cur.take(360);
            let lb = cur.take(10);
            let mut conv = Vec::with_capacity(4 * 7 * 7);
            for oc in 0..4usize {
                for i in 0..7usize {
                    for j in 0..7usize {
                        let mut v = cb[oc];
                        for u in 0..3usize {
                            let r = (i + u).wrapping_sub(1);
                            if r >= 7 {
                                continue;
                            }
                            for t in 0..3usize {
                                let col = (j + t).wrapping_sub(1);
                                if col >= 7 {
                                    continue;
                                }
                                v = v + x[r * 7 + col] * cw[(oc * 3 + u) * 3 + t];
                            }
                        }
                        conv.push(v.relu());
                    }
                }
            }
            let mut pooled = Vec::with_capacity(36);
            for oc in 0..4 {
                let base = oc * 49;
                for i in 0..3 {
                    for j in 0..3 {
                        let mut best = conv[base + (2 * i) * 7 + (2 * j)];
                        for u in 0..2 {
                            for t in 0..2 {
                                if u == 0 && t == 0 {
                                    continue;
                                }
                                let cand = conv[base + (2 * i + u) * 7 + (2 * j + t)];
                                if cand.value.is_nan()
                                    || (!best.value.is_nan() && cand.value > best.value)
                                {
                                    best = cand;
                                }
                            }
                        }
                        pooled.push(best);
                    }
                }
            }
            affine(tape, &pooled, lw, Some(lb), 10)
        }
        _ => {
            let seq_len = if marked { 9 } else { 7 };
            let emb_w = cur.take(56);
            let emb_b = cur.take(8);
            let z: Vec<Vec<V<'a>>> = (0..seq_len)
                .map(|t| affine(tape, &x[t * 7..(t + 1) * 7], emb_w, Some(emb_b), 8))
                .collect();

            let h = match arch {
                Arch::Rnn => forward_rnn(tape, &mut cur, &z),
                Arch::Gru => forward_gru(tape, &mut cur, &z),
                Arch::Lstm => forward_lstm(tape, &mut cur, &z),
                Arch::Transformer => forward_transformer(tape, &mut cur, &z),
                Arch::Mamba => forward_mamba1(tape, &mut cur, &z),
                Arch::Mamba2 => forward_mamba2(tape, &mut cur, &z),
                Arch::Mamba3 => forward_mamba3(tape, &mut cur, &z, false),
                Arch::Mamba3Mimo => forward_mamba3(tape, &mut cur, &z, true),
                Arch::Linear | Arch::Cnn => unreachable!(),
            };

            let ln_w = cur.take(8);
            let ln_b = cur.take(8);
            if marked {
                let normed = layer_norm(&h[seq_len - 1], ln_w, ln_b, 1e-5);
                let hw = cur.take(32);
                let hb = cur.take(4);
                affine(tape, &normed, hw, Some(hb), 4)
            } else {
                let mut flat = Vec::with_capacity(56);
                for row in &h {
                    flat.extend(layer_norm(row, ln_w, ln_b, 1e-5));
                }
                let hw = cur.take(560);
                let hb = cur.take(10);
                affine(tape, &flat, hw, Some(hb), 10)
            }
        }
    };
    debug_assert_eq!(cur.pos, params.len());
    logits
}

fn forward_rnn<'a>(tape: &'a Tape, cur: &mut Cursor<'_, 'a>, z: &[Vec<V<'a>>]) -> Vec<Vec<V<'a>>> {
    let wi = cur.take(64);
    let wh = cur.take(64);
    let bi = cur.take(8);
    let bh = cur.take(8);
    let mut state = vec![tape.constant(0.); 8];
    let mut out = Vec::with_capacity(z.len());
    for row in z {
        let u = affine(tape, row, wi, Some(bi), 8);
        let v = affine(tape, &state, wh, Some(bh), 8);
        for j in 0..8 {
            state[j] = (u[j] + v[j]).tanh();
        }
        out.push(state.clone());
    }
    out
}

fn forward_gru<'a>(tape: &'a Tape, cur: &mut Cursor<'_, 'a>, z: &[Vec<V<'a>>]) -> Vec<Vec<V<'a>>> {
    let wi = cur.take(192);
    let wh = cur.take(192);
    let bi = cur.take(24);
    let bh = cur.take(24);
    let one = tape.constant(1.);
    let mut state = vec![tape.constant(0.); 8];
    let mut out = Vec::with_capacity(z.len());
    for row in z {
        let u = affine(tape, row, wi, Some(bi), 24);
        let v = affine(tape, &state, wh, Some(bh), 24);
        for j in 0..8 {
            let reset = (u[j] + v[j]).sigmoid();
            let update = (u[8 + j] + v[8 + j]).sigmoid();
            let cand = (u[16 + j] + reset * v[16 + j]).tanh();
            state[j] = (one - update) * cand + update * state[j];
        }
        out.push(state.clone());
    }
    out
}

fn forward_lstm<'a>(tape: &'a Tape, cur: &mut Cursor<'_, 'a>, z: &[Vec<V<'a>>]) -> Vec<Vec<V<'a>>> {
    let wi = cur.take(256);
    let wh = cur.take(256);
    let bi = cur.take(32);
    let bh = cur.take(32);
    let mut state = vec![tape.constant(0.); 8];
    let mut cell = [tape.constant(0.); 8];
    let mut out = Vec::with_capacity(z.len());
    for row in z {
        let u = affine(tape, row, wi, Some(bi), 32);
        let v = affine(tape, &state, wh, Some(bh), 32);
        for j in 0..8 {
            let inp = (u[j] + v[j]).sigmoid();
            let forget = (u[8 + j] + v[8 + j]).sigmoid();
            let gate = (u[16 + j] + v[16 + j]).tanh();
            let out_g = (u[24 + j] + v[24 + j]).sigmoid();
            cell[j] = forget * cell[j] + inp * gate;
            state[j] = out_g * cell[j].tanh();
        }
        out.push(state.clone());
    }
    out
}

fn forward_transformer<'a>(
    tape: &'a Tape,
    cur: &mut Cursor<'_, 'a>,
    z: &[Vec<V<'a>>],
) -> Vec<Vec<V<'a>>> {
    let in_w = cur.take(192);
    let in_b = cur.take(24);
    let out_w = cur.take(64);
    let out_b = cur.take(8);
    let l1_w = cur.take(128);
    let l1_b = cur.take(16);
    let l2_w = cur.take(128);
    let l2_b = cur.take(8);
    let n1_w = cur.take(8);
    let n1_b = cur.take(8);
    let n2_w = cur.take(8);
    let n2_b = cur.take(8);

    let len = z.len();
    let (qw, kw, vw) = (&in_w[0..64], &in_w[64..128], &in_w[128..192]);
    let (qb, kb, vb) = (&in_b[0..8], &in_b[8..16], &in_b[16..24]);
    let q: Vec<Vec<V<'a>>> = z.iter().map(|r| affine(tape, r, qw, Some(qb), 8)).collect();
    let k: Vec<Vec<V<'a>>> = z.iter().map(|r| affine(tape, r, kw, Some(kb), 8)).collect();
    let v: Vec<Vec<V<'a>>> = z.iter().map(|r| affine(tape, r, vw, Some(vb), 8)).collect();

    let scale = 0.5; // 1 / sqrt(head_dim = 4)
    let mut attn = vec![vec![tape.constant(0.); 8]; len];
    for head in 0..2 {
        let h0 = head * 4;
        for i in 0..len {
            let mut scores = Vec::with_capacity(len);
            for kj in k.iter().take(len) {
                scores.push(dot(tape, &q[i][h0..h0 + 4], &kj[h0..h0 + 4]) * scale);
            }
            let max = scores
                .iter()
                .map(|s| s.value)
                .fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<V<'a>> = scores.iter().map(|&s| (s + (-max)).exp()).collect();
            let sum = exps.iter().skip(1).fold(exps[0], |acc, &e| acc + e);
            let inv_sum = sum.inv();
            for j in 0..len {
                let w = exps[j] * inv_sum;
                for a in 0..4 {
                    attn[i][h0 + a] = attn[i][h0 + a] + w * v[j][h0 + a];
                }
            }
        }
    }

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let proj = affine(tape, &attn[i], out_w, Some(out_b), 8);
        let res1: Vec<V<'a>> = z[i].iter().zip(&proj).map(|(&a, &b)| a + b).collect();
        let x1 = layer_norm(&res1, n1_w, n1_b, 1e-5);
        let hidden: Vec<V<'a>> = affine(tape, &x1, l1_w, Some(l1_b), 16)
            .into_iter()
            .map(V::relu)
            .collect();
        let ff = affine(tape, &hidden, l2_w, Some(l2_b), 8);
        let res2: Vec<V<'a>> = x1.iter().zip(&ff).map(|(&a, &b)| a + b).collect();
        out.push(layer_norm(&res2, n2_w, n2_b, 1e-5));
    }
    out
}

fn forward_mamba1<'a>(
    tape: &'a Tape,
    cur: &mut Cursor<'_, 'a>,
    z: &[Vec<V<'a>>],
) -> Vec<Vec<V<'a>>> {
    let a_log = cur.take(32);
    let skip = cur.take(8);
    let in_w = cur.take(128);
    let conv_w = cur.take(32);
    let conv_b = cur.take(8);
    let x_w = cur.take(72);
    let dt_w = cur.take(8);
    let dt_b = cur.take(8);
    let out_w = cur.take(64);

    let mut conv = vec![tape.constant(0.); 8 * 4];
    let mut state = vec![tape.constant(0.); 8 * 4];
    let mut out = Vec::with_capacity(z.len());
    for row in z {
        let token = affine(tape, row, in_w, None, 16);
        let (values, gate_z) = (&token[..8], &token[8..]);
        let mut local = Vec::with_capacity(8);
        for j in 0..8 {
            let buf = &mut conv[j * 4..(j + 1) * 4];
            buf.rotate_left(1);
            buf[3] = values[j];
            local.push((dot(tape, buf, &conv_w[j * 4..(j + 1) * 4]) + conv_b[j]).silu());
        }
        let proj = affine(tape, &local, x_w, None, 9);
        let steps = affine(tape, &proj[..1], dt_w, Some(dt_b), 8);
        let b_vec = &proj[1..5];
        let c_vec = &proj[5..9];
        let mut y = Vec::with_capacity(8);
        for j in 0..8 {
            let dt = steps[j].softplus();
            let mem = &mut state[j * 4..(j + 1) * 4];
            for s in 0..4 {
                let decay = (-(dt * a_log[j * 4 + s].exp())).exp();
                mem[s] = decay * mem[s] + dt * local[j] * b_vec[s];
            }
            let v = dot(tape, mem, c_vec) + skip[j] * local[j];
            y.push(v * gate_z[j].silu());
        }
        out.push(affine(tape, &y, out_w, None, 8));
    }
    out
}

fn forward_mamba2<'a>(
    tape: &'a Tape,
    cur: &mut Cursor<'_, 'a>,
    z: &[Vec<V<'a>>],
) -> Vec<Vec<V<'a>>> {
    let dt_bias = cur.take(2);
    let a_log = cur.take(2);
    let skip = cur.take(2);
    let in_w = cur.take(208);
    let conv_w = cur.take(64);
    let conv_b = cur.take(16);
    let norm_w = cur.take(8);
    let out_w = cur.take(64);

    let mut conv = vec![tape.constant(0.); 16 * 4];
    let mut state = vec![tape.constant(0.); 8 * 4];
    let mut out = Vec::with_capacity(z.len());
    for row in z {
        let token = affine(tape, row, in_w, None, 26);
        let (gate_z, values, dt_raw) = (&token[..8], &token[8..24], &token[24..26]);
        let mut local = Vec::with_capacity(16);
        for j in 0..16 {
            let buf = &mut conv[j * 4..(j + 1) * 4];
            buf.rotate_left(1);
            buf[3] = values[j];
            local.push((dot(tape, buf, &conv_w[j * 4..(j + 1) * 4]) + conv_b[j]).silu());
        }
        let b_vec = &local[8..12];
        let c_vec = &local[12..16];
        let dt = [
            (dt_raw[0] + dt_bias[0]).softplus(),
            (dt_raw[1] + dt_bias[1]).softplus(),
        ];
        let alpha = [
            (-(dt[0] * a_log[0].exp())).exp(),
            (-(dt[1] * a_log[1].exp())).exp(),
        ];
        let mut y = Vec::with_capacity(8);
        for j in 0..8 {
            let h = j / 4;
            let mem = &mut state[j * 4..(j + 1) * 4];
            for s in 0..4 {
                mem[s] = alpha[h] * mem[s] + dt[h] * local[j] * b_vec[s];
            }
            let v = dot(tape, mem, c_vec) + skip[h] * local[j];
            y.push(v * gate_z[j].silu());
        }
        let y_norm = rms_norm(&y, norm_w, 1e-5);
        out.push(affine(tape, &y_norm, out_w, None, 8));
    }
    out
}

fn forward_mamba3<'a>(
    tape: &'a Tape,
    cur: &mut Cursor<'_, 'a>,
    z: &[Vec<V<'a>>],
    mimo: bool,
) -> Vec<Vec<V<'a>>> {
    let r = if mimo { 2 } else { 1 };
    let bc = 4 * r;
    let width = 16 + 2 * bc + 6 + 1;
    let floor = 1e-4;

    let dt_bias = cur.take(2);
    let bb = cur.take(2 * r * 4);
    let cb = cur.take(2 * r * 4);
    let (mx, mz, mo) = if mimo {
        (
            cur.take(2 * r * 4),
            cur.take(2 * r * 4),
            cur.take(2 * r * 4),
        )
    } else {
        (&[][..], &[][..], &[][..])
    };
    let skip = cur.take(2);
    let in_w = cur.take(width * 8);
    let bnorm = cur.take(4);
    let cnorm = cur.take(4);
    let out_w = cur.take(64);

    let zero = tape.constant(0.);
    let one = tape.constant(1.);
    let mut phase = [zero; 2];
    let mut state = vec![zero; 8 * 4];
    let mut keys = vec![zero; 2 * r * 4];
    let mut values = vec![zero; 2 * r * 4];
    let mut out = Vec::with_capacity(z.len());

    for row in z {
        let token = affine(tape, row, in_w, None, width);
        let control = &token[16 + 2 * bc..];
        let mut y_all = vec![zero; 8];
        for h in 0..2 {
            let dt = (control[h] + dt_bias[h]).softplus();
            let a = control[2 + h];
            let rate = if a.value >= 0. {
                a + 1.0
            } else {
                (one - a).inv()
            };
            let rate = if rate.value >= floor {
                rate
            } else {
                tape.constant(floor)
            };
            let alpha = (-(rate * dt)).exp();
            let trap = control[4 + h].sigmoid();
            let beta = (one - trap) * dt * alpha;
            let gamma = trap * dt;

            let mut theta = phase[h] + control[6].tanh() * PI * dt;
            if !mimo {
                theta = theta.wrap();
            }
            phase[h] = theta;
            let s_rot = theta.sin();
            let c_rot = theta.cos();

            let mut k = vec![zero; r * 4];
            let mut q = vec![zero; r * 4];
            let mut v = vec![zero; r * 4];
            for rank in 0..r {
                let src = 16 + rank * 4;
                let hr = h * r + rank;
                let mut kc = rms_norm(&token[src..src + 4], bnorm, 1e-5);
                let mut qc = rms_norm(&token[src + bc..src + bc + 4], cnorm, 1e-5);
                for j in 0..4 {
                    kc[j] = kc[j] + bb[hr * 4 + j];
                    qc[j] = qc[j] + cb[hr * 4 + j];
                }
                // Rotate first pair (angles = 1, rope_fraction = 0.5, d_state = 4).
                let (k0, k1) = (kc[0], kc[1]);
                kc[0] = k0 * c_rot - k1 * s_rot;
                kc[1] = k0 * s_rot + k1 * c_rot;
                let (q0, q1) = (qc[0], qc[1]);
                qc[0] = q0 * c_rot - q1 * s_rot;
                qc[1] = q0 * s_rot + q1 * c_rot;
                k[rank * 4..(rank + 1) * 4].copy_from_slice(&kc);
                q[rank * 4..(rank + 1) * 4].copy_from_slice(&qc);
                for j in 0..4 {
                    let base_v = token[8 + h * 4 + j];
                    v[rank * 4 + j] = if mimo {
                        base_v * mx[hr * 4 + j]
                    } else {
                        base_v
                    };
                }
            }

            let old_k = &mut keys[h * r * 4..(h + 1) * r * 4];
            let old_v = &mut values[h * r * 4..(h + 1) * r * 4];
            let s = &mut state[h * 16..(h + 1) * 16];
            for j in 0..4 {
                for u in 0..4 {
                    let mut prev = old_k[u] * old_v[j];
                    let mut curr = k[u] * v[j];
                    for l in 1..r {
                        prev = prev + old_k[l * 4 + u] * old_v[l * 4 + j];
                        curr = curr + k[l * 4 + u] * v[l * 4 + j];
                    }
                    let idx = j * 4 + u;
                    s[idx] = alpha * s[idx] + beta * prev + gamma * curr;
                }
            }
            old_k.copy_from_slice(&k);
            old_v.copy_from_slice(&v);

            for l in 0..r {
                for j in 0..4 {
                    let yj = dot(tape, &s[j * 4..(j + 1) * 4], &q[l * 4..(l + 1) * 4])
                        + skip[h] * v[l * 4 + j];
                    let id = (h * r + l) * 4 + j;
                    let gate = if mimo {
                        (token[h * 4 + j] * mz[id]).silu()
                    } else {
                        token[h * 4 + j].silu()
                    };
                    let contrib = if mimo { yj * gate * mo[id] } else { yj * gate };
                    y_all[h * 4 + j] = y_all[h * 4 + j] + contrib;
                }
            }
        }
        out.push(affine(tape, &y_all, out_w, None, 8));
    }
    out
}

fn validate_batch(
    arch: Arch,
    marked: bool,
    weights: &[f64],
    x: &[f64],
    labels: &[usize],
) -> Result<(usize, usize)> {
    let expected = arch.param_count(marked)?;
    if weights.len() != expected {
        return Err("weight count does not match architecture");
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("non-finite weight");
    }
    if labels.is_empty() {
        return Err("empty batch");
    }
    let feat = if marked { 63 } else { 49 };
    let classes = if marked { 4 } else { 10 };
    if x.len() != labels.len() * feat {
        return Err("input buffer length mismatch");
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("non-finite input");
    }
    if labels.iter().any(|&y| y >= classes) {
        return Err("label out of range");
    }
    Ok((feat, classes))
}

#[allow(clippy::too_many_arguments)]
fn batch_grad_into(
    tape: &mut Tape,
    arch: Arch,
    marked: bool,
    weights: &[f64],
    x: &[f64],
    labels: &[usize],
    feat: usize,
    grad: &mut [f64],
) -> f64 {
    grad.fill(0.);
    let mut loss_sum = 0.;
    for (i, &label) in labels.iter().enumerate() {
        let row = &x[i * feat..(i + 1) * feat];
        let (loss_val, loss_id) = {
            let params: Vec<V<'_>> = weights
                .iter()
                .enumerate()
                .map(|(k, &w)| tape.parameter(k, w))
                .collect();
            let logits = forward_example(tape, arch, marked, &params, row);
            let loss = cross_entropy(tape, &logits, label);
            (loss.value, loss.index())
        };
        loss_sum += loss_val;
        tape.backward(loss_id, grad);
    }
    let inv = 1. / labels.len() as f64;
    for g in grad.iter_mut() {
        *g *= inv;
    }
    loss_sum * inv
}

/// Evaluate mean cross-entropy loss and exact parameter gradients on a batch.
pub fn grad(
    arch_name: &str,
    marked: bool,
    weights: &[f64],
    x: &[f64],
    labels: &[usize],
) -> Result<(f64, Vec<f64>)> {
    let arch = Arch::parse(arch_name)?;
    let (feat, _) = validate_batch(arch, marked, weights, x, labels)?;
    let mut tape = Tape::new(weights.len());
    let mut dw = vec![0.; weights.len()];
    let loss = batch_grad_into(&mut tape, arch, marked, weights, x, labels, feat, &mut dw);
    Ok((loss, dw))
}

/// Evaluate logits on a batch using the same forward equations as reverse mode.
pub fn forward(arch_name: &str, marked: bool, weights: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    let arch = Arch::parse(arch_name)?;
    let expected = arch.param_count(marked)?;
    if weights.len() != expected {
        return Err("weight count does not match architecture");
    }
    let feat = if marked { 63 } else { 49 };
    let classes = if marked { 4 } else { 10 };
    if x.is_empty() || !x.len().is_multiple_of(feat) {
        return Err("input buffer length mismatch");
    }
    let batch = x.len() / feat;
    let tape = Tape::new(weights.len());
    let mut out = Vec::with_capacity(batch * classes);
    let mut dummy = vec![0.; weights.len()];
    let mut tape = tape;
    for i in 0..batch {
        let row = &x[i * feat..(i + 1) * feat];
        {
            let params: Vec<V<'_>> = weights
                .iter()
                .enumerate()
                .map(|(k, &w)| tape.parameter(k, w))
                .collect();
            let logits = forward_example(&tape, arch, marked, &params, row);
            for l in logits {
                out.push(l.value);
            }
        }
        tape.backward(0, &mut dummy);
    }
    Ok(out)
}

/// Train continuous weights with decoupled AdamW (Loshchilov & Hutter / PyTorch convention)
/// over `passes` epochs through the supplied ordered mini-batches.
#[allow(clippy::too_many_arguments)]
pub fn train_adamw(
    arch_name: &str,
    marked: bool,
    initial_weights: &[f64],
    x: &[f64],
    labels: &[usize],
    batch_size: usize,
    passes: usize,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
) -> Result<(Vec<f64>, f64, usize)> {
    let arch = Arch::parse(arch_name)?;
    let (feat, _) = validate_batch(arch, marked, initial_weights, x, labels)?;
    if batch_size == 0 || !labels.len().is_multiple_of(batch_size) || passes == 0 {
        return Err("invalid batch size or pass count");
    }
    if !lr.is_finite()
        || lr <= 0.
        || !(0.0..1.0).contains(&beta1)
        || !(0.0..1.0).contains(&beta2)
        || !eps.is_finite()
        || eps <= 0.
        || !weight_decay.is_finite()
        || weight_decay < 0.
    {
        return Err("invalid AdamW hyperparameters");
    }

    let n = initial_weights.len();
    let mut w = initial_weights.to_vec();
    let mut m = vec![0.; n];
    let mut v = vec![0.; n];
    let mut dw = vec![0.; n];
    let mut tape = Tape::new(n);

    let batches = labels.len() / batch_size;
    let mut step = 0usize;
    let mut last_loss = 0.;
    let mut b1_pow = 1.;
    let mut b2_pow = 1.;

    for _ in 0..passes {
        for b in 0..batches {
            let start = b * batch_size;
            let end = start + batch_size;
            last_loss = batch_grad_into(
                &mut tape,
                arch,
                marked,
                &w,
                &x[start * feat..end * feat],
                &labels[start..end],
                feat,
                &mut dw,
            );
            step += 1;
            b1_pow *= beta1;
            b2_pow *= beta2;
            let step_size = lr / (1. - b1_pow);
            let inv_bc2 = (1. - b2_pow).sqrt().recip();
            let decay = 1. - lr * weight_decay;
            for i in 0..n {
                let g = dw[i];
                m[i] = beta1 * m[i] + (1. - beta1) * g;
                v[i] = beta2 * v[i] + (1. - beta2) * g * g;
                w[i] = w[i] * decay - step_size * m[i] / (v[i].sqrt() * inv_bc2 + eps);
            }
        }
    }
    Ok((w, last_loss, step))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::Rng;

    fn random_vec(rng: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| (rng.unit() * 2. - 1.) * scale).collect()
    }

    #[test]
    fn finite_differences_match_all_architectures() {
        let mut rng = Rng(20261208);
        let all_image = [
            "Linear",
            "CNN",
            "RNN",
            "GRU",
            "LSTM",
            "Transformer",
            "Mamba",
            "Mamba2",
            "Mamba3",
            "Mamba3-MIMO",
        ];
        let all_marked = ["GRU", "Transformer", "Mamba2", "Mamba3"];
        let h = 1e-6;

        for (marked, names) in [(false, all_image.as_slice()), (true, all_marked.as_slice())] {
            let feat = if marked { 63 } else { 49 };
            let classes = if marked { 4 } else { 10 };
            let x = random_vec(&mut rng, 3 * feat, 0.7);
            let labels: Vec<usize> = (0..3).map(|i| (i * 3 + 1) % classes).collect();

            for &name in names {
                let arch = Arch::parse(name).unwrap();
                let n = arch.param_count(marked).unwrap();
                let mut w = random_vec(&mut rng, n, 0.35);
                let (loss, dw) = grad(name, marked, &w, &x, &labels).unwrap();
                assert!(loss.is_finite());

                let mut max_err = 0.0_f64;
                // Check every 7th coordinate plus boundary coordinates for fast Rust unit tests;
                // Python pytest checks 100% of coordinates across all 14 model/task pairs.
                for i in (0..n).step_by(7).chain([0, n - 1]) {
                    let orig = w[i];
                    w[i] = orig + h;
                    let (lp, _) = grad(name, marked, &w, &x, &labels).unwrap();
                    w[i] = orig - h;
                    let (lm, _) = grad(name, marked, &w, &x, &labels).unwrap();
                    w[i] = orig;
                    let fd = (lp - lm) / (2. * h);
                    let err = (dw[i] - fd).abs();
                    max_err = max_err.max(err);
                }
                assert!(
                    max_err < 1e-7,
                    "{name} (marked={marked}) finite-difference max_err={max_err:e}"
                );
            }
        }
    }

    #[test]
    fn adamw_reduces_loss_on_linear() {
        let mut rng = Rng(99);
        let w0 = random_vec(&mut rng, 500, 0.1);
        let x = random_vec(&mut rng, 20 * 49, 1.0);
        let y: Vec<usize> = (0..20).map(|i| i % 10).collect();
        let (l0, _) = grad("Linear", false, &w0, &x, &y).unwrap();
        let (w1, _, steps) = train_adamw(
            "Linear", false, &w0, &x, &y, 20, 10, 0.01, 0.9, 0.999, 1e-8, 0.01,
        )
        .unwrap();
        let (l1, _) = grad("Linear", false, &w1, &x, &y).unwrap();
        assert_eq!(steps, 10);
        assert!(l1 < l0, "expected loss drop: {l0} -> {l1}");
    }
}
