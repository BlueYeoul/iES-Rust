//! Forward-only ES optimizers (zero backpropagation) for the 10 benchmark architectures:
//! - `bb_es`: 100% pure black-box ES (w -> logits only), using per-example class-decoupled
//!   head perturbations + verified trajectory-momentum Newton trunk ES.
//! - `lhl_es`: Forward-only bi-level lookahead trajectory ES (local forward-pass head delta
//!   + 2-step normalized head lookahead scoring on trajectory-momentum Newton trunk ES).
//! - `frozen_lh`: Control with frozen random trunk and identical 240-step local head update.
use crate::{backprop::Arch, kernels::Rng, Result};
use std::f64::consts::PI;

struct SliceCursor<'a> {
    w: &'a [f64],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    fn new(w: &'a [f64]) -> Self {
        Self { w, pos: 0 }
    }
    fn take(&mut self, n: usize) -> &'a [f64] {
        let s = self.pos;
        self.pos += n;
        &self.w[s..self.pos]
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}

#[inline]
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

fn affine(x: &[f64], w: &[f64], b: Option<&[f64]>, out: usize) -> Vec<f64> {
    let width = x.len();
    let mut y = Vec::with_capacity(out);
    for i in 0..out {
        let mut v = dot(x, &w[i * width..(i + 1) * width]);
        if let Some(bias) = b {
            v += bias[i];
        }
        y.push(v);
    }
    y
}

fn layer_norm(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let d = x.len() as f64;
    let mean = x.iter().sum::<f64>() / d;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d;
    let r = (var + eps).sqrt().recip();
    x.iter()
        .enumerate()
        .map(|(i, &v)| (v - mean) * r * w[i] + b[i])
        .collect()
}

fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let d = x.len() as f64;
    let var = x.iter().map(|v| v * v).sum::<f64>() / d;
    let r = (var + eps).sqrt().recip();
    x.iter().enumerate().map(|(i, &v)| v * r * w[i]).collect()
}

/// Layout metadata for separating trunk parameters from final linear head `[C, F] + [C]`.
fn head_layout(arch: Arch, marked: bool) -> Result<(usize, usize, usize)> {
    let total = arch.param_count(marked)?;
    let classes = if marked { 4 } else { 10 };
    let feat_dim = match (arch, marked) {
        (Arch::Linear, false) => 49,
        (Arch::Cnn, false) => 36,
        (_, true) => 8,
        (_, false) => 56,
    };
    let head_n = classes * feat_dim + classes;
    Ok((total - head_n, feat_dim, classes))
}

/// Pure f64 forward pass returning `(logits, pre_head_features)` for one example.
/// Matches `ies_core::nn` and `ies_core::backprop` equations identically.
fn forward_example_with_feat(
    arch: Arch,
    marked: bool,
    weights: &[f64],
    x: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut cur = SliceCursor::new(weights);
    match arch {
        Arch::Linear => {
            let w = cur.take(490);
            let b = cur.take(10);
            let logits = affine(x, w, Some(b), 10);
            debug_assert_eq!(cur.pos, weights.len());
            (logits, x.to_vec())
        }
        Arch::Cnn => {
            let cw = cur.take(36);
            let cb = cur.take(4);
            let lw = cur.take(360);
            let lb = cur.take(10);
            let mut conv = Vec::with_capacity(4 * 49);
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
                                v += x[r * 7 + col] * cw[(oc * 3 + u) * 3 + t];
                            }
                        }
                        conv.push(v.max(0.));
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
                                if cand.is_nan() || (!best.is_nan() && cand > best) {
                                    best = cand;
                                }
                            }
                        }
                        pooled.push(best);
                    }
                }
            }
            let logits = affine(&pooled, lw, Some(lb), 10);
            debug_assert_eq!(cur.pos, weights.len());
            (logits, pooled)
        }
        _ => {
            let seq_len = if marked { 9 } else { 7 };
            let emb_w = cur.take(56);
            let emb_b = cur.take(8);
            let z: Vec<Vec<f64>> = (0..seq_len)
                .map(|t| affine(&x[t * 7..(t + 1) * 7], emb_w, Some(emb_b), 8))
                .collect();

            let h = match arch {
                Arch::Rnn => {
                    let wi = cur.take(64);
                    let wh = cur.take(64);
                    let bi = cur.take(8);
                    let bh = cur.take(8);
                    let mut st = [0.; 8];
                    let mut out = Vec::with_capacity(seq_len);
                    for row in &z {
                        let u = affine(row, wi, Some(bi), 8);
                        let v = affine(&st, wh, Some(bh), 8);
                        for j in 0..8 {
                            st[j] = (u[j] + v[j]).tanh();
                        }
                        out.push(st.to_vec());
                    }
                    out
                }
                Arch::Gru => {
                    let wi = cur.take(192);
                    let wh = cur.take(192);
                    let bi = cur.take(24);
                    let bh = cur.take(24);
                    let mut st = [0.; 8];
                    let mut out = Vec::with_capacity(seq_len);
                    for row in &z {
                        let u = affine(row, wi, Some(bi), 24);
                        let v = affine(&st, wh, Some(bh), 24);
                        for j in 0..8 {
                            let r = sigmoid(u[j] + v[j]);
                            let upd = sigmoid(u[8 + j] + v[8 + j]);
                            let cand = (u[16 + j] + r * v[16 + j]).tanh();
                            st[j] = (1. - upd) * cand + upd * st[j];
                        }
                        out.push(st.to_vec());
                    }
                    out
                }
                Arch::Lstm => {
                    let wi = cur.take(256);
                    let wh = cur.take(256);
                    let bi = cur.take(32);
                    let bh = cur.take(32);
                    let mut st = [0.; 8];
                    let mut cell = [0.; 8];
                    let mut out = Vec::with_capacity(seq_len);
                    for row in &z {
                        let u = affine(row, wi, Some(bi), 32);
                        let v = affine(&st, wh, Some(bh), 32);
                        for j in 0..8 {
                            let inp = sigmoid(u[j] + v[j]);
                            let fgt = sigmoid(u[8 + j] + v[8 + j]);
                            let g = (u[16 + j] + v[16 + j]).tanh();
                            let og = sigmoid(u[24 + j] + v[24 + j]);
                            cell[j] = fgt * cell[j] + inp * g;
                            st[j] = og * cell[j].tanh();
                        }
                        out.push(st.to_vec());
                    }
                    out
                }
                Arch::Transformer => {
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

                    let q: Vec<Vec<f64>> = z
                        .iter()
                        .map(|r| affine(r, &in_w[0..64], Some(&in_b[0..8]), 8))
                        .collect();
                    let k: Vec<Vec<f64>> = z
                        .iter()
                        .map(|r| affine(r, &in_w[64..128], Some(&in_b[8..16]), 8))
                        .collect();
                    let v: Vec<Vec<f64>> = z
                        .iter()
                        .map(|r| affine(r, &in_w[128..192], Some(&in_b[16..24]), 8))
                        .collect();

                    let mut attn = vec![[0.; 8]; seq_len];
                    let mut scores = vec![0.; seq_len];
                    for head in 0..2 {
                        let h0 = head * 4;
                        for i in 0..seq_len {
                            for (j, kj) in k.iter().enumerate() {
                                scores[j] = dot(&q[i][h0..h0 + 4], &kj[h0..h0 + 4]) * 0.5;
                            }
                            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let mut sum = 0.;
                            for s in &mut scores {
                                *s = (*s - mx).exp();
                                sum += *s;
                            }
                            let inv = sum.recip();
                            for (j, &e) in scores.iter().enumerate() {
                                let wj = e * inv;
                                for a in 0..4 {
                                    attn[i][h0 + a] += wj * v[j][h0 + a];
                                }
                            }
                        }
                    }
                    let mut out = Vec::with_capacity(seq_len);
                    for i in 0..seq_len {
                        let proj = affine(&attn[i], out_w, Some(out_b), 8);
                        let res1: Vec<f64> = z[i].iter().zip(&proj).map(|(a, b)| a + b).collect();
                        let x1 = layer_norm(&res1, n1_w, n1_b, 1e-5);
                        let hid: Vec<f64> = affine(&x1, l1_w, Some(l1_b), 16)
                            .into_iter()
                            .map(|u| u.max(0.))
                            .collect();
                        let ff = affine(&hid, l2_w, Some(l2_b), 8);
                        let res2: Vec<f64> = x1.iter().zip(&ff).map(|(a, b)| a + b).collect();
                        out.push(layer_norm(&res2, n2_w, n2_b, 1e-5));
                    }
                    out
                }
                Arch::Mamba => {
                    let a_log = cur.take(32);
                    let skip = cur.take(8);
                    let in_w = cur.take(128);
                    let conv_w = cur.take(32);
                    let conv_b = cur.take(8);
                    let x_w = cur.take(72);
                    let dt_w = cur.take(8);
                    let dt_b = cur.take(8);
                    let out_w = cur.take(64);
                    let mut conv = [0.; 32];
                    let mut state = [0.; 32];
                    let mut out = Vec::with_capacity(seq_len);
                    for row in &z {
                        let token = affine(row, in_w, None, 16);
                        let (values, gate_z) = (&token[..8], &token[8..]);
                        let mut local = [0.; 8];
                        for j in 0..8 {
                            let buf = &mut conv[j * 4..(j + 1) * 4];
                            buf.rotate_left(1);
                            buf[3] = values[j];
                            local[j] = silu(dot(buf, &conv_w[j * 4..(j + 1) * 4]) + conv_b[j]);
                        }
                        let proj = affine(&local, x_w, None, 9);
                        let steps = affine(&proj[..1], dt_w, Some(dt_b), 8);
                        let b_vec = &proj[1..5];
                        let c_vec = &proj[5..9];
                        let mut y = [0.; 8];
                        for j in 0..8 {
                            let dt = softplus(steps[j]);
                            let mem = &mut state[j * 4..(j + 1) * 4];
                            for s in 0..4 {
                                let decay = (-dt * a_log[j * 4 + s].exp()).exp();
                                mem[s] = decay * mem[s] + dt * local[j] * b_vec[s];
                            }
                            y[j] = (dot(mem, c_vec) + skip[j] * local[j]) * silu(gate_z[j]);
                        }
                        out.push(affine(&y, out_w, None, 8));
                    }
                    out
                }
                Arch::Mamba2 => {
                    let dt_bias = cur.take(2);
                    let a_log = cur.take(2);
                    let skip = cur.take(2);
                    let in_w = cur.take(208);
                    let conv_w = cur.take(64);
                    let conv_b = cur.take(16);
                    let norm_w = cur.take(8);
                    let out_w = cur.take(64);
                    let mut conv = [0.; 64];
                    let mut state = [0.; 32];
                    let mut out = Vec::with_capacity(seq_len);
                    for row in &z {
                        let token = affine(row, in_w, None, 26);
                        let (gate_z, values, dt_raw) = (&token[..8], &token[8..24], &token[24..26]);
                        let mut local = [0.; 16];
                        for j in 0..16 {
                            let buf = &mut conv[j * 4..(j + 1) * 4];
                            buf.rotate_left(1);
                            buf[3] = values[j];
                            local[j] = silu(dot(buf, &conv_w[j * 4..(j + 1) * 4]) + conv_b[j]);
                        }
                        let b_vec = &local[8..12];
                        let c_vec = &local[12..16];
                        let dt = [
                            softplus(dt_raw[0] + dt_bias[0]),
                            softplus(dt_raw[1] + dt_bias[1]),
                        ];
                        let alpha = [
                            (-dt[0] * a_log[0].exp()).exp(),
                            (-dt[1] * a_log[1].exp()).exp(),
                        ];
                        let mut y = [0.; 8];
                        for j in 0..8 {
                            let h = j / 4;
                            let mem = &mut state[j * 4..(j + 1) * 4];
                            for s in 0..4 {
                                mem[s] = alpha[h] * mem[s] + dt[h] * local[j] * b_vec[s];
                            }
                            y[j] = (dot(mem, c_vec) + skip[h] * local[j]) * silu(gate_z[j]);
                        }
                        let y_norm = rms_norm(&y, norm_w, 1e-5);
                        out.push(affine(&y_norm, out_w, None, 8));
                    }
                    out
                }
                Arch::Mamba3 | Arch::Mamba3Mimo => {
                    let mimo = matches!(arch, Arch::Mamba3Mimo);
                    let r = if mimo { 2 } else { 1 };
                    let bc = 4 * r;
                    let width = 16 + 2 * bc + 7;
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
                    let mut phase = [0.; 2];
                    let mut state = [0.; 32];
                    let mut keys = vec![0.; 2 * r * 4];
                    let mut values = vec![0.; 2 * r * 4];
                    let mut out = Vec::with_capacity(seq_len);
                    for row in &z {
                        let token = affine(row, in_w, None, width);
                        let control = &token[16 + 2 * bc..];
                        let mut y_all = [0.; 8];
                        for h in 0..2 {
                            let dt = softplus(control[h] + dt_bias[h]);
                            let a = control[2 + h];
                            let rate = if a >= 0. { 1. + a } else { 1. / (1. - a) }.max(1e-4);
                            let alpha = (-rate * dt).exp();
                            let trap = sigmoid(control[4 + h]);
                            let beta = (1. - trap) * dt * alpha;
                            let gamma = trap * dt;
                            phase[h] += control[6].tanh() * PI * dt;
                            if !mimo {
                                phase[h] = phase[h].rem_euclid(2. * PI);
                            }
                            let (s_rot, c_rot) = phase[h].sin_cos();
                            let mut k = vec![0.; r * 4];
                            let mut q = vec![0.; r * 4];
                            let mut v = vec![0.; r * 4];
                            for rank in 0..r {
                                let src = 16 + rank * 4;
                                let hr = h * r + rank;
                                let mut kc = rms_norm(&token[src..src + 4], bnorm, 1e-5);
                                let mut qc = rms_norm(&token[src + bc..src + bc + 4], cnorm, 1e-5);
                                for j in 0..4 {
                                    kc[j] += bb[hr * 4 + j];
                                    qc[j] += cb[hr * 4 + j];
                                }
                                let (k0, k1) = (kc[0], kc[1]);
                                kc[0] = k0 * c_rot - k1 * s_rot;
                                kc[1] = k0 * s_rot + k1 * c_rot;
                                let (q0, q1) = (qc[0], qc[1]);
                                qc[0] = q0 * c_rot - q1 * s_rot;
                                qc[1] = q0 * s_rot + q1 * c_rot;
                                k[rank * 4..(rank + 1) * 4].copy_from_slice(&kc);
                                q[rank * 4..(rank + 1) * 4].copy_from_slice(&qc);
                                for j in 0..4 {
                                    let bv = token[8 + h * 4 + j];
                                    v[rank * 4 + j] = if mimo { bv * mx[hr * 4 + j] } else { bv };
                                }
                            }
                            let old_k = &mut keys[h * r * 4..(h + 1) * r * 4];
                            let old_v = &mut values[h * r * 4..(h + 1) * r * 4];
                            let s = &mut state[h * 16..(h + 1) * 16];
                            for j in 0..4 {
                                for u in 0..4 {
                                    let mut prev = 0.;
                                    let mut curr = 0.;
                                    for l in 0..r {
                                        prev += old_k[l * 4 + u] * old_v[l * 4 + j];
                                        curr += k[l * 4 + u] * v[l * 4 + j];
                                    }
                                    let idx = j * 4 + u;
                                    s[idx] = alpha * s[idx] + beta * prev + gamma * curr;
                                }
                            }
                            old_k.copy_from_slice(&k);
                            old_v.copy_from_slice(&v);
                            for l in 0..r {
                                for j in 0..4 {
                                    let yj = dot(&s[j * 4..(j + 1) * 4], &q[l * 4..(l + 1) * 4])
                                        + skip[h] * v[l * 4 + j];
                                    let id = (h * r + l) * 4 + j;
                                    let gate = silu(if mimo {
                                        token[h * 4 + j] * mz[id]
                                    } else {
                                        token[h * 4 + j]
                                    });
                                    y_all[h * 4 + j] +=
                                        if mimo { yj * gate * mo[id] } else { yj * gate };
                                }
                            }
                        }
                        out.push(affine(&y_all, out_w, None, 8));
                    }
                    out
                }
                Arch::Linear | Arch::Cnn => unreachable!(),
            };

            let ln_w = cur.take(8);
            let ln_b = cur.take(8);
            if marked {
                let feat = layer_norm(&h[seq_len - 1], ln_w, ln_b, 1e-5);
                let hw = cur.take(32);
                let hb = cur.take(4);
                let logits = affine(&feat, hw, Some(hb), 4);
                debug_assert_eq!(cur.pos, weights.len());
                (logits, feat)
            } else {
                let mut feat = Vec::with_capacity(56);
                for row in &h {
                    feat.extend(layer_norm(row, ln_w, ln_b, 1e-5));
                }
                let hw = cur.take(560);
                let hb = cur.take(10);
                let logits = affine(&feat, hw, Some(hb), 10);
                debug_assert_eq!(cur.pos, weights.len());
                (logits, feat)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_batch(
    arch: Arch,
    marked: bool,
    weights: &[f64],
    x: &[f64],
    batch: usize,
    feat_in: usize,
    feat_dim: usize,
    classes: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut logits = Vec::with_capacity(batch * classes);
    let mut feats = Vec::with_capacity(batch * feat_dim);
    for b in 0..batch {
        let (l, f) =
            forward_example_with_feat(arch, marked, weights, &x[b * feat_in..(b + 1) * feat_in]);
        logits.extend_from_slice(&l);
        feats.extend_from_slice(&f);
    }
    (logits, feats)
}

fn ce_mean(logits: &[f64], labels: &[usize], classes: usize) -> f64 {
    let mut sum = 0.;
    for (row, &y) in logits.chunks_exact(classes).zip(labels) {
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = row.iter().map(|v| (v - mx).exp()).sum::<f64>().ln() + mx;
        sum += lse - row[y];
    }
    sum / labels.len() as f64
}

fn softmax_err(logits: &[f64], labels: &[usize], classes: usize) -> Vec<f64> {
    let mut err = Vec::with_capacity(logits.len());
    for (row, &y) in logits.chunks_exact(classes).zip(labels) {
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut exps = [0.; 10];
        let mut sum = 0.;
        for c in 0..classes {
            let e = (row[c] - mx).exp();
            exps[c] = e;
            sum += e;
        }
        let inv = sum.recip();
        for (c, &e) in exps.iter().enumerate().take(classes) {
            err.push(e * inv - if c == y { 1. } else { 0. });
        }
    }
    err
}

/// 2-step normalized local head lookahead CE (zero extra trunk forward passes).
#[allow(clippy::too_many_arguments)]
fn lookahead_ce(
    feats: &[f64],
    hw_init: &[f64],
    hb_init: &[f64],
    labels: &[usize],
    feat_dim: usize,
    classes: usize,
    alpha: f64,
    steps: usize,
) -> f64 {
    let batch = labels.len();
    let mut hw = hw_init.to_vec();
    let mut hb = hb_init.to_vec();
    let mean_sq = feats.iter().map(|v| v * v).sum::<f64>() / batch as f64;
    let step_a = alpha / (mean_sq + 1.0);
    let inv_b = 1. / batch as f64;

    let mut logits = vec![0.; batch * classes];
    for _ in 0..steps {
        for b in 0..batch {
            let fb = &feats[b * feat_dim..(b + 1) * feat_dim];
            for c in 0..classes {
                logits[b * classes + c] = dot(fb, &hw[c * feat_dim..(c + 1) * feat_dim]) + hb[c];
            }
        }
        let err = softmax_err(&logits, labels, classes);
        for c in 0..classes {
            let mut gb = 0.;
            let row_w = &mut hw[c * feat_dim..(c + 1) * feat_dim];
            for b in 0..batch {
                let e = err[b * classes + c] * inv_b;
                gb += e;
                let fb = &feats[b * feat_dim..(b + 1) * feat_dim];
                let scale = step_a * e;
                for (wi, &fi) in row_w.iter_mut().zip(fb) {
                    *wi -= scale * fi;
                }
            }
            hb[c] -= step_a * gb;
        }
    }
    for b in 0..batch {
        let fb = &feats[b * feat_dim..(b + 1) * feat_dim];
        for c in 0..classes {
            logits[b * classes + c] = dot(fb, &hw[c * feat_dim..(c + 1) * feat_dim]) + hb[c];
        }
    }
    ce_mean(&logits, labels, classes)
}

fn logsumexp_mean(z: &[f64], classes: usize) -> f64 {
    let batch = z.len() / classes;
    let mut sum = 0.;
    for row in z.chunks_exact(classes) {
        let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        sum += row.iter().map(|v| (v - mx).exp()).sum::<f64>().ln() + mx;
    }
    sum / batch as f64
}

/// Solve small k x k linear system A x = b via Gaussian elimination with partial pivoting.
fn solve_small(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let mut piv = i;
        let mut best = a[i][i].abs();
        for (r, row) in a.iter().enumerate().skip(i + 1) {
            if row[i].abs() > best {
                best = row[i].abs();
                piv = r;
            }
        }
        if best < 1e-14 || !best.is_finite() {
            return None;
        }
        a.swap(i, piv);
        b.swap(i, piv);
        let inv = a[i][i].recip();
        for r in (i + 1)..n {
            let f = a[r][i] * inv;
            for c in i..n {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            s -= a[i][c] * x[c];
        }
        x[i] = s / a[i][i];
    }
    Some(x)
}

/// Exact damped Newton solver for convex CE surrogate L_hat(a) + 0.5 * lam * ||a||^2 over R^k.
fn solve_surrogate_newton(
    z0: &[f64],
    dz: &[Vec<f64>],
    l0: f64,
    losses: &[f64],
    classes: usize,
    lam: f64,
    max_norm: f64,
) -> Vec<f64> {
    let k = dz.len();
    let batch = z0.len() / classes;
    let inv_b = 1. / batch as f64;
    let phi0 = logsumexp_mean(z0, classes);
    let mut c_lin = vec![0.; k];
    let mut tmp = vec![0.; z0.len()];
    for i in 0..k {
        for (t, (&a, &d)) in tmp.iter_mut().zip(z0.iter().zip(&dz[i])) {
            *t = a + d;
        }
        let phii = logsumexp_mean(&tmp, classes);
        c_lin[i] = (losses[i] - phii) - (l0 - phi0);
    }

    let mut a = vec![0.; k];
    let eval_obj = |av: &[f64], z_out: &mut [f64]| -> f64 {
        z_out.copy_from_slice(z0);
        for (i, &ai) in av.iter().enumerate() {
            for (zo, &d) in z_out.iter_mut().zip(&dz[i]) {
                *zo += ai * d;
            }
        }
        let phi = logsumexp_mean(z_out, classes);
        let lin: f64 = av.iter().zip(&c_lin).map(|(x, y)| x * y).sum();
        let reg: f64 = 0.5 * lam * av.iter().map(|x| x * x).sum::<f64>();
        phi + (l0 - phi0) + lin + reg
    };

    let mut z_hat = vec![0.; z0.len()];
    let mut cur_val = eval_obj(&a, &mut z_hat);
    let mut cand_z = vec![0.; z0.len()];
    let mut probs = vec![0.; classes];
    let mut mu = vec![0.; k];

    for _ in 0..12 {
        let mut g = vec![0.; k];
        let mut h = vec![vec![0.; k]; k];
        for b in 0..batch {
            let row = &z_hat[b * classes..(b + 1) * classes];
            let mx = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.;
            for c in 0..classes {
                let e = (row[c] - mx).exp();
                probs[c] = e;
                sum += e;
            }
            let inv = sum.recip();
            for p in probs.iter_mut().take(classes) {
                *p *= inv;
            }
            for i in 0..k {
                let dzi = &dz[i][b * classes..(b + 1) * classes];
                let mut m = 0.;
                for c in 0..classes {
                    m += probs[c] * dzi[c];
                }
                mu[i] = m;
                g[i] += m;
            }
            for i in 0..k {
                let dzi = &dz[i][b * classes..(b + 1) * classes];
                for j in i..k {
                    let dzj = &dz[j][b * classes..(b + 1) * classes];
                    let mut s = 0.;
                    for c in 0..classes {
                        s += probs[c] * dzi[c] * dzj[c];
                    }
                    let val = s - mu[i] * mu[j];
                    h[i][j] += val;
                    if j != i {
                        h[j][i] += val;
                    }
                }
            }
        }
        let mut gnorm2 = 0.;
        for i in 0..k {
            g[i] = g[i] * inv_b + c_lin[i] + lam * a[i];
            gnorm2 += g[i] * g[i];
            for hj in &mut h[i] {
                *hj *= inv_b;
            }
            h[i][i] += lam;
        }
        if gnorm2 < 1e-20 {
            break;
        }
        let rhs: Vec<f64> = g.iter().map(|&v| -v).collect();
        let Some(step) = solve_small(h, rhs) else {
            break;
        };
        let mut alpha = 1.0;
        let mut improved = false;
        for _ in 0..8 {
            let cand: Vec<f64> = a
                .iter()
                .zip(&step)
                .map(|(&ai, &si)| ai + alpha * si)
                .collect();
            let val = eval_obj(&cand, &mut cand_z);
            if val <= cur_val {
                a = cand;
                cur_val = val;
                z_hat.copy_from_slice(&cand_z);
                improved = true;
                break;
            }
            alpha *= 0.5;
        }
        if !improved {
            break;
        }
    }
    let nrm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    if nrm > max_norm {
        let s = max_norm / nrm;
        for v in &mut a {
            *v *= s;
        }
    }
    a
}

fn sample_sparse_block(rng: &mut Rng, n: usize, edits: usize, radius: f64) -> Vec<f64> {
    let mut chosen = Vec::with_capacity(edits);
    // Partial Fisher-Yates using small set when edits << n
    while chosen.len() < edits {
        let idx = rng.pick(n);
        if !chosen.contains(&idx) {
            chosen.push(idx);
        }
    }
    let mut u = vec![0.; n];
    for idx in chosen {
        u[idx] = (rng.unit() * 2. - 1.) * radius;
    }
    u
}

fn build_trunk_probes(
    rng: &mut Rng,
    trunk_n: usize,
    edits: usize,
    radius: f64,
    m_fast: &[f64],
    m_slow: &[f64],
) -> Vec<Vec<f64>> {
    let probe_norm = radius * (edits as f64 / 3.0).sqrt();
    let mut dirs = Vec::with_capacity(2);
    // Slot 0: normalized trajectory momentum (fast if nonzero, else slow)
    let fnrm = m_fast.iter().map(|v| v * v).sum::<f64>().sqrt();
    let snrm = m_slow.iter().map(|v| v * v).sum::<f64>().sqrt();
    if fnrm > 1e-12 {
        let s = probe_norm / fnrm;
        dirs.push(m_fast.iter().map(|&v| v * s).collect());
    } else if snrm > 1e-12 {
        let s = probe_norm / snrm;
        dirs.push(m_slow.iter().map(|&v| v * s).collect());
    }
    // Remaining slots: disjoint sparse coordinate blocks
    while dirs.len() < 2 {
        dirs.push(sample_sparse_block(rng, trunk_n, edits, radius));
    }
    dirs
}

/// Run forward-only ES (`mode`: `"bb_es"`, `"lhl_es"`, or `"frozen_lh"`).
/// Returns `(final_weights, batch_forwards, updates)`.
#[allow(clippy::too_many_arguments)]
pub fn train(
    arch_name: &str,
    marked: bool,
    mode: &str,
    initial_weights: &[f64],
    x: &[f64],
    labels: &[usize],
    batch_size: usize,
    budget_fwds: usize,
    head_lr: f64,
    trunk_radius: f64,
    seed: u64,
) -> Result<(Vec<f64>, usize, usize)> {
    let arch = Arch::parse(arch_name)?;
    let (trunk_n, feat_dim, classes) = head_layout(arch, marked)?;
    let total = arch.param_count(marked)?;
    if initial_weights.len() != total {
        return Err("weight count mismatch");
    }
    let feat_in = if marked { 63 } else { 49 };
    if batch_size == 0
        || labels.is_empty()
        || !labels.len().is_multiple_of(batch_size)
        || x.len() != labels.len() * feat_in
    {
        return Err("invalid batch dimensions");
    }
    if !head_lr.is_finite()
        || head_lr <= 0.
        || !trunk_radius.is_finite()
        || trunk_radius <= 0.
        || budget_fwds == 0
    {
        return Err("invalid optimizer hyperparameters");
    }
    if !matches!(mode, "bb_es" | "lhl_es" | "frozen_lh") {
        return Err("unknown es_push mode");
    }

    let head_n = total - trunk_n;
    let n_batches = labels.len() / batch_size;
    let mut w = initial_weights.to_vec();
    let mut mh = vec![0.; head_n];
    let mut vh = vec![0.; head_n];
    let mut m_fast = vec![0.; trunk_n];
    let mut m_slow = vec![0.; trunk_n];
    let mut rng = Rng(seed ^ 0x517CC1B727220A95);

    let (steps, do_trunk, do_bb_head, do_lookahead) = match mode {
        "bb_es" => {
            if trunk_n == 0 {
                (budget_fwds / 2, false, true, false)
            } else {
                (budget_fwds / 5, true, true, false)
            }
        }
        "lhl_es" => {
            if trunk_n == 0 {
                (240.min(budget_fwds), false, false, false)
            } else {
                (budget_fwds / 4, true, false, true)
            }
        }
        "frozen_lh" => (240.min(budget_fwds), false, false, false),
        _ => unreachable!(),
    };

    let edits = if trunk_n > 0 {
        (trunk_n / 20).min(trunk_n / 2).max(1)
    } else {
        1
    };

    let mut example_fwds = 0usize;
    let mut b1_pow = 1.0_f64;
    let mut b2_pow = 1.0_f64;
    let eps_fd = 1e-6;
    let mut w_pert = w.clone();

    for step in 1..=steps {
        let b_idx = (step - 1) % n_batches;
        let bx = &x[b_idx * batch_size * feat_in..(b_idx + 1) * batch_size * feat_in];
        let by = &labels[b_idx * batch_size..(b_idx + 1) * batch_size];
        let cur_hlr = head_lr
            * (0.5 * (1. + (PI * (step - 1) as f64 / steps.max(1) as f64).cos()) * 0.7 + 0.3);

        // 1) Clean parent forward
        let (z0, feat0) =
            forward_batch(arch, marked, &w, bx, batch_size, feat_in, feat_dim, classes);
        let l0 = ce_mean(&z0, by, classes);
        example_fwds += batch_size;

        // 2) Pure black-box head estimate (if bb_es): 1 batch forward of per-example class-decoupled probes
        let mut gh = vec![0.; head_n];
        if do_bb_head {
            let err0 = softmax_err(&z0, by, classes);
            w_pert.copy_from_slice(&w);
            let mut uh = vec![0.; head_n];
            for b in 0..batch_size {
                for u in &mut uh {
                    *u = if rng.unit() < 0.5 { -1. } else { 1. };
                }
                for i in 0..head_n {
                    w_pert[trunk_n + i] = w[trunk_n + i] + eps_fd * uh[i];
                }
                let (zb, _) = forward_example_with_feat(
                    arch,
                    marked,
                    &w_pert,
                    &bx[b * feat_in..(b + 1) * feat_in],
                );
                example_fwds += 1;
                for c in 0..classes {
                    let dz_c = (zb[c] - z0[b * classes + c]) / eps_fd;
                    let e_dz = err0[b * classes + c] * dz_c;
                    let row_off = c * feat_dim;
                    for f in 0..feat_dim {
                        gh[row_off + f] += e_dz * uh[row_off + f];
                    }
                    gh[classes * feat_dim + c] += e_dz * uh[classes * feat_dim + c];
                }
            }
            let inv_b = 1. / batch_size as f64;
            for v in &mut gh {
                *v *= inv_b;
            }
        }

        // 3) Trunk ES (2 probes + 1 convex Newton composite = 3 batch forwards)
        let mut best_td: Option<Vec<f64>> = None;
        let mut best_z = z0.clone();
        let mut best_feat = feat0.clone();

        if do_trunk {
            let hw_cur = &w[trunk_n..trunk_n + classes * feat_dim];
            let hb_cur = &w[trunk_n + classes * feat_dim..];
            let mut best_score = if do_lookahead {
                lookahead_ce(&feat0, hw_cur, hb_cur, by, feat_dim, classes, 0.75, 2)
            } else {
                l0
            };

            let t_dirs =
                build_trunk_probes(&mut rng, trunk_n, edits, trunk_radius, &m_fast, &m_slow);
            let mut dz_list = Vec::with_capacity(t_dirs.len());
            let mut probe_losses = Vec::with_capacity(t_dirs.len());
            w_pert[trunk_n..].copy_from_slice(&w[trunk_n..]);

            for td in &t_dirs {
                for i in 0..trunk_n {
                    w_pert[i] = w[i] + td[i];
                }
                let (zi, fi) = forward_batch(
                    arch, marked, &w_pert, bx, batch_size, feat_in, feat_dim, classes,
                );
                example_fwds += batch_size;
                let li = ce_mean(&zi, by, classes);
                let sc = if do_lookahead {
                    lookahead_ce(&fi, hw_cur, hb_cur, by, feat_dim, classes, 0.75, 2)
                } else {
                    li
                };
                dz_list.push(zi.iter().zip(&z0).map(|(a, b)| a - b).collect::<Vec<_>>());
                probe_losses.push(li);
                if sc < best_score {
                    best_score = sc;
                    best_td = Some(td.clone());
                    best_z = zi;
                    best_feat = fi;
                }
            }

            let coeffs =
                solve_surrogate_newton(&z0, &dz_list, l0, &probe_losses, classes, 0.15, 2.5);
            let mut cd = vec![0.; trunk_n];
            for (ai, td) in coeffs.iter().zip(&t_dirs) {
                for (dst, &v) in cd.iter_mut().zip(td) {
                    *dst += ai * v;
                }
            }
            for i in 0..trunk_n {
                w_pert[i] = w[i] + cd[i];
            }
            let (zc, fc) = forward_batch(
                arch, marked, &w_pert, bx, batch_size, feat_in, feat_dim, classes,
            );
            example_fwds += batch_size;
            let lc = ce_mean(&zc, by, classes);
            let sc = if do_lookahead {
                lookahead_ce(&fc, hw_cur, hb_cur, by, feat_dim, classes, 0.75, 2)
            } else {
                lc
            };
            if sc < best_score {
                best_td = Some(cd);
                best_z = zc;
                best_feat = fc;
            }
        }

        // 4) Local forward-only head delta (for lhl_es and frozen_lh, 0 extra forwards!)
        if !do_bb_head {
            let err = softmax_err(&best_z, by, classes);
            let inv_b = 1. / batch_size as f64;
            for b in 0..batch_size {
                let fb = &best_feat[b * feat_dim..(b + 1) * feat_dim];
                for c in 0..classes {
                    let e = err[b * classes + c] * inv_b;
                    let row_off = c * feat_dim;
                    for f in 0..feat_dim {
                        gh[row_off + f] += e * fb[f];
                    }
                    gh[classes * feat_dim + c] += e;
                }
            }
        }

        // 5) Apply decoupled AdamW to head and verified ES move to trunk
        b1_pow *= 0.9;
        b2_pow *= 0.999;
        let step_size = cur_hlr / (1. - b1_pow);
        let inv_bc2 = (1. - b2_pow).sqrt().recip();
        let decay = 1. - cur_hlr * 0.01;
        for i in 0..head_n {
            let g = gh[i];
            mh[i] = 0.9 * mh[i] + 0.1 * g;
            vh[i] = 0.999 * vh[i] + 0.001 * g * g;
            w[trunk_n + i] =
                w[trunk_n + i] * decay - step_size * mh[i] / (vh[i].sqrt() * inv_bc2 + 1e-8);
        }
        if let Some(td) = best_td {
            for i in 0..trunk_n {
                w[i] += td[i];
                m_fast[i] = 0.75 * m_fast[i] + 0.25 * td[i];
                m_slow[i] = 0.92 * m_slow[i] + 0.08 * td[i];
            }
        }
    }

    let batch_fwds = example_fwds / batch_size;
    debug_assert_eq!(example_fwds % batch_size, 0);
    debug_assert!(batch_fwds <= budget_fwds);
    Ok((w, batch_fwds, steps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backprop;

    #[test]
    fn forward_matches_backprop_forward_on_all_architectures() {
        let mut rng = Rng(123456);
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
        for (marked, names) in [(false, all_image.as_slice()), (true, all_marked.as_slice())] {
            let feat_in = if marked { 63 } else { 49 };
            let x: Vec<f64> = (0..2 * feat_in).map(|_| rng.unit() * 2. - 1.).collect();
            for &name in names {
                let arch = Arch::parse(name).unwrap();
                let n = arch.param_count(marked).unwrap();
                let w: Vec<f64> = (0..n).map(|_| (rng.unit() * 2. - 1.) * 0.3).collect();
                let expected = backprop::forward(name, marked, &w, &x).unwrap();
                let (_, feat_dim, classes) = head_layout(arch, marked).unwrap();
                let (actual, _) =
                    forward_batch(arch, marked, &w, &x, 2, feat_in, feat_dim, classes);
                let max_err = expected
                    .iter()
                    .zip(&actual)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-13,
                    "{name} marked={marked} max_err={max_err:e}"
                );
            }
        }
    }

    #[test]
    fn budget_and_determinism_hold_for_all_modes() {
        let mut rng = Rng(777);
        let arch = Arch::parse("GRU").unwrap();
        let n = arch.param_count(false).unwrap();
        let w: Vec<f64> = (0..n).map(|_| (rng.unit() * 2. - 1.) * 0.1).collect();
        let x: Vec<f64> = (0..40 * 49).map(|_| rng.unit()).collect();
        let y: Vec<usize> = (0..40).map(|i| i % 10).collect();
        for mode in ["bb_es", "lhl_es", "frozen_lh"] {
            let (w1, f1, u1) =
                train("GRU", false, mode, &w, &x, &y, 20, 960, 0.01, 0.12, 42).unwrap();
            let (w2, f2, u2) =
                train("GRU", false, mode, &w, &x, &y, 20, 960, 0.01, 0.12, 42).unwrap();
            assert_eq!(w1, w2);
            assert_eq!(f1, f2);
            assert_eq!(u1, u2);
            assert!(f1 <= 960);
            assert!(w1.iter().all(|v| v.is_finite()));
        }
    }
}
