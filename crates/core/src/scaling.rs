//! Pure safe Rust f64 scaling kernels for ResMLP(in_dim, d, depth, classes):
//! - Exact forward & analytic matrix backpropagation + decoupled AdamW
//! - `frozen_lh`: frozen random trunk + local forward-only head
//! - `block_lhl`: pure zero-order muP block-coordinate input-aligned rank-1 ES
//! - `dfa_es`: Direct-Feedback-Aligned verified convex-Newton ES (zero backprop, zero weight transport)
//! - `align_es`: Local-Readout-Aligned verified convex-Newton ES (zero backprop)
use crate::{kernels::Rng, Result};
use std::f64::consts::PI;

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn param_count(in_dim: usize, d: usize, depth: usize, classes: usize) -> usize {
    // embed: (d*in_dim + d)
    // each block: norm (2*d) + fc1 (d*d + d) + fc2 (d*d + d) = 2*d*d + 4*d
    // final norm: 2*d
    // head: classes*d + classes
    (d * in_dim + d) + depth * (2 * d * d + 4 * d) + 2 * d + (classes * d + classes)
}

#[derive(Clone, Copy)]
struct Layout {
    in_dim: usize,
    d: usize,
    depth: usize,
    classes: usize,
    total: usize,
    embed_off: usize,
    blocks_off: usize,
    block_stride: usize,
    norm_off: usize,
    head_off: usize,
}

impl Layout {
    fn new(in_dim: usize, d: usize, depth: usize, classes: usize) -> Result<Self> {
        if in_dim == 0 || d == 0 || classes < 2 {
            return Err("invalid ResMLP dimensions");
        }
        let embed_len = d * in_dim + d;
        let block_stride = 2 * d * d + 4 * d;
        let blocks_off = embed_len;
        let norm_off = blocks_off + depth * block_stride;
        let head_off = norm_off + 2 * d;
        let total = head_off + classes * d + classes;
        Ok(Self {
            in_dim,
            d,
            depth,
            classes,
            total,
            embed_off: 0,
            blocks_off,
            block_stride,
            norm_off,
            head_off,
        })
    }

    fn stage_range(&self, s: usize) -> (usize, usize) {
        if s == 0 {
            (self.embed_off, self.blocks_off)
        } else {
            let start = self.blocks_off + (s - 1) * self.block_stride;
            (start, start + self.block_stride)
        }
    }
}

fn linear_fwd(
    x: &[f64],
    batch: usize,
    in_f: usize,
    out_f: usize,
    w: &[f64],
    b: &[f64],
) -> Vec<f64> {
    let mut y = vec![0.; batch * out_f];
    for i in 0..batch {
        let xr = &x[i * in_f..(i + 1) * in_f];
        let yr = &mut y[i * out_f..(i + 1) * out_f];
        for o in 0..out_f {
            yr[o] = dot(xr, &w[o * in_f..(o + 1) * in_f]) + b[o];
        }
    }
    y
}

fn layer_norm_fwd(
    x: &[f64],
    batch: usize,
    d: usize,
    w: Option<&[f64]>,
    b: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inv_d = 1. / d as f64;
    let mut y = vec![0.; batch * d];
    let mut xhat = vec![0.; batch * d];
    let mut inv_std = vec![0.; batch];
    for i in 0..batch {
        let xr = &x[i * d..(i + 1) * d];
        let mean = xr.iter().sum::<f64>() * inv_d;
        let var = xr.iter().map(|v| (v - mean).powi(2)).sum::<f64>() * inv_d;
        let r = (var + 1e-5).sqrt().recip();
        inv_std[i] = r;
        let yr = &mut y[i * d..(i + 1) * d];
        let xh = &mut xhat[i * d..(i + 1) * d];
        for j in 0..d {
            let u = (xr[j] - mean) * r;
            xh[j] = u;
            yr[j] = match (w, b) {
                (Some(ww), Some(bb)) => u * ww[j] + bb[j],
                _ => u,
            };
        }
    }
    (y, xhat, inv_std)
}

#[allow(clippy::too_many_arguments)]
fn layer_norm_bwd(
    dy: &[f64],
    xhat: &[f64],
    inv_std: &[f64],
    w: &[f64],
    batch: usize,
    d: usize,
    dw: &mut [f64],
    db: &mut [f64],
) -> Vec<f64> {
    let inv_d = 1. / d as f64;
    let mut dx = vec![0.; batch * d];
    for i in 0..batch {
        let dyr = &dy[i * d..(i + 1) * d];
        let xh = &xhat[i * d..(i + 1) * d];
        let dxr = &mut dx[i * d..(i + 1) * d];
        let r = inv_std[i];
        let mut sum_dyw = 0.;
        let mut sum_dyw_xh = 0.;
        for j in 0..d {
            let v = dyr[j] * w[j];
            sum_dyw += v;
            sum_dyw_xh += v * xh[j];
            dw[j] += dyr[j] * xh[j];
            db[j] += dyr[j];
        }
        for j in 0..d {
            let v = dyr[j] * w[j];
            dxr[j] = r * (v - inv_d * sum_dyw - inv_d * xh[j] * sum_dyw_xh);
        }
    }
    dx
}

struct StageDetail {
    h_out: Vec<f64>,
    x_in: Vec<f64>,  // input to embed or norm'd input to fc1
    pre1: Vec<f64>,  // pre-relu of embed or fc1
    a1: Vec<f64>,    // post-relu of fc1 (empty for stage 0)
    ln_xh: Vec<f64>, // xhat of block norm
    ln_r: Vec<f64>,  // inv_std of block norm
}

fn stage_fwd(lay: Layout, s: usize, w: &[f64], h_in: &[f64], batch: usize) -> StageDetail {
    let d = lay.d;
    if s == 0 {
        let ew = &w[lay.embed_off..lay.embed_off + d * lay.in_dim];
        let eb = &w[lay.embed_off + d * lay.in_dim..lay.blocks_off];
        let pre1 = linear_fwd(h_in, batch, lay.in_dim, d, ew, eb);
        let h_out: Vec<f64> = pre1.iter().map(|&v| v.max(0.)).collect();
        StageDetail {
            h_out,
            x_in: h_in.to_vec(),
            pre1,
            a1: Vec::new(),
            ln_xh: Vec::new(),
            ln_r: Vec::new(),
        }
    } else {
        let off = lay.blocks_off + (s - 1) * lay.block_stride;
        let nw = &w[off..off + d];
        let nb = &w[off + d..off + 2 * d];
        let w1 = &w[off + 2 * d..off + 2 * d + d * d];
        let b1 = &w[off + 2 * d + d * d..off + 3 * d + d * d];
        let w2 = &w[off + 3 * d + d * d..off + 3 * d + 2 * d * d];
        let b2 = &w[off + 3 * d + 2 * d * d..off + lay.block_stride];
        let (xn, ln_xh, ln_r) = layer_norm_fwd(h_in, batch, d, Some(nw), Some(nb));
        let pre1 = linear_fwd(&xn, batch, d, d, w1, b1);
        let a1: Vec<f64> = pre1.iter().map(|&v| v.max(0.)).collect();
        let fc2 = linear_fwd(&a1, batch, d, d, w2, b2);
        let h_out: Vec<f64> = h_in.iter().zip(&fc2).map(|(a, b)| a + b).collect();
        StageDetail {
            h_out,
            x_in: xn,
            pre1,
            a1,
            ln_xh,
            ln_r,
        }
    }
}

pub fn forward(
    in_dim: usize,
    d: usize,
    depth: usize,
    classes: usize,
    weights: &[f64],
    x: &[f64],
) -> Result<Vec<f64>> {
    let lay = Layout::new(in_dim, d, depth, classes)?;
    if weights.len() != lay.total || x.is_empty() || !x.len().is_multiple_of(in_dim) {
        return Err("invalid ResMLP forward dimensions");
    }
    let batch = x.len() / in_dim;
    let mut h = x.to_vec();
    for s in 0..=depth {
        h = stage_fwd(lay, s, weights, &h, batch).h_out;
    }
    let nw = &weights[lay.norm_off..lay.norm_off + d];
    let nb = &weights[lay.norm_off + d..lay.head_off];
    let (feat, _, _) = layer_norm_fwd(&h, batch, d, Some(nw), Some(nb));
    let hw = &weights[lay.head_off..lay.head_off + classes * d];
    let hb = &weights[lay.head_off + classes * d..];
    Ok(linear_fwd(&feat, batch, d, classes, hw, hb))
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
        let mut sum = 0.;
        let mut exps = vec![0.; classes];
        for c in 0..classes {
            let e = (row[c] - mx).exp();
            exps[c] = e;
            sum += e;
        }
        let inv = sum.recip();
        for (c, &e) in exps.iter().enumerate() {
            err.push(e * inv - if c == y { 1. } else { 0. });
        }
    }
    err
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
            for p in probs.iter_mut() {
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

#[allow(clippy::too_many_arguments)]
fn lookahead_ce(
    feats: &[f64],
    hw_init: &[f64],
    hb_init: &[f64],
    labels: &[usize],
    d: usize,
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

    for _ in 0..steps {
        let logits = linear_fwd(feats, batch, d, classes, &hw, &hb);
        let err = softmax_err(&logits, labels, classes);
        for c in 0..classes {
            let mut gb = 0.;
            let row_w = &mut hw[c * d..(c + 1) * d];
            for b in 0..batch {
                let e = err[b * classes + c] * inv_b;
                gb += e;
                let fb = &feats[b * d..(b + 1) * d];
                let sc = step_a * e;
                for (wi, &fi) in row_w.iter_mut().zip(fb) {
                    *wi -= sc * fi;
                }
            }
            hb[c] -= step_a * gb;
        }
    }
    let logits = linear_fwd(feats, batch, d, classes, &hw, &hb);
    ce_mean(&logits, labels, classes)
}

/// Analytic matrix backpropagation for ResMLP (exact match to PyTorch autograd).
fn backprop_grad(lay: Layout, w: &[f64], x: &[f64], labels: &[usize], grad: &mut [f64]) -> f64 {
    let batch = labels.len();
    let inv_b = 1. / batch as f64;
    let d = lay.d;
    let classes = lay.classes;
    grad.fill(0.);

    // Forward through all stages
    let mut stages = Vec::with_capacity(lay.depth + 1);
    let mut cur = x;
    for s in 0..=lay.depth {
        let det = stage_fwd(lay, s, w, cur, batch);
        stages.push(det);
        cur = &stages.last().unwrap().h_out;
    }
    let nw = &w[lay.norm_off..lay.norm_off + d];
    let nb = &w[lay.norm_off + d..lay.head_off];
    let (feat, fn_xh, fn_r) = layer_norm_fwd(cur, batch, d, Some(nw), Some(nb));
    let hw = &w[lay.head_off..lay.head_off + classes * d];
    let hb = &w[lay.head_off + classes * d..];
    let logits = linear_fwd(&feat, batch, d, classes, hw, hb);
    let loss = ce_mean(&logits, labels, classes);

    // Backward through CE + head
    let mut err = softmax_err(&logits, labels, classes);
    for e in &mut err {
        *e *= inv_b;
    }
    let mut dfeat = vec![0.; batch * d];
    let (g_hw, g_hb) = grad[lay.head_off..].split_at_mut(classes * d);
    for b in 0..batch {
        let fb = &feat[b * d..(b + 1) * d];
        let dfb = &mut dfeat[b * d..(b + 1) * d];
        for c in 0..classes {
            let e = err[b * classes + c];
            g_hb[c] += e;
            let row_w = &hw[c * d..(c + 1) * d];
            let row_g = &mut g_hw[c * d..(c + 1) * d];
            for j in 0..d {
                row_g[j] += e * fb[j];
                dfb[j] += e * row_w[j];
            }
        }
    }

    // Backward through final norm
    let (gnw, gnb) = grad[lay.norm_off..lay.head_off].split_at_mut(d);
    let mut dh = layer_norm_bwd(&dfeat, &fn_xh, &fn_r, nw, batch, d, gnw, gnb);

    // Backward through residual blocks in reverse
    for s in (1..=lay.depth).rev() {
        let off = lay.blocks_off + (s - 1) * lay.block_stride;
        let det = &stages[s];
        let b_nw = &w[off..off + d];
        let w1 = &w[off + 2 * d..off + 2 * d + d * d];
        let w2 = &w[off + 3 * d + d * d..off + 3 * d + 2 * d * d];

        let mut da1 = vec![0.; batch * d];
        {
            let (g_w2, g_b2) =
                grad[off + 3 * d + d * d..off + lay.block_stride].split_at_mut(d * d);
            for b in 0..batch {
                let dhb = &dh[b * d..(b + 1) * d];
                let a1b = &det.a1[b * d..(b + 1) * d];
                let da1b = &mut da1[b * d..(b + 1) * d];
                for o in 0..d {
                    let g = dhb[o];
                    g_b2[o] += g;
                    let rw = &w2[o * d..(o + 1) * d];
                    let rg = &mut g_w2[o * d..(o + 1) * d];
                    for j in 0..d {
                        rg[j] += g * a1b[j];
                        da1b[j] += g * rw[j];
                    }
                }
            }
        }
        // ReLU backward
        for i in 0..batch * d {
            if det.pre1[i] <= 0. {
                da1[i] = 0.;
            }
        }
        let mut dxn = vec![0.; batch * d];
        {
            let (g_w1, g_b1) = grad[off + 2 * d..off + 3 * d + d * d].split_at_mut(d * d);
            for b in 0..batch {
                let dp = &da1[b * d..(b + 1) * d];
                let xnb = &det.x_in[b * d..(b + 1) * d];
                let dxnb = &mut dxn[b * d..(b + 1) * d];
                for o in 0..d {
                    let g = dp[o];
                    g_b1[o] += g;
                    let rw = &w1[o * d..(o + 1) * d];
                    let rg = &mut g_w1[o * d..(o + 1) * d];
                    for j in 0..d {
                        rg[j] += g * xnb[j];
                        dxnb[j] += g * rw[j];
                    }
                }
            }
        }
        let (gnw, gnb) = grad[off..off + 2 * d].split_at_mut(d);
        let d_res = layer_norm_bwd(&dxn, &det.ln_xh, &det.ln_r, b_nw, batch, d, gnw, gnb);
        for i in 0..batch * d {
            dh[i] += d_res[i];
        }
    }

    // Backward through embed + ReLU
    let det0 = &stages[0];
    let (g_ew, g_eb) = grad[lay.embed_off..lay.blocks_off].split_at_mut(d * lay.in_dim);
    for b in 0..batch {
        let dhb = &dh[b * d..(b + 1) * d];
        let preb = &det0.pre1[b * d..(b + 1) * d];
        let xb = &x[b * lay.in_dim..(b + 1) * lay.in_dim];
        for o in 0..d {
            if preb[o] <= 0. {
                continue;
            }
            let g = dhb[o];
            g_eb[o] += g;
            let rg = &mut g_ew[o * lay.in_dim..(o + 1) * lay.in_dim];
            for j in 0..lay.in_dim {
                rg[j] += g * xb[j];
            }
        }
    }
    loss
}

/// Box-Muller standard normal sample from Rng.
fn randn(rng: &mut Rng) -> f64 {
    let u1 = rng.unit().max(1e-15);
    let u2 = rng.unit();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn sample_unit(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|_| randn(rng)).collect();
    let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    for x in &mut v {
        *x /= nrm;
    }
    v
}

#[allow(clippy::too_many_arguments)]
fn sample_mup_stage_pert(
    lay: Layout,
    s: usize,
    w_stage: &[f64],
    x_in: &[f64],
    batch: usize,
    y_rms: f64,
    rho: f64,
    rng: &mut Rng,
) -> Vec<f64> {
    let d = lay.d;
    let in_f = if s == 0 { lay.in_dim } else { d };
    let x_rms = (x_in.iter().map(|v| v * v).sum::<f64>() / batch as f64)
        .sqrt()
        .max(1e-3);
    let depth_scale = (lay.depth.max(1) as f64).sqrt().recip();

    // Row-normalized batch inputs for exact active row-space sampling v = X_norm^T c
    let mut x_norm = vec![0.; batch * in_f];
    for b in 0..batch {
        let xr = &x_in[b * in_f..(b + 1) * in_f];
        let nrm = xr.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-8;
        let dst = &mut x_norm[b * in_f..(b + 1) * in_f];
        for j in 0..in_f {
            dst[j] = xr[j] / nrm;
        }
    }

    let sample_row_vec = |rng: &mut Rng| -> Vec<f64> {
        let c: Vec<f64> = (0..batch).map(|_| randn(rng)).collect();
        let mut v = vec![0.; in_f];
        for b in 0..batch {
            let cb = c[b];
            let xr = &x_norm[b * in_f..(b + 1) * in_f];
            for j in 0..in_f {
                v[j] += cb * xr[j];
            }
        }
        let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= nrm;
        }
        v
    };

    let mut delta = vec![0.; w_stage.len()];
    if s == 0 {
        // embed.weight [d, in_dim] + embed.bias [d]
        let u = sample_unit(rng, d);
        let v = sample_row_vec(rng);
        let sigma = rho * depth_scale * (y_rms / x_rms) * 2.0;
        for o in 0..d {
            for j in 0..in_f {
                delta[o * in_f + j] = u[o] * v[j] * sigma;
            }
        }
        let b_rms = (w_stage[d * in_f..].iter().map(|v| v * v).sum::<f64>() / d as f64)
            .sqrt()
            .max(0.05);
        let ub = sample_unit(rng, d);
        let sb = rho * depth_scale * b_rms * 0.5;
        for j in 0..d {
            delta[d * in_f + j] = ub[j] * sb;
        }
    } else {
        // norm.w [d], norm.b [d], fc1.w [d, d], fc1.b [d], fc2.w [d, d], fc2.b [d]
        let mut pos = 0;
        for _ in 0..2 {
            let rms = (w_stage[pos..pos + d].iter().map(|v| v * v).sum::<f64>() / d as f64)
                .sqrt()
                .max(0.05);
            let u = sample_unit(rng, d);
            let sc = rho * depth_scale * rms * 0.5;
            for j in 0..d {
                delta[pos + j] = u[j] * sc;
            }
            pos += d;
        }
        // fc1.w: input-aligned rank-1
        let u1 = sample_unit(rng, d);
        let v1 = sample_row_vec(rng);
        let s1 = rho * depth_scale * (y_rms / x_rms) * 2.0;
        for o in 0..d {
            for j in 0..d {
                delta[pos + o * d + j] = u1[o] * v1[j] * s1;
            }
        }
        pos += d * d;
        // fc1.b
        let b1_rms = (w_stage[pos..pos + d].iter().map(|v| v * v).sum::<f64>() / d as f64)
            .sqrt()
            .max(0.05);
        let ub1 = sample_unit(rng, d);
        for j in 0..d {
            delta[pos + j] = ub1[j] * rho * depth_scale * b1_rms * 0.5;
        }
        pos += d;
        // fc2.w: random rank-1 scaled by rms * sqrt(d) * 0.5
        let w2_rms = (w_stage[pos..pos + d * d].iter().map(|v| v * v).sum::<f64>()
            / (d * d) as f64)
            .sqrt()
            .max(0.05);
        let u2 = sample_unit(rng, d);
        let v2 = sample_unit(rng, d);
        let s2 = rho * depth_scale * w2_rms * (d as f64).sqrt() * 0.5;
        for o in 0..d {
            for j in 0..d {
                delta[pos + o * d + j] = u2[o] * v2[j] * s2;
            }
        }
        pos += d * d;
        // fc2.b
        let b2_rms = (w_stage[pos..pos + d].iter().map(|v| v * v).sum::<f64>() / d as f64)
            .sqrt()
            .max(0.05);
        let ub2 = sample_unit(rng, d);
        for j in 0..d {
            delta[pos + j] = ub2[j] * rho * depth_scale * b2_rms * 0.5;
        }
    }
    delta
}

/// Train ResMLP with any of: `"adamw"`, `"frozen_lh"`, `"block_lhl"`, `"dfa_es"`, `"align_es"`.
/// Returns `(final_weights, full_forward_equivalents, updates)`.
#[allow(clippy::too_many_arguments)]
pub fn train(
    in_dim: usize,
    d: usize,
    depth: usize,
    classes: usize,
    mode: &str,
    initial_weights: &[f64],
    x: &[f64],
    labels: &[usize],
    batch_size: usize,
    budget_fwds: usize,
    lr: f64,
    rho: f64,
    seed: u64,
) -> Result<(Vec<f64>, f64, usize)> {
    let lay = Layout::new(in_dim, d, depth, classes)?;
    if initial_weights.len() != lay.total {
        return Err("weight count mismatch");
    }
    if batch_size == 0
        || labels.is_empty()
        || !labels.len().is_multiple_of(batch_size)
        || x.len() != labels.len() * in_dim
    {
        return Err("invalid batch dimensions");
    }
    if !lr.is_finite() || lr <= 0. || !rho.is_finite() || rho <= 0. || budget_fwds == 0 {
        return Err("invalid hyperparameters");
    }

    let n_batches = labels.len() / batch_size;
    let n_stages = depth + 1;
    let mut w = initial_weights.to_vec();
    let mut rng = Rng(seed ^ 0x94D049BB133111EB);

    match mode {
        "adamw" => {
            // Exact end-to-end backpropagation + decoupled AdamW; budget_fwds = 3 * updates (1 fwd + 2 bwd nominal).
            let steps = (budget_fwds / 3).max(1);
            let mut m = vec![0.; lay.total];
            let mut v = vec![0.; lay.total];
            let mut dw = vec![0.; lay.total];
            let mut b1p = 1.0_f64;
            let mut b2p = 1.0_f64;
            for step in 1..=steps {
                let bi = (step - 1) % n_batches;
                let bx = &x[bi * batch_size * in_dim..(bi + 1) * batch_size * in_dim];
                let by = &labels[bi * batch_size..(bi + 1) * batch_size];
                backprop_grad(lay, &w, bx, by, &mut dw);
                b1p *= 0.9;
                b2p *= 0.999;
                let ss = lr / (1. - b1p);
                let ib2 = (1. - b2p).sqrt().recip();
                let dec = 1. - lr * 0.01;
                for i in 0..lay.total {
                    let g = dw[i];
                    m[i] = 0.9 * m[i] + 0.1 * g;
                    v[i] = 0.999 * v[i] + 0.001 * g * g;
                    w[i] = w[i] * dec - ss * m[i] / (v[i].sqrt() * ib2 + 1e-8);
                }
            }
            Ok((w, (steps * 3) as f64, steps))
        }
        "frozen_lh" => {
            let steps = (budget_fwds / 4).max(1);
            let head_n = classes * d + classes;
            let mut mh = vec![0.; head_n];
            let mut vh = vec![0.; head_n];
            let mut b1p = 1.0_f64;
            let mut b2p = 1.0_f64;
            let inv_b = 1. / batch_size as f64;
            for step in 1..=steps {
                let bi = (step - 1) % n_batches;
                let bx = &x[bi * batch_size * in_dim..(bi + 1) * batch_size * in_dim];
                let by = &labels[bi * batch_size..(bi + 1) * batch_size];
                let cur_lr =
                    lr * (0.5 * (1. + (PI * (step - 1) as f64 / steps as f64).cos()) * 0.7 + 0.3);
                let mut h = bx.to_vec();
                for s in 0..n_stages {
                    h = stage_fwd(lay, s, &w, &h, batch_size).h_out;
                }
                let (feat, _, _) = layer_norm_fwd(
                    &h,
                    batch_size,
                    d,
                    Some(&w[lay.norm_off..lay.norm_off + d]),
                    Some(&w[lay.norm_off + d..lay.head_off]),
                );
                let hw = &w[lay.head_off..lay.head_off + classes * d];
                let hb = &w[lay.head_off + classes * d..];
                let z = linear_fwd(&feat, batch_size, d, classes, hw, hb);
                let err = softmax_err(&z, by, classes);
                let mut gh = vec![0.; head_n];
                for b in 0..batch_size {
                    let fb = &feat[b * d..(b + 1) * d];
                    for c in 0..classes {
                        let e = err[b * classes + c] * inv_b;
                        gh[classes * d + c] += e;
                        for j in 0..d {
                            gh[c * d + j] += e * fb[j];
                        }
                    }
                }
                b1p *= 0.9;
                b2p *= 0.999;
                let ss = cur_lr / (1. - b1p);
                let ib2 = (1. - b2p).sqrt().recip();
                let dec = 1. - cur_lr * 0.01;
                for i in 0..head_n {
                    mh[i] = 0.9 * mh[i] + 0.1 * gh[i];
                    vh[i] = 0.999 * vh[i] + 0.001 * gh[i] * gh[i];
                    w[lay.head_off + i] =
                        w[lay.head_off + i] * dec - ss * mh[i] / (vh[i].sqrt() * ib2 + 1e-8);
                }
            }
            Ok((w, steps as f64, steps))
        }
        "block_lhl" => {
            // Partial-forward block-coordinate muP input-aligned rank-1 ES + 2-step head lookahead.
            let head_n = classes * d + classes;
            let mut mh = vec![0.; head_n];
            let mut vh = vec![0.; head_n];
            let mut m_fast: Vec<Vec<f64>> = (0..n_stages)
                .map(|s| {
                    let (a, b) = lay.stage_range(s);
                    vec![0.; b - a]
                })
                .collect();
            let mut stage_fwds = 0usize;
            let max_stage_fwds = budget_fwds * n_stages;
            let mut step = 0usize;
            let mut b1p = 1.0_f64;
            let mut b2p = 1.0_f64;
            let inv_b = 1. / batch_size as f64;
            let est_steps = ((budget_fwds as f64) / 2.5).max(1.0);
            let mut w_pert = w.clone();

            loop {
                let s_idx = step % n_stages;
                let tail_stages = n_stages - s_idx;
                let need = n_stages + 3 * tail_stages;
                if stage_fwds + need > max_stage_fwds {
                    break;
                }
                step += 1;
                let bi = (step - 1) % n_batches;
                let bx = &x[bi * batch_size * in_dim..(bi + 1) * batch_size * in_dim];
                let by = &labels[bi * batch_size..(bi + 1) * batch_size];
                let cur_lr = lr
                    * (0.5 * (1. + (PI * ((step - 1) as f64 / est_steps).min(1.0)).cos()) * 0.7
                        + 0.3);

                // Clean full forward
                let mut stages_h = Vec::with_capacity(n_stages);
                let mut cur = bx;
                for s in 0..n_stages {
                    let det = stage_fwd(lay, s, &w, cur, batch_size);
                    stages_h.push(det.h_out);
                    cur = stages_h.last().unwrap();
                }
                stage_fwds += n_stages;

                let (feat0, _, _) = layer_norm_fwd(
                    stages_h.last().unwrap(),
                    batch_size,
                    d,
                    Some(&w[lay.norm_off..lay.norm_off + d]),
                    Some(&w[lay.norm_off + d..lay.head_off]),
                );
                let hw = &w[lay.head_off..lay.head_off + classes * d];
                let hb = &w[lay.head_off + classes * d..];
                let z0 = linear_fwd(&feat0, batch_size, d, classes, hw, hb);
                let l0 = ce_mean(&z0, by, classes);
                let mut best_score = lookahead_ce(&feat0, hw, hb, by, d, classes, 0.5, 2);
                let mut best_delta: Option<Vec<f64>> = None;
                let mut best_feat = feat0.clone();
                let mut best_z = z0.clone();

                let h_in: &[f64] = if s_idx == 0 { bx } else { &stages_h[s_idx - 1] };
                let y_rms = (stages_h[s_idx].iter().map(|v| v * v).sum::<f64>()
                    / batch_size as f64)
                    .sqrt()
                    .max(1e-3);
                let (sa, sb) = lay.stage_range(s_idx);

                let cand = sample_mup_stage_pert(
                    lay,
                    s_idx,
                    &w[sa..sb],
                    h_in,
                    batch_size,
                    y_rms,
                    rho,
                    &mut rng,
                );
                let fnrm = m_fast[s_idx].iter().map(|v| v * v).sum::<f64>().sqrt();
                let p_deltas = if fnrm > 1e-12 {
                    let cnrm = cand.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let sc = cnrm / fnrm;
                    vec![m_fast[s_idx].iter().map(|&v| v * sc).collect(), cand]
                } else {
                    let cand2 = sample_mup_stage_pert(
                        lay,
                        s_idx,
                        &w[sa..sb],
                        h_in,
                        batch_size,
                        y_rms,
                        rho,
                        &mut rng,
                    );
                    vec![cand, cand2]
                };

                let tail_eval = |w_try: &[f64]| -> (Vec<f64>, Vec<f64>) {
                    let mut h = h_in.to_vec();
                    for j in s_idx..n_stages {
                        h = stage_fwd(lay, j, w_try, &h, batch_size).h_out;
                    }
                    let (f, _, _) = layer_norm_fwd(
                        &h,
                        batch_size,
                        d,
                        Some(&w_try[lay.norm_off..lay.norm_off + d]),
                        Some(&w_try[lay.norm_off + d..lay.head_off]),
                    );
                    let z = linear_fwd(
                        &f,
                        batch_size,
                        d,
                        classes,
                        &w_try[lay.head_off..lay.head_off + classes * d],
                        &w_try[lay.head_off + classes * d..],
                    );
                    (f, z)
                };

                w_pert.copy_from_slice(&w);
                let mut dz_list = Vec::with_capacity(2);
                let mut plosses = Vec::with_capacity(2);
                for dp in &p_deltas {
                    for i in 0..dp.len() {
                        w_pert[sa + i] = w[sa + i] + dp[i];
                    }
                    let (fi, zi) = tail_eval(&w_pert);
                    stage_fwds += tail_stages;
                    let li = ce_mean(&zi, by, classes);
                    let sc = lookahead_ce(&fi, hw, hb, by, d, classes, 0.5, 2);
                    dz_list.push(zi.iter().zip(&z0).map(|(a, b)| a - b).collect());
                    plosses.push(li);
                    if sc < best_score {
                        best_score = sc;
                        best_delta = Some(dp.clone());
                        best_feat = fi;
                        best_z = zi;
                    }
                }

                let coeffs = solve_surrogate_newton(&z0, &dz_list, l0, &plosses, classes, 0.5, 2.0);
                let comp: Vec<f64> = p_deltas[0]
                    .iter()
                    .zip(&p_deltas[1])
                    .map(|(&a, &b)| coeffs[0] * a + coeffs[1] * b)
                    .collect();
                for i in 0..comp.len() {
                    w_pert[sa + i] = w[sa + i] + comp[i];
                }
                let (fc, zc) = tail_eval(&w_pert);
                stage_fwds += tail_stages;
                let sc = lookahead_ce(&fc, hw, hb, by, d, classes, 0.5, 2);
                if sc < best_score {
                    best_delta = Some(comp);
                    best_feat = fc;
                    best_z = zc;
                }

                if let Some(dp) = best_delta {
                    for i in 0..dp.len() {
                        let d_step = 0.5 * dp[i];
                        w[sa + i] = (w[sa + i] + d_step) * (1. - 0.0005);
                        m_fast[s_idx][i] = 0.80 * m_fast[s_idx][i] + 0.20 * d_step;
                    }
                }

                let err = softmax_err(&best_z, by, classes);
                let mut gh = vec![0.; head_n];
                for b in 0..batch_size {
                    let fb = &best_feat[b * d..(b + 1) * d];
                    for c in 0..classes {
                        let e = err[b * classes + c] * inv_b;
                        gh[classes * d + c] += e;
                        for j in 0..d {
                            gh[c * d + j] += e * fb[j];
                        }
                    }
                }
                b1p *= 0.9;
                b2p *= 0.999;
                let ss = cur_lr / (1. - b1p);
                let ib2 = (1. - b2p).sqrt().recip();
                let dec = 1. - cur_lr * 0.01;
                for i in 0..head_n {
                    mh[i] = 0.9 * mh[i] + 0.1 * gh[i];
                    vh[i] = 0.999 * vh[i] + 0.001 * gh[i] * gh[i];
                    w[lay.head_off + i] =
                        w[lay.head_off + i] * dec - ss * mh[i] / (vh[i].sqrt() * ib2 + 1e-8);
                }
            }
            Ok((w, stage_fwds as f64 / n_stages as f64, step))
        }
        "dfa_es" | "align_es" => {
            // O(1) depth-invariant cost: 1 clean + 2 single-stage probes across all stages = 3 full fwd equivs/step!
            let use_dfa = mode == "dfa_es";
            let steps = (budget_fwds / 3).max(1);
            let inv_b = 1. / batch_size as f64;

            // Auxiliary local heads for stages 0..depth-1
            let aux_scale = (d as f64).sqrt().recip();
            let mut aux_w: Vec<Vec<f64>> = (0..depth)
                .map(|_| {
                    (0..classes * d)
                        .map(|_| randn(&mut rng) * aux_scale)
                        .collect()
                })
                .collect();
            let mut aux_b: Vec<Vec<f64>> = (0..depth).map(|_| vec![0.; classes]).collect();
            let mut aux_mw: Vec<Vec<f64>> = (0..depth).map(|_| vec![0.; classes * d]).collect();
            let mut aux_vw: Vec<Vec<f64>> = (0..depth).map(|_| vec![0.; classes * d]).collect();
            let mut aux_mb: Vec<Vec<f64>> = (0..depth).map(|_| vec![0.; classes]).collect();
            let mut aux_vb: Vec<Vec<f64>> = (0..depth).map(|_| vec![0.; classes]).collect();

            // Fixed random feedback matrices B_s [d, classes] for strict DFA (no weight transport!)
            let b_scale = (classes as f64).sqrt().recip();
            let dfa_b: Vec<Vec<f64>> = (0..n_stages)
                .map(|_| {
                    (0..d * classes)
                        .map(|_| randn(&mut rng) * b_scale)
                        .collect()
                })
                .collect();

            let mut m_st = vec![0.; lay.total];
            let mut v_st = vec![0.; lay.total];
            let mut b1p = 1.0_f64;
            let mut b2p = 1.0_f64;
            let mut w_pert = w.clone();

            for step in 1..=steps {
                let bi = (step - 1) % n_batches;
                let bx = &x[bi * batch_size * in_dim..(bi + 1) * batch_size * in_dim];
                let by = &labels[bi * batch_size..(bi + 1) * batch_size];
                let cur_lr =
                    lr * (0.5 * (1. + (PI * (step - 1) as f64 / steps as f64).cos()) * 0.7 + 0.3);
                b1p *= 0.9;
                b2p *= 0.999;
                let ss = cur_lr / (1. - b1p);
                let ib2 = (1. - b2p).sqrt().recip();
                let dec = 1. - cur_lr * 0.01;

                let mut h_in = bx.to_vec();
                for s in 0..n_stages {
                    let (sa, sb) = lay.stage_range(s);
                    let slen = sb - sa;
                    let det = stage_fwd(lay, s, &w, &h_in, batch_size);
                    let is_last = s == n_stages - 1;

                    let eval_stage_head = |h_val: &[f64],
                                           w_ref: &[f64],
                                           aw: &[f64],
                                           ab: &[f64]|
                     -> (Vec<f64>, Vec<f64>) {
                        let (f, _, _) = if is_last {
                            layer_norm_fwd(
                                h_val,
                                batch_size,
                                d,
                                Some(&w_ref[lay.norm_off..lay.norm_off + d]),
                                Some(&w_ref[lay.norm_off + d..lay.head_off]),
                            )
                        } else {
                            layer_norm_fwd(h_val, batch_size, d, None, None)
                        };
                        let z = linear_fwd(&f, batch_size, d, classes, aw, ab);
                        (f, z)
                    };

                    let (hw, hb): (&[f64], &[f64]) = if is_last {
                        (
                            &w[lay.head_off..lay.head_off + classes * d],
                            &w[lay.head_off + classes * d..],
                        )
                    } else {
                        (&aux_w[s], &aux_b[s])
                    };

                    let (feat0, z0) = eval_stage_head(&det.h_out, &w, hw, hb);
                    let l0 = ce_mean(&z0, by, classes);
                    let err = softmax_err(&z0, by, classes);

                    // Project local 10-class error into R^d (either fixed random B_s or local W_aux_s^T)
                    let mut fb = vec![0.; batch_size * d];
                    if use_dfa {
                        let bm = &dfa_b[s]; // [d, classes]
                        for b in 0..batch_size {
                            let er = &err[b * classes..(b + 1) * classes];
                            let fbr = &mut fb[b * d..(b + 1) * d];
                            for j in 0..d {
                                fbr[j] = dot(&bm[j * classes..(j + 1) * classes], er);
                            }
                        }
                    } else {
                        for b in 0..batch_size {
                            let er = &err[b * classes..(b + 1) * classes];
                            let fbr = &mut fb[b * d..(b + 1) * d];
                            for c in 0..classes {
                                let e = er[c];
                                let rw = &hw[c * d..(c + 1) * d];
                                for j in 0..d {
                                    fbr[j] += e * rw[j];
                                }
                            }
                        }
                    }

                    // Build strictly local outer-product proposal g_loc for stage s (ZERO inter-layer backprop!)
                    let mut g_loc = vec![0.; slen];
                    if s == 0 {
                        for b in 0..batch_size {
                            let fbr = &fb[b * d..(b + 1) * d];
                            let pre = &det.pre1[b * d..(b + 1) * d];
                            let xb = &det.x_in[b * in_dim..(b + 1) * in_dim];
                            for o in 0..d {
                                if pre[o] <= 0. {
                                    continue;
                                }
                                let g = fbr[o] * inv_b;
                                g_loc[d * in_dim + o] += g;
                                let row = &mut g_loc[o * in_dim..(o + 1) * in_dim];
                                for j in 0..in_dim {
                                    row[j] += g * xb[j];
                                }
                            }
                        }
                    } else {
                        let fc1_w_off = 2 * d;
                        let fc1_b_off = 2 * d + d * d;
                        let fc2_w_off = 3 * d + d * d;
                        let fc2_b_off = 3 * d + 2 * d * d;
                        for b in 0..batch_size {
                            let fbr = &fb[b * d..(b + 1) * d];
                            let pre1 = &det.pre1[b * d..(b + 1) * d];
                            let a1 = &det.a1[b * d..(b + 1) * d];
                            let xn = &det.x_in[b * d..(b + 1) * d];
                            for o in 0..d {
                                let g2 = fbr[o] * inv_b;
                                g_loc[fc2_b_off + o] += g2;
                                let row2 = &mut g_loc[fc2_w_off + o * d..fc2_w_off + (o + 1) * d];
                                for j in 0..d {
                                    row2[j] += g2 * a1[j];
                                }
                                if pre1[o] > 0. {
                                    let g1 = fbr[o] * inv_b;
                                    g_loc[fc1_b_off + o] += g1;
                                    let row1 =
                                        &mut g_loc[fc1_w_off + o * d..fc1_w_off + (o + 1) * d];
                                    for j in 0..d {
                                        row1[j] += g1 * xn[j];
                                    }
                                }
                            }
                        }
                    }

                    // Candidate 1: AdamW-preconditioned local proposal
                    let mut d1 = vec![0.; slen];
                    for i in 0..slen {
                        let mn = 0.9 * m_st[sa + i] + 0.1 * g_loc[i];
                        let vn = 0.999 * v_st[sa + i] + 0.001 * g_loc[i] * g_loc[i];
                        d1[i] = -ss * mn / (vn.sqrt() * ib2 + 1e-8);
                    }

                    // ES Probe 1 (1/n_stages full fwd)
                    w_pert.copy_from_slice(&w);
                    for i in 0..slen {
                        w_pert[sa + i] = w[sa + i] + d1[i];
                    }
                    let h1 = stage_fwd(lay, s, &w_pert, &h_in, batch_size).h_out;
                    let (f1, z1) = eval_stage_head(&h1, &w_pert, hw, hb);
                    let l1 = ce_mean(&z1, by, classes);

                    // ES Probe 2: 1D convex Newton line-search along d1 (1/n_stages full fwd)
                    let dz1: Vec<f64> = z1.iter().zip(&z0).map(|(a, b)| a - b).collect();
                    let a_opt = solve_surrogate_newton(&z0, &[dz1], l0, &[l1], classes, 0.05, 3.0);
                    let d2: Vec<f64> = d1.iter().map(|&v| a_opt[0] * v).collect();
                    for i in 0..slen {
                        w_pert[sa + i] = w[sa + i] + d2[i];
                    }
                    let h2 = stage_fwd(lay, s, &w_pert, &h_in, batch_size).h_out;
                    let (f2, z2) = eval_stage_head(&h2, &w_pert, hw, hb);
                    let l2 = ce_mean(&z2, by, classes);

                    // Monotonic ES acceptance
                    let mut best_l = l0;
                    let mut best_d: Option<&[f64]> = None;
                    let mut best_h = det.h_out;
                    let mut best_f = feat0;
                    let mut best_z = z0;
                    if l1 < best_l {
                        best_l = l1;
                        best_d = Some(&d1);
                        best_h = h1;
                        best_f = f1;
                        best_z = z1;
                    }
                    if l2 < best_l {
                        best_d = Some(&d2);
                        best_h = h2;
                        best_f = f2;
                        best_z = z2;
                    }

                    if let Some(bd) = best_d {
                        for i in 0..slen {
                            w[sa + i] = (w[sa + i] + bd[i]) * dec;
                            m_st[sa + i] = 0.9 * m_st[sa + i] + 0.1 * g_loc[i];
                            v_st[sa + i] = 0.999 * v_st[sa + i] + 0.001 * g_loc[i] * g_loc[i];
                        }
                    }

                    // Local readout update (0 extra forwards)
                    let err_b = softmax_err(&best_z, by, classes);
                    let mut ghw = vec![0.; classes * d];
                    let mut ghb = vec![0.; classes];
                    for b in 0..batch_size {
                        let fb_row = &best_f[b * d..(b + 1) * d];
                        for c in 0..classes {
                            let e = err_b[b * classes + c] * inv_b;
                            ghb[c] += e;
                            for j in 0..d {
                                ghw[c * d + j] += e * fb_row[j];
                            }
                        }
                    }
                    if is_last {
                        for (i, &g) in ghw.iter().enumerate() {
                            let idx = lay.head_off + i;
                            m_st[idx] = 0.9 * m_st[idx] + 0.1 * g;
                            v_st[idx] = 0.999 * v_st[idx] + 0.001 * g * g;
                            w[idx] =
                                w[idx] * dec - ss * m_st[idx] / (v_st[idx].sqrt() * ib2 + 1e-8);
                        }
                        for (c, &g) in ghb.iter().enumerate() {
                            let idx = lay.head_off + classes * d + c;
                            m_st[idx] = 0.9 * m_st[idx] + 0.1 * g;
                            v_st[idx] = 0.999 * v_st[idx] + 0.001 * g * g;
                            w[idx] =
                                w[idx] * dec - ss * m_st[idx] / (v_st[idx].sqrt() * ib2 + 1e-8);
                        }
                    } else {
                        for i in 0..classes * d {
                            aux_mw[s][i] = 0.9 * aux_mw[s][i] + 0.1 * ghw[i];
                            aux_vw[s][i] = 0.999 * aux_vw[s][i] + 0.001 * ghw[i] * ghw[i];
                            aux_w[s][i] = aux_w[s][i] * dec
                                - ss * aux_mw[s][i] / (aux_vw[s][i].sqrt() * ib2 + 1e-8);
                        }
                        for c in 0..classes {
                            aux_mb[s][c] = 0.9 * aux_mb[s][c] + 0.1 * ghb[c];
                            aux_vb[s][c] = 0.999 * aux_vb[s][c] + 0.001 * ghb[c] * ghb[c];
                            aux_b[s][c] = aux_b[s][c] * dec
                                - ss * aux_mb[s][c] / (aux_vb[s][c].sqrt() * ib2 + 1e-8);
                        }
                    }
                    h_in = best_h;
                }
            }
            Ok((w, (steps * 3) as f64, steps))
        }
        _ => Err("unknown scaling mode"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytic_backprop_matches_finite_differences() {
        let mut rng = Rng(2026);
        let lay = Layout::new(12, 8, 2, 4).unwrap();
        let mut w: Vec<f64> = (0..lay.total)
            .map(|_| (rng.unit() * 2. - 1.) * 0.25)
            .collect();
        let x: Vec<f64> = (0..3 * 12).map(|_| rng.unit() * 2. - 1.).collect();
        let y = [0, 2, 3];
        let mut dw = vec![0.; lay.total];
        backprop_grad(lay, &w, &x, &y, &mut dw);
        let h = 1e-6;
        let mut max_err = 0.0_f64;
        for i in 0..lay.total {
            let orig = w[i];
            w[i] = orig + h;
            let lp = ce_mean(&forward(12, 8, 2, 4, &w, &x).unwrap(), &y, 4);
            w[i] = orig - h;
            let lm = ce_mean(&forward(12, 8, 2, 4, &w, &x).unwrap(), &y, 4);
            w[i] = orig;
            let fd = (lp - lm) / (2. * h);
            max_err = max_err.max((dw[i] - fd).abs());
        }
        assert!(max_err < 1e-7, "max_err={max_err:e}");
    }

    #[test]
    fn all_scaling_modes_reduce_loss_and_respect_budget() {
        let mut rng = Rng(999);
        let n = param_count(16, 12, 2, 4);
        let w: Vec<f64> = (0..n).map(|_| (rng.unit() * 2. - 1.) * 0.15).collect();
        let x: Vec<f64> = (0..40 * 16).map(|_| rng.unit()).collect();
        let y: Vec<usize> = (0..40).map(|i| i % 4).collect();
        let l0 = ce_mean(&forward(16, 12, 2, 4, &w, &x).unwrap(), &y, 4);
        for mode in ["adamw", "frozen_lh", "block_lhl", "dfa_es", "align_es"] {
            let (w1, f1, u1) =
                train(16, 12, 2, 4, mode, &w, &x, &y, 20, 120, 0.01, 0.08, 7).unwrap();
            let (w2, f2, u2) =
                train(16, 12, 2, 4, mode, &w, &x, &y, 20, 120, 0.01, 0.08, 7).unwrap();
            assert_eq!(w1, w2);
            assert_eq!(f1, f2);
            assert_eq!(u1, u2);
            assert!(f1 <= 120.0 + 1e-9);
            let l1 = ce_mean(&forward(16, 12, 2, 4, &w1, &x).unwrap(), &y, 4);
            assert!(l1 < l0, "{mode}: {l0} -> {l1}");
        }
    }
}
