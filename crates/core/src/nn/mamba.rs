//! Recurrent evaluation of projected Mamba mixers, with explicit, caller-owned
//! caches. Projections before and after these scans use the shared linear kernel.
use super::{affine, check, dot, get, normalize, optional, sigmoid, silu, size, softplus, Result};
use std::f64::consts::PI;

pub(super) fn scan(op: &str, dims: &[usize], a: &[&[f64]], opts: &[f64]) -> Result<Vec<Vec<f64>>> {
    if op == "mamba3" {
        return third(dims, a, opts);
    }
    let &[batches, len, d, n, k, p, groups, rank, before] = dims else {
        return Err("bad Mamba scan dimensions");
    };
    let &[x, w, b, wx, wd, dt_bias, a_log, skip, norm, history, initial] = a else {
        return Err("bad Mamba scan arguments");
    };
    let first = op == "mamba";
    if p == 0
        || groups == 0
        || d % p != 0
        || (d / p) % groups != 0
        || (first && (p != 1 || groups != 1))
    {
        return Err("invalid SSM head layout");
    }
    let heads = d / p;
    let bc = size(&[2, groups, n])?;
    let channels = if first { d } else { d + bc };
    let width = if first { 2 * d } else { d + channels + heads };
    check(x, &[batches, len, width])?;
    check(w, &[channels, k])?;
    optional(b, channels)?;
    check(dt_bias, &[heads])?;
    check(history, &[batches, channels, k])?;
    check(initial, &[batches, d, n])?;
    if first {
        check(wx, &[rank + bc, d])?;
        check(wd, &[d, rank])?;
        check(a_log, &[d, n])?;
        check(skip, &[d])?;
    } else {
        check(a_log, &[heads])?;
        if skip.len() != d {
            check(skip, &[heads])?
        }
        optional(norm, d)?;
    }
    let mut conv = history.to_vec();
    let mut state = initial.to_vec();
    let mut out = vec![0.; size(&[batches, len, d])?];
    let mut local = vec![0.; channels];
    let mut proj = vec![0.; if first { rank + bc } else { 0 }];
    let mut steps = vec![0.; heads];
    for (row, token) in x.chunks_exact(width).enumerate() {
        let batch = row / len;
        let (values, z) = if first {
            (&token[..d], &token[d..])
        } else {
            (&token[d..d + channels], &token[..d])
        };
        for (j, v) in local.iter_mut().enumerate() {
            let start = (batch * channels + j) * k;
            let buf = &mut conv[start..start + k];
            buf.rotate_left(1);
            buf[k - 1] = values[j];
            *v = silu(dot(buf, &w[j * k..(j + 1) * k]) + get(b, j, 0.));
        }
        let factors = if first {
            affine(&local, wx, &[], &mut proj);
            affine(&proj[..rank], wd, dt_bias, &mut steps);
            &proj[rank..]
        } else {
            for h in 0..heads {
                steps[h] = token[d + channels + h] + dt_bias[h]
            }
            &local[d..]
        };
        let y = &mut out[row * d..(row + 1) * d];
        for (j, v) in y.iter_mut().enumerate() {
            let h = j / p;
            let dt = softplus(steps[h]);
            let offset = h / (heads / groups) * n;
            let start = (batch * d + j) * n;
            let mem = &mut state[start..start + n];
            let alpha = if first {
                0.
            } else {
                (-dt * a_log[h].exp()).exp()
            };
            for (s, m) in mem.iter_mut().enumerate() {
                let decay = if first {
                    (-dt * a_log[j * n + s].exp()).exp()
                } else {
                    alpha
                };
                *m = decay * *m + dt * local[j] * factors[offset + s];
            }
            let c = bc / 2 + offset;
            *v =
                dot(mem, &factors[c..c + n]) + skip[if skip.len() == d { j } else { h }] * local[j];
            if norm.is_empty() || before == 0 {
                *v *= silu(z[j])
            }
        }
        if !norm.is_empty() {
            let group = d / groups;
            for (chunk, weight) in y.chunks_exact_mut(group).zip(norm.chunks_exact(group)) {
                normalize(chunk, weight, &[], 1e-5, true);
            }
            if before != 0 {
                for (v, &gate) in y.iter_mut().zip(z) {
                    *v *= silu(gate)
                }
            }
        }
    }
    Ok(vec![out, conv, state])
}

fn rotary(x: &mut [f64], phase: &[f64]) {
    for (pair, &angle) in x.as_chunks_mut::<2>().0.iter_mut().zip(phase) {
        let (s, c) = angle.sin_cos();
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * c - b * s;
        pair[1] = a * s + b * c;
    }
}

// K and V caches use [batch, heads, rank, state or head width]. V is already
// projected, so a split sequence preserves the previous trapezoid endpoint.
fn third(dims: &[usize], a: &[&[f64]], opts: &[f64]) -> Result<Vec<Vec<f64>>> {
    let &[batches, len, d, n, p, groups, r, angles, mimo] = dims else {
        return Err("bad Mamba-3 dimensions");
    };
    let &[x, dt_bias, bb, cb, bnorm, cnorm, skip, mx, mz, mo, norm, phase0, s0, k0, v0] = a else {
        return Err("bad Mamba-3 arguments");
    };
    let &[floor] = opts else {
        return Err("missing A floor");
    };
    if p == 0
        || d % p != 0
        || groups == 0
        || (d / p) % groups != 0
        || angles == 0
        || 2 * angles > n
        || (mimo == 0 && r != 1)
        || !floor.is_finite()
        || floor < 0.
    {
        return Err("invalid Mamba-3 configuration");
    }
    let heads = d / p;
    let bc = size(&[r, groups, n])?;
    let width = 2 * d + 2 * bc + 3 * heads + angles;
    check(x, &[batches, len, width])?;
    for a in [dt_bias, skip] {
        check(a, &[heads])?
    }
    for a in [bb, cb] {
        check(a, &[heads, r, n])?
    }
    for a in [bnorm, cnorm] {
        check(a, &[n])?
    }
    for a in [mx, mz, mo] {
        if mimo != 0 {
            check(a, &[heads, r, p])?
        } else if !a.is_empty() {
            return Err("unexpected MIMO weight");
        }
    }
    optional(norm, d)?;
    check(phase0, &[batches, heads, angles])?;
    check(s0, &[batches, d, n])?;
    check(k0, &[batches, heads, r, n])?;
    check(v0, &[batches, heads, r, p])?;
    let mut phase = phase0.to_vec();
    let mut state = s0.to_vec();
    let mut keys = k0.to_vec();
    let mut values = v0.to_vec();
    let mut out = vec![0.; size(&[batches, len, d])?];
    let mut k = vec![0.; r * n];
    let mut q = vec![0.; r * n];
    let mut v = vec![0.; r * p];
    let mut y = vec![0.; p];
    for (row, token) in x.chunks_exact(width).enumerate() {
        let batch = row / len;
        let control = &token[2 * d + 2 * bc..];
        for h in 0..heads {
            let bh = batch * heads + h;
            let group = h / (heads / groups);
            let dt = softplus(control[h] + dt_bias[h]);
            let a = control[heads + h];
            let rate = if a >= 0. { 1. + a } else { 1. / (1. - a) };
            let alpha = (-rate.max(floor) * dt).exp();
            let trap = sigmoid(control[2 * heads + h]);
            let beta = (1. - trap) * dt * alpha;
            let gamma = trap * dt;
            let theta = &mut phase[bh * angles..(bh + 1) * angles];
            for (angle, &raw) in theta.iter_mut().zip(&control[3 * heads..]) {
                *angle += raw.tanh() * PI * dt;
                if mimo == 0 {
                    *angle = angle.rem_euclid(2. * PI)
                }
            }
            for rank in 0..r {
                let src = 2 * d + (rank * groups + group) * n;
                let hr = h * r + rank;
                for (buf, start, w, bias) in
                    [(&mut k, src, bnorm, bb), (&mut q, src + bc, cnorm, cb)]
                {
                    let chunk = &mut buf[rank * n..(rank + 1) * n];
                    chunk.copy_from_slice(&token[start..start + n]);
                    normalize(chunk, w, &[], 1e-5, true);
                    for (j, u) in chunk.iter_mut().enumerate() {
                        *u += bias[hr * n + j]
                    }
                    rotary(chunk, theta);
                }
                for j in 0..p {
                    v[rank * p + j] = token[d + h * p + j] * get(mx, hr * p + j, 1.)
                }
            }
            let old_k = &mut keys[bh * r * n..(bh + 1) * r * n];
            let old_v = &mut values[bh * r * p..(bh + 1) * r * p];
            let s = &mut state[bh * p * n..(bh + 1) * p * n];
            for j in 0..p {
                for u in 0..n {
                    let mut prev = 0.;
                    let mut curr = 0.;
                    for l in 0..r {
                        prev += old_k[l * n + u] * old_v[l * p + j];
                        curr += k[l * n + u] * v[l * p + j];
                    }
                    let mem = &mut s[j * n + u];
                    *mem = alpha * *mem + beta * prev + gamma * curr;
                }
            }
            old_k.copy_from_slice(&k);
            old_v.copy_from_slice(&v);
            for l in 0..r {
                for j in 0..p {
                    y[j] = dot(&s[j * n..(j + 1) * n], &q[l * n..(l + 1) * n])
                        + skip[h] * v[l * p + j];
                }
                if !norm.is_empty() {
                    normalize(&mut y, &norm[h * p..(h + 1) * p], &[], 1e-5, true)
                }
                for j in 0..p {
                    let id = (h * r + l) * p + j;
                    let gate = silu(token[h * p + j] * get(mz, id, 1.));
                    out[row * d + h * p + j] += y[j] * gate * get(mo, id, 1.);
                }
            }
        }
    }
    Ok(vec![out, phase, state, keys, values])
}
