use super::{affine, check, dot, optional, sigmoid, size, Result};

// One direction of a recurrent layer in batch-major order, with PyTorch gate layout.
pub(super) fn recurrent(op: &str, dims: &[usize], a: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
    let &[batch, len, i, h, reverse] = dims else {
        return Err("bad recurrent dimensions");
    };
    let &[x, wi, wh, bi, bh, h0, c0] = a else {
        return Err("bad recurrent arguments");
    };
    let gates = match op {
        "gru" => 3,
        "lstm" => 4,
        _ => 1,
    };
    let width = size(&[gates, h])?;
    check(x, &[batch, len, i])?;
    check(wi, &[width, i])?;
    check(wh, &[width, h])?;
    optional(bi, width)?;
    optional(bh, width)?;
    check(h0, &[batch, h])?;
    if op == "lstm" {
        check(c0, &[batch, h])?
    }
    let mut hidden = h0.to_vec();
    let mut cell = c0.to_vec();
    let mut y = vec![0.; size(&[batch, len, h])?];
    let mut u = vec![0.; width];
    let mut v = vec![0.; width];
    for b in 0..batch {
        let state = &mut hidden[b * h..(b + 1) * h];
        for t in 0..len {
            let row = b * len + if reverse == 0 { t } else { len - t - 1 };
            affine(&x[row * i..(row + 1) * i], wi, bi, &mut u);
            affine(state, wh, bh, &mut v);
            for j in 0..h {
                let gate = |g: usize| u[g * h + j] + v[g * h + j];
                state[j] = match op {
                    "rnn_relu" => gate(0).max(0.),
                    "rnn_tanh" => gate(0).tanh(),
                    "gru" => {
                        let reset = sigmoid(gate(0));
                        let update = sigmoid(gate(1));
                        let new = (u[2 * h + j] + reset * v[2 * h + j]).tanh();
                        (1. - update) * new + update * state[j]
                    }
                    _ => {
                        let c = &mut cell[b * h + j];
                        *c = sigmoid(gate(1)) * *c + sigmoid(gate(0)) * gate(2).tanh();
                        sigmoid(gate(3)) * c.tanh()
                    }
                };
                y[row * h + j] = state[j];
            }
        }
    }
    let mut result = vec![y, hidden];
    if op == "lstm" {
        result.push(cell)
    }
    Ok(result)
}

// Q, K and V are projected. A mask may be global or have one plane per batch/head.
pub(super) fn attention(dims: &[usize], a: &[&[f64]]) -> Result<Vec<Vec<f64>>> {
    let &[batch, t, s, d, heads, causal, save] = dims else {
        return Err("bad attention dimensions");
    };
    let &[q, k, v, mask, pad, drop] = a else {
        return Err("bad attention arguments");
    };
    check(q, &[batch, t, d])?;
    check(k, &[batch, s, d])?;
    check(v, &[batch, s, d])?;
    if heads == 0 || d % heads != 0 {
        return Err("invalid attention head count");
    }
    let plane = size(&[t, s])?;
    if !mask.is_empty() && mask.len() != plane {
        check(mask, &[batch, heads, t, s])?
    }
    if !pad.is_empty() {
        check(pad, &[batch, s])?
    }
    if !drop.is_empty() {
        check(drop, &[batch, heads, t, s])?
    }
    let p = d / heads;
    let scale = (p as f64).sqrt().recip();
    let mut y = vec![0.; q.len()];
    let mut weights = if save != 0 {
        Vec::with_capacity(size(&[batch, heads, t, s])?)
    } else {
        vec![]
    };
    let mut scores = vec![0.; s];
    for b in 0..batch {
        for h in 0..heads {
            for i in 0..t {
                let qi = (b * t + i) * d + h * p;
                let index = ((b * heads + h) * t + i) * s;
                for (j, logit) in scores.iter_mut().enumerate() {
                    let kj = (b * s + j) * d + h * p;
                    *logit = dot(&q[qi..qi + p], &k[kj..kj + p]) * scale;
                    if !mask.is_empty() {
                        *logit += mask[(index + j) % mask.len()]
                    }
                    if !pad.is_empty() {
                        *logit += pad[b * s + j]
                    }
                    if causal != 0 && j > i {
                        *logit = f64::NEG_INFINITY
                    }
                }
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if max == f64::NEG_INFINITY && save == 0 {
                    continue;
                }
                let mut sum = 0.;
                for e in &mut scores {
                    *e = (*e - max).exp();
                    sum += *e
                }
                for (j, &e) in scores.iter().enumerate() {
                    let weight = e / sum * super::get(drop, index + j, 1.);
                    let vj = (b * s + j) * d + h * p;
                    for a in 0..p {
                        y[qi + a] += weight * v[vj + a]
                    }
                    if save != 0 {
                        weights.push(weight)
                    }
                }
            }
        }
    }
    let mut result = vec![y];
    if save != 0 {
        result.push(weights)
    }
    Ok(result)
}
