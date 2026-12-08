//! Forward-only CPU reference operators. Buffers are row-major, in f64.
//! Each kernel validates the packed ABI before indexing any input.
mod mamba;
mod sequence;
mod spatial;
use crate::{kernels::Rng, Result};

const LIMIT: usize = 1 << 27;
fn size(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .filter(|&n| n > 0 && n <= LIMIT)
            .ok_or("invalid or oversized tensor")
    })
}
fn check(x: &[f64], shape: &[usize]) -> Result<()> {
    if size(shape)? != x.len() {
        return Err("tensor length does not match shape");
    }
    Ok(())
}
fn optional(x: &[f64], n: usize) -> Result<()> {
    if x.is_empty() {
        Ok(())
    } else {
        check(x, &[n])
    }
}
fn get(x: &[f64], i: usize, default: f64) -> f64 {
    x.get(i).copied().unwrap_or(default)
}
fn dot(x: &[f64], w: &[f64]) -> f64 {
    x.iter().zip(w).map(|(a, b)| a * b).sum()
}
fn affine(x: &[f64], w: &[f64], b: &[f64], y: &mut [f64]) {
    for (i, row) in w.chunks_exact(x.len()).enumerate() {
        y[i] = dot(x, row) + get(b, i, 0.);
    }
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}
fn normalize(x: &mut [f64], w: &[f64], b: &[f64], eps: f64, rms: bool) {
    let mean = if rms {
        0.
    } else {
        x.iter().sum::<f64>() / x.len() as f64
    };
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    let r = (var + eps).sqrt().recip();
    for (i, v) in x.iter_mut().enumerate() {
        *v = (*v - mean) * r * get(w, i, 1.) + get(b, i, 0.);
    }
}

/// Execute an operator. Missing optional tensors are represented by empty buffers.
/// The Python adapters supply the same dimensions and weight order used here.
pub fn run(op: &str, dims: &[usize], args: &[Vec<f64>], opts: &[f64]) -> Result<Vec<Vec<f64>>> {
    let a = args.iter().map(Vec::as_slice).collect::<Vec<_>>();
    if dims.iter().any(|&d| d > LIMIT) || a.iter().any(|x| x.len() > LIMIT) {
        return Err("tensor limit exceeded");
    }
    let y = match (op, dims, a.as_slice(), opts) {
        ("cross_entropy", &[classes], &[x, labels], []) => {
            check(x, &[labels.len(), classes])?;
            let mut losses = Vec::with_capacity(labels.len());
            for (row, &index) in x.chunks_exact(classes).zip(labels) {
                if index.fract() != 0. || index < 0. || index >= classes as f64 {
                    return Err("target class out of range");
                }
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let log_sum = row.iter().map(|a| (a - max).exp()).sum::<f64>().ln();
                losses.push(log_sum + (max - row[index as usize]));
            }
            losses
        }
        ("mse", [], &[x, y], []) if x.len() == y.len() => {
            x.iter().zip(y).map(|(a, b)| (a - b).powi(2)).collect()
        }
        ("reduce", &[mean], &[x], []) if !x.is_empty() => {
            vec![x.iter().sum::<f64>() / if mean == 1 { x.len() as f64 } else { 1. }]
        }
        ("linear", &[n, i, o], &[x, w, b], []) => {
            check(x, &[n, i])?;
            check(w, &[o, i])?;
            optional(b, o)?;
            let mut y = vec![0.; size(&[n, o])?];
            for (row, out) in x.chunks_exact(i).zip(y.chunks_exact_mut(o)) {
                affine(row, w, b, out)
            }
            y
        }
        ("embedding", &[n, d], &[indices, w], []) => {
            check(w, &[n, d])?;
            let mut y = Vec::with_capacity(size(&[indices.len(), d])?);
            for &v in indices {
                if v.fract() != 0. || v < 0. || v >= n as f64 {
                    return Err("invalid embedding index");
                }
                let start = v as usize * d;
                y.extend_from_slice(&w[start..start + d]);
            }
            y
        }
        ("layer_norm" | "rms_norm", &[d], &[x, w, b], &[eps]) => {
            optional(w, d)?;
            optional(b, d)?;
            if d == 0 || !x.len().is_multiple_of(d) || !eps.is_finite() || eps < 0. {
                return Err("invalid normalization");
            }
            let mut y = x.to_vec();
            for row in y.chunks_exact_mut(d) {
                normalize(row, w, b, eps, op == "rms_norm")
            }
            y
        }
        ("relu" | "gelu" | "silu" | "tanh", [], &[x], []) => x
            .iter()
            .map(|&v| match op {
                "relu" => v.max(0.),
                "silu" => silu(v),
                "tanh" => v.tanh(),
                _ => 0.5 * v * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2),
            })
            .collect(),
        ("add", [], &[x, z], []) if x.len() == z.len() => {
            x.iter().zip(z).map(|(a, b)| a + b).collect()
        }
        ("dropout", &[lo, hi], &[x], &[p]) if (0.0..=1.0).contains(&p) => {
            let mut rng = Rng((lo as u64) | ((hi as u64) << 26));
            x.iter()
                .map(|v| if rng.unit() < p { 0. } else { v / (1. - p) })
                .collect()
        }
        ("dt_init", [], &[u], &[low, high, floor])
            if low > 0. && high >= low && high.is_finite() && floor >= 0. && floor.is_finite() =>
        {
            u.iter()
                .map(|&v| {
                    let dt = (low.ln() + v * (high.ln() - low.ln())).exp().max(floor);
                    dt + (-(-dt).exp_m1()).ln()
                })
                .collect()
        }
        ("conv2d" | "maxpool2d", _, _, []) => spatial::spatial(op, dims, &a)?,
        ("rnn_tanh" | "rnn_relu" | "lstm" | "gru", _, _, []) => {
            return sequence::recurrent(op, dims, &a)
        }
        ("attention", _, _, []) => return sequence::attention(dims, &a),
        ("mamba" | "mamba2" | "mamba3", _, _, _) => return mamba::scan(op, dims, &a, opts),
        _ => return Err("invalid operator or arguments"),
    };
    Ok(vec![y])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_shapes_and_affine() {
        let args = [vec![1., 2., 3., 4.], vec![2., -1.], vec![3.]];
        assert_eq!(
            run("linear", &[2, 2, 1], &args, &[]).unwrap()[0],
            vec![3., 5.]
        );
        for n in [0, 1, usize::MAX] {
            assert!(run("linear", &[n, 2, 1], &args, &[]).is_err());
        }
        assert!(run("mamba3", &[0], &[], &[]).is_err());
    }
    #[test]
    fn step_sizes_round_trip() {
        let y = run("dt_init", &[], &[vec![0., 0.5, 1.]], &[0.001, 0.1, 1e-4]).unwrap();
        for (&v, t) in y[0].iter().zip([0.001, 0.01, 0.1]) {
            assert!((softplus(v) - t).abs() < 1e-14);
        }
    }

    #[test]
    fn trapezoid_keeps_previous_endpoint_and_rotates_readout() {
        // One head, two state components, dt = 1, lambda = 1/2, A = -1.
        // At t=2 the input vanishes. Both the old state and old KV contribute,
        // and the readout rotates by pi/3, giving exp(-1) before gating.
        let u = (1_f64 / 3.).atanh();
        let args = [
            vec![
                1., 2., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., u,
            ],
            vec![1_f64.exp_m1().ln()],
            vec![1., 0.],
            vec![1., 0.],
            vec![1.; 2],
            vec![1.; 2],
            vec![0.],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![0.],
            vec![0.; 2],
            vec![0.; 2],
            vec![0.],
        ];
        let out = run("mamba3", &[1, 2, 1, 2, 1, 1, 1, 1, 0], &args, &[1e-4]).unwrap();
        assert!((out[0][0] - silu(1.)).abs() < 1e-14);
        assert!((out[0][1] - silu(1.) * (-1_f64).exp()).abs() < 1e-14);
        assert!((out[2][0] - 2. * (-1_f64).exp()).abs() < 1e-14);
    }
}
