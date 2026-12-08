//! Disjoint mutations, scored jointly using isolated forward responses.
//! A base-3 digit keeps a block or takes one of its two legal alternatives.
//! The optimizer receives scalar losses and model responses, never targets.
use crate::{kernels::Rng, Result};
mod rays;

pub const MAX_BLOCKS: usize = 8;

#[derive(Clone, Copy, Debug)]
pub enum Rule {
    /// Ignore all responses and assume isolated loss changes add.
    Additive,
    /// Predict mean squared error from raw model responses.
    Mse,
    /// Predict mean cross entropy from unnormalized, class-last logits.
    CrossEntropy(usize),
}

#[derive(Debug, Clone)]
pub struct Batch {
    blocks: usize,
    probes: Vec<Vec<f64>>,
    positions: Vec<Vec<usize>>,
    rays: Option<rays::Layout>,
}

#[derive(Debug, Clone, Copy)]
pub struct Choice {
    pub code: usize,
    pub prediction: f64,
    pub drift_squared: f64,
    pub changed_blocks: usize,
}

fn finite(x: &[f64]) -> bool {
    x.iter().all(|a| a.is_finite())
}

/// Map each tensor to a fixed symmetric lattice. Per-tensor scales stay
/// fixed during optimization. A zero tensor uses a range of [-1, 1].
pub fn grid(weights: &[f64], sizes: &[usize], levels: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if !(1..=32767).contains(&levels)
        || sizes.is_empty()
        || sizes.contains(&0)
        || sizes.iter().try_fold(0usize, |x, &s| x.checked_add(s)) != Some(weights.len())
        || !finite(weights)
    {
        return Err("invalid grid, tensor lengths or weights");
    }
    let mut projected = Vec::with_capacity(weights.len());
    let mut scales = Vec::with_capacity(weights.len());
    let mut rest = weights;
    for &n in sizes {
        let (w, tail) = rest.split_at(n);
        rest = tail;
        let max = w.iter().map(|v| v.abs()).fold(0., f64::max);
        let scale = if max == 0. { 1. } else { max } / levels as f64;
        if !scale.is_normal() {
            return Err("unrepresentable grid scale");
        }
        for &x in w {
            projected.push((x / scale).round() * scale);
            scales.push(scale);
        }
    }
    if !finite(&projected) {
        return Err("grid overflow");
    }
    Ok((projected, scales))
}

impl Batch {
    /// levels=0 selects mirrored real steps. In a bounded lattice the two
    /// closest alternatives are used. Both point inward at a boundary.
    pub fn new(
        parent: &[f64],
        scales: &[f64],
        levels: usize,
        blocks: usize,
        edits: usize,
        radius: f64,
        seed: u64,
    ) -> Result<Self> {
        let n = parent.len();
        if !(1..=MAX_BLOCKS).contains(&blocks)
            || edits == 0
            || edits > n / blocks
            || !finite(parent)
            || levels > 32767
            || !radius.is_finite()
            || radius <= 0.
        {
            return Err("invalid weights, radius, blocks or edits per block");
        }
        let mut base = parent.to_vec();
        if levels == 0 {
            if !scales.is_empty() {
                return Err("unexpected scales for real parameters");
            }
        } else {
            if scales.len() != n {
                return Err("expected one scale per coordinate");
            }
            for (x, &s) in base.iter_mut().zip(scales) {
                let code = (*x / s).round();
                if !s.is_normal()
                    || s <= 0.
                    || code.abs() > levels as f64
                    || (*x / s - code).abs() > 1e-7 * code.abs().max(1.)
                {
                    return Err("weight is off its integer grid");
                }
                *x = code * s;
            }
        }
        let mut rng = Rng(seed);
        let mut positions = Vec::with_capacity(blocks);
        let mut probes = vec![base.clone()];
        let mut indices = (0..n).collect::<Vec<_>>();
        for group in 0..blocks {
            let mut plus = base.clone();
            let mut minus = base.clone();
            let start = group * edits;
            for i in start..start + edits {
                indices.swap(i, i + rng.pick(n - i));
                let j = indices[i];
                let x = base[j];
                let (a, b) = if levels == 0 {
                    let delta = radius * (2. * rng.unit() - 1.);
                    (x + delta, x - delta)
                } else {
                    let scale = scales[j];
                    let c = (x / scale).round() as i32;
                    let (a, b) = if c == levels as i32 {
                        (c - 1, c - 2)
                    } else if c == -(levels as i32) {
                        (c + 1, c + 2)
                    } else {
                        (c - 1, c + 1)
                    };
                    let pair = (a as f64 * scale, b as f64 * scale);
                    if rng.pick(2) == 0 {
                        pair
                    } else {
                        (pair.1, pair.0)
                    }
                };
                if a == x || b == x || !a.is_finite() || !b.is_finite() {
                    return Err("unrepresentable proposal");
                }
                plus[j] = a;
                minus[j] = b;
            }
            positions.push(indices[start..start + edits].to_vec());
            probes.extend([plus, minus]);
        }
        Ok(Self {
            blocks,
            probes,
            positions,
            rays: None,
        })
    }
    pub fn probes(&self) -> &[Vec<f64>] {
        &self.probes
    }

    pub fn merge(&self, mut code: usize) -> Result<Vec<f64>> {
        if let Some(layout) = &self.rays {
            return layout.merge(self, code);
        }
        if code >= 3usize.pow(self.blocks as u32) {
            return Err("invalid merge code");
        }
        let mut result = self.probes[0].clone();
        for (block, idx) in self.positions.iter().enumerate() {
            let pick = code % 3;
            if pick != 0 {
                for &i in idx {
                    result[i] = self.probes[2 * block + pick][i]
                }
            }
            code /= 3;
        }
        Ok(result)
    }

    /// First slot minimizes predicted loss. If a trace is supplied, the
    /// second minimizes loss within the largest single-probe drift budget.
    /// If no remaining merge fits, use the one with the least excess.
    pub fn select(
        &self,
        losses: &[f64],
        outputs: &[Vec<f64>],
        traces: &[Vec<f64>],
        rule: Rule,
    ) -> Result<[Choice; 2]> {
        if self.blocks < 2 || losses.len() != self.probes.len() || !finite(losses) {
            return Err("need two or more blocks and one finite loss per probe");
        }
        if let Some(layout) = &self.rays {
            return layout.select(losses, outputs, traces, rule);
        }
        let mut model = Response::new(losses, outputs, rule)?;
        let gram = if traces.is_empty() {
            None
        } else {
            Some(Gram::new(traces, losses.len())?)
        };
        let mut choices = Vec::with_capacity(3usize.pow(self.blocks as u32));
        let mut selected = Vec::with_capacity(self.blocks);
        for code in 1..3usize.pow(self.blocks as u32) {
            selected.clear();
            let mut x = code;
            for group in 0..self.blocks {
                let digit = x % 3;
                if digit != 0 {
                    selected.push(2 * group + digit - 1)
                }
                x /= 3;
            }
            if selected.len() < 2 {
                continue;
            }
            let prediction = model.predict(&selected);
            let drift_squared = gram.as_ref().map_or(0., |g| g.norm2(&selected));
            if !prediction.is_finite() || !drift_squared.is_finite() {
                return Err("nonfinite behavior prediction");
            }
            choices.push(Choice {
                code,
                prediction,
                drift_squared,
                changed_blocks: selected.len(),
            });
        }
        let first = *choices
            .iter()
            .min_by(|a, b| a.prediction.total_cmp(&b.prediction))
            .unwrap();
        let bound = gram.map_or(0., |g| g.bound);
        let excess = |v: &Choice| (v.drift_squared - bound).max(0.);
        let second = *choices
            .iter()
            .filter(|v| v.code != first.code)
            .min_by(|a, b| {
                excess(a)
                    .total_cmp(&excess(b))
                    .then_with(|| a.prediction.total_cmp(&b.prediction))
            })
            .unwrap();
        Ok([first, second])
    }
}

fn validate(v: &[Vec<f64>], count: usize) -> Result<usize> {
    if v.len() != count
        || v.is_empty()
        || v[0].is_empty()
        || v.iter().any(|x| x.len() != v[0].len() || !finite(x))
    {
        return Err("responses must be finite, nonempty and equally sized");
    }
    Ok(v[0].len())
}

struct Gram {
    matrix: Vec<Vec<f64>>,
    bound: f64,
}
impl Gram {
    fn new(v: &[Vec<f64>], count: usize) -> Result<Self> {
        let n = validate(v, count)?;
        let changes = v[1..]
            .iter()
            .map(|x| x.iter().zip(&v[0]).map(|(x, y)| x - y).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut matrix = vec![vec![0.; count - 1]; count - 1];
        let mut bound = 0_f64;
        for (i, x) in changes.iter().enumerate() {
            for (j, y) in changes[..=i].iter().enumerate() {
                let s = x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>() / n as f64;
                if !s.is_finite() {
                    return Err("trace Gram matrix overflow");
                }
                matrix[i][j] = s;
                matrix[j][i] = s;
            }
            bound = bound.max(matrix[i][i]);
        }
        Ok(Self { matrix, bound })
    }
    fn norm2(&self, selected: &[usize]) -> f64 {
        let mut total = 0.;
        for &i in selected {
            for &j in selected {
                total += self.matrix[i][j]
            }
        }
        total.max(0.)
    }
}

// For CE, write loss as mean logsumexp minus an unknown linear form.
// The isolated losses identify that form on the measured secants.
// For MSE only the off-diagonal terms of the squared norm are missing.
enum Response<'a> {
    Additive(&'a [f64]),
    Mse(&'a [f64], Gram),
    Ce {
        offset: f64,
        corrections: Vec<f64>,
        base: Vec<f64>,
        deltas: Vec<Vec<f64>>,
        sum: Vec<f64>,
        classes: usize,
    },
}
fn partition(x: &[f64], c: usize) -> f64 {
    let mut total = 0.;
    for row in x.chunks_exact(c) {
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        total += m + row.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
    }
    total / (x.len() / c) as f64
}
impl<'a> Response<'a> {
    fn new(losses: &'a [f64], outputs: &[Vec<f64>], rule: Rule) -> Result<Self> {
        match rule {
            Rule::Additive => Ok(Self::Additive(losses)),
            Rule::Mse => Ok(Self::Mse(losses, Gram::new(outputs, losses.len())?)),
            Rule::CrossEntropy(c) => {
                let n = validate(outputs, losses.len())?;
                if c < 2 || n % c != 0 {
                    return Err("class-last logits required");
                }
                // Shift each row independently to avoid carrying large shared offsets.
                let center = |out: &[f64]| {
                    out.chunks_exact(c)
                        .flat_map(|row| row.iter().map(move |x| x - row[0]))
                        .collect::<Vec<_>>()
                };
                let base = center(&outputs[0]);
                let offset = losses[0] - partition(&base, c);
                let mut deltas = Vec::new();
                let mut corrections = Vec::new();
                for (x, &loss) in outputs[1..].iter().zip(&losses[1..]) {
                    let mut y = center(x);
                    corrections.push(loss - partition(&y, c) - offset);
                    for (u, b) in y.iter_mut().zip(&base) {
                        *u -= b
                    }
                    deltas.push(y);
                }
                Ok(Self::Ce {
                    offset,
                    corrections,
                    base,
                    deltas,
                    sum: vec![0.; n],
                    classes: c,
                })
            }
        }
    }
    fn predict(&mut self, selected: &[usize]) -> f64 {
        match self {
            Self::Ce {
                offset,
                corrections,
                base,
                deltas,
                sum,
                classes,
            } => {
                sum.copy_from_slice(base);
                let mut v = *offset;
                for &i in selected {
                    v += corrections[i];
                    for (x, d) in sum.iter_mut().zip(&deltas[i]) {
                        *x += d
                    }
                }
                v + partition(sum, *classes)
            }
            Self::Mse(losses, _) | Self::Additive(losses) => {
                let mut v = losses[0]
                    + selected
                        .iter()
                        .map(|i| losses[i + 1] - losses[0])
                        .sum::<f64>();
                if let Self::Mse(_, g) = self {
                    for (k, &i) in selected.iter().enumerate() {
                        for &j in &selected[..k] {
                            v += 2. * g.matrix[i][j]
                        }
                    }
                }
                v
            }
        }
    }
}

/// Choose only after the two composite models have actually been scored.
/// A tie keeps the earliest candidate, starting with the parent.
pub fn best(losses: &[f64]) -> Result<usize> {
    if losses.is_empty() || !finite(losses) {
        return Err("expected finite losses");
    }
    Ok((1..losses.len()).fold(0, |a, b| if losses[b] < losses[a] { b } else { a }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn affine(w: &[f64]) -> Vec<f64> {
        (0..12)
            .map(|i| {
                0.13 * i as f64
                    + w.iter()
                        .enumerate()
                        .map(|(j, x)| x * ((i * 7 + j * 3 + i * j) % 17) as f64 / 13.)
                        .sum::<f64>()
            })
            .collect()
    }
    fn loss(x: &[f64], rule: Rule) -> f64 {
        match rule {
            Rule::Mse => {
                x.iter()
                    .enumerate()
                    .map(|(i, v)| (v - 0.12 * i as f64).powi(2))
                    .sum::<f64>()
                    / x.len() as f64
            }
            Rule::CrossEntropy(c) => {
                x.chunks_exact(c)
                    .enumerate()
                    .map(|(i, row)| row.iter().map(|v| v.exp()).sum::<f64>().ln() - row[i % c])
                    .sum::<f64>()
                    / (x.len() / c) as f64
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn all_affine_scores_match_actual_forward() {
        for levels in [0, 1, 3] {
            let parent = (0..12)
                .map(|i| {
                    if i % 2 == 0 {
                        0.
                    } else if i % 4 == 1 {
                        1.
                    } else {
                        -1.
                    }
                })
                .collect::<Vec<f64>>();
            let (base, scales) = if levels == 0 {
                (parent, vec![])
            } else {
                grid(&parent, &[12], levels).unwrap()
            };
            for rays in [false, true] {
                let batch = if rays {
                    Batch::rays(&base, &scales, levels, 3, 2, 0.17, 21)
                } else {
                    Batch::new(&base, &scales, levels, 6, 2, 0.17, 21)
                }
                .unwrap();
                let y = batch.probes.iter().map(|w| affine(w)).collect::<Vec<_>>();
                for rule in [Rule::Mse, Rule::CrossEntropy(3)] {
                    let observed = y.iter().map(|x| loss(x, rule)).collect::<Vec<_>>();
                    let (values, outputs) = if let Some(layout) = &batch.rays {
                        layout.observations(&observed, &y, rule).unwrap()
                    } else {
                        (observed.clone(), y.clone())
                    };
                    let mut model = Response::new(&values, &outputs, rule).unwrap();
                    let mut maxerr = 0_f64;
                    let mut minimum = f64::INFINITY;
                    for code in 0..729 {
                        let w = batch.merge(code).unwrap();
                        if levels > 0 {
                            assert!(w
                                .iter()
                                .all(|&x| x.abs() <= 1. && (x * levels as f64).fract() == 0.));
                        }
                        let selected = (0..6)
                            .filter_map(|g| {
                                let digit = code / 3usize.pow(g) % 3;
                                (digit != 0).then(|| 2 * g as usize + digit - 1)
                            })
                            .collect::<Vec<_>>();
                        let actual = loss(&affine(&w), rule);
                        if selected.len() >= 2 {
                            minimum = minimum.min(actual)
                        }
                        maxerr = maxerr.max((actual - model.predict(&selected)).abs());
                    }
                    println!(
                        "levels={levels} one_sided={rays} {rule:?} n=729 max_error={maxerr:.3e}"
                    );
                    assert!(maxerr < 1e-11);
                    let choices = batch.select(&observed, &y, &[], rule).unwrap();
                    assert_ne!(choices[0].code, choices[1].code);
                    if !rays {
                        assert!((choices[0].prediction - minimum).abs() < 1e-11)
                    }
                }
            }
        }
    }

    #[test]
    fn cancellation_changes_a_merge_without_changing_single_losses() {
        let b = Batch::new(&[0.; 4], &[], 0, 2, 1, 0.1, 101).unwrap();
        let l = [10., 5., 6., 5., 7.];
        let raw = b.select(&l, &[], &[], Rule::Additive).unwrap();
        let constrained = b
            .select(
                &l,
                &[],
                &[vec![0.], vec![1.], vec![1.], vec![1.], vec![-1.]],
                Rule::Additive,
            )
            .unwrap();
        assert_eq!(raw[0].code, constrained[0].code);
        assert_ne!(raw[1].code, constrained[1].code);
        assert_eq!(constrained[1].drift_squared, 0.);
    }

    #[test]
    fn zero_loss_change_can_hide_a_perfect_joint_solution() {
        // Both isolated moves worsen or preserve MSE. Taken together they
        // cancel opposite errors and remove the original residual.
        let b = Batch::new(&[0.; 4], &[], 0, 2, 1, 0.1, 0).unwrap();
        let y = vec![
            vec![1., 0.],
            vec![0.5, 2.],
            vec![1., 1.],
            vec![0.5, -2.],
            vec![1., 1.],
        ];
        let losses = y
            .iter()
            .map(|x| x.iter().map(|z| z * z).sum::<f64>() / 2.)
            .collect::<Vec<_>>();
        let choice = b.select(&losses, &y, &[], Rule::Mse).unwrap()[0];
        assert_eq!(choice.code, 4);
        assert!(choice.prediction.abs() < 1e-14);
        assert_ne!(
            choice.code,
            b.select(&losses, &[], &[], Rule::Additive).unwrap()[0].code
        );
    }

    #[test]
    fn validate_inputs_and_stable_ties() {
        assert_eq!(best(&[1., 1., 1.]).unwrap(), 0);
        assert!(best(&[0., f64::NAN]).is_err());
        assert!(grid(&[0.; 2], &[3], 1).is_err());
        assert!(Batch::new(&[0.1; 4], &[1.; 4], 1, 2, 1, 0.1, 0).is_err());
        assert!(Batch::rays(&[0.; 5], &[], 0, 3, 1, 0.1, 0).is_err());
        let b = Batch::new(&[0.; 5], &[], 0, 2, 1, 0.1, 0).unwrap();
        assert!(b.merge(9).is_err());
        assert!(b.select(&[0.; 5], &[], &[], Rule::Mse).is_err());
        assert!(b
            .select(&[0.; 5], &vec![vec![0.; 4]; 5], &[], Rule::CrossEntropy(3))
            .is_err());
        assert!(b
            .select(&[0.; 5], &[], &[vec![1.]], Rule::Additive)
            .is_err());
    }
}
