use super::{check, get, optional, size, Result};

fn extent(n: usize, k: usize, s: usize, p: usize, d: usize) -> Result<usize> {
    let eff = (k - 1)
        .checked_mul(d)
        .and_then(|a| a.checked_add(1))
        .ok_or("kernel overflow")?;
    let padded = n.checked_add(2 * p).ok_or("padding overflow")?;
    if padded < eff {
        return Err("kernel exceeds padded input");
    }
    Ok((padded - eff) / s + 1)
}

// NCHW cross-correlation and max pooling share the same dilated window traversal.
pub(super) fn spatial(op: &str, dims: &[usize], a: &[&[f64]]) -> Result<Vec<f64>> {
    let &[batch, c, h, w, out, kh, kw, sh, sw, ph, pw, dh, dw, groups] = dims else {
        return Err("bad spatial dimensions");
    };
    let &[x, weight, bias] = a else {
        return Err("bad convolution arguments");
    };
    check(x, &[batch, c, h, w])?;
    size(&[kh, kw])?;
    if [sh, sw, dh, dw, groups, out].contains(&0) || c % groups != 0 || out % groups != 0 {
        return Err("invalid stride, dilation or groups");
    }
    let pool = op == "maxpool2d";
    let cin = c / groups;
    if pool {
        if groups != c || out != c || ph > kh / 2 || pw > kw / 2 {
            return Err("invalid pooling parameters");
        }
    } else {
        check(weight, &[out, cin, kh, kw])?;
        optional(bias, out)?;
    }
    let oh = extent(h, kh, sh, ph, dh)?;
    let ow = extent(w, kw, sw, pw, dw)?;
    let mut y = Vec::with_capacity(size(&[batch, out, oh, ow])?);
    for n in 0..batch {
        for oc in 0..out {
            let base = oc / (out / groups) * cin;
            for i in 0..oh {
                for j in 0..ow {
                    let mut v = if pool {
                        f64::NEG_INFINITY
                    } else {
                        get(bias, oc, 0.)
                    };
                    for ic in 0..cin {
                        for u in 0..kh {
                            let r = (i * sh + u * dh).wrapping_sub(ph);
                            if r >= h {
                                continue;
                            }
                            for t in 0..kw {
                                let col = (j * sw + t * dw).wrapping_sub(pw);
                                if col >= w {
                                    continue;
                                }
                                let s = x[((n * c + base + ic) * h + r) * w + col];
                                if pool {
                                    v = if s.is_nan() {
                                        s
                                    } else if v.is_nan() {
                                        v
                                    } else {
                                        v.max(s)
                                    }
                                } else {
                                    v += s * weight[((oc * cin + ic) * kh + u) * kw + t]
                                }
                            }
                        }
                    }
                    y.push(v);
                }
            }
        }
    }
    Ok(y)
}
