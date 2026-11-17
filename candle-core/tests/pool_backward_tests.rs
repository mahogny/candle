//! CPU analytic and finite-difference VJPs for existing non-overlapping pooling.
use candle_core::{Device, Result, Tensor, Var};

fn reference(
    data: &[f64],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    k: (usize, usize),
    max: bool,
    upstream: &[f64],
) -> Vec<f64> {
    let oh = h / k.0;
    let ow = w / k.1;
    let mut result = vec![0.; data.len()];
    for b in 0..n * c {
        for y in 0..oh {
            for x in 0..ow {
                let ids: Vec<_> = (0..k.0)
                    .flat_map(|dy| {
                        (0..k.1).map(move |dx| (b * h + y * k.0 + dy) * w + x * k.1 + dx)
                    })
                    .collect();
                let m = ids
                    .iter()
                    .map(|i| data[*i])
                    .fold(f64::NEG_INFINITY, f64::max);
                let selected: Vec<_> = ids.into_iter().filter(|i| !max || data[*i] == m).collect();
                for i in &selected {
                    result[*i] += upstream[(b * oh + y) * ow + x] / selected.len() as f64;
                }
            }
        }
    }
    result
}
fn check(
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    k: (usize, usize),
    max: bool,
    ties: bool,
) -> Result<()> {
    let data: Vec<f64> = (0..n * c * h * w)
        .map(|i| if ties { (i % 3) as f64 } else { i as f64 / 3. })
        .collect();
    let input = Var::from_tensor(&Tensor::from_vec(data.clone(), (n, c, h, w), &Device::Cpu)?)?;
    let pooled = if max {
        input.as_tensor().max_pool2d(k)?
    } else {
        input.as_tensor().avg_pool2d(k)?
    };
    let count = n * c * (h / k.0) * (w / k.1);
    let upstream: Vec<_> = (0..count).map(|i| (i % 5) as f64 - 1.5).collect();
    let weight = Tensor::from_vec(upstream.clone(), pooled.shape(), &Device::Cpu)?;
    let grads = (&pooled * &weight)?.sum_all()?.backward()?;
    let actual = grads
        .get(input.as_tensor())
        .unwrap()
        .flatten_all()?
        .to_vec1::<f64>()?;
    let expected = reference(&data, n, c, h, w, k, max, &upstream);
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }
    Ok(())
}
#[test]
fn max_pool_unique_and_ties_conserve_gradient() -> Result<()> {
    for values in [vec![1f32, 2., 3., 4.], vec![4f32; 4], vec![1., 4., 4., 2.]] {
        let input = Var::from_tensor(&Tensor::from_vec(
            values.clone(),
            (1, 1, 2, 2),
            &Device::Cpu,
        )?)?;
        let grads = input.as_tensor().max_pool2d(2)?.sum_all()?.backward()?;
        let g = grads
            .get(input.as_tensor())
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!((g.iter().sum::<f32>() - 1.).abs() < 1e-6);
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ties = values.iter().filter(|v| **v == max).count();
        for (v, g) in values.iter().zip(g) {
            assert_eq!(g, if *v == max { 1. / ties as f32 } else { 0. });
        }
    }
    Ok(())
}
#[test]
fn rectangular_multiple_windows_and_batches() -> Result<()> {
    for max in [false, true] {
        check(2, 2, 4, 6, (2, 3), max, false)?;
        check(2, 2, 4, 6, (2, 3), max, true)?;
    }
    Ok(())
}
#[test]
fn nondivisible_edges_are_zero_for_both_pool_vjps() -> Result<()> {
    for max in [false, true] {
        check(1, 2, 5, 7, (2, 3), max, false)?;
        check(1, 2, 5, 7, (2, 3), max, true)?;
    }
    Ok(())
}
#[test]
fn noncontiguous_view_vjp() -> Result<()> {
    let h = 5;
    let w = 7;
    let data: Vec<_> = (0..h * w).map(|i| i as f64).collect();
    let base = Var::from_tensor(&Tensor::from_vec(data, (1, 1, w, h), &Device::Cpu)?)?;
    let view = base.as_tensor().transpose(2, 3)?;
    assert!(!view.is_contiguous());
    let values = view.flatten_all()?.to_vec1::<f64>()?;
    for max in [false, true] {
        let pooled = if max {
            view.max_pool2d((2, 3))?
        } else {
            view.avg_pool2d((2, 3))?
        };
        let upstream = vec![1.; 4];
        let grads = pooled.sum_all()?.backward()?;
        let expected = reference(&values, 1, 1, h, w, (2, 3), max, &upstream);
        let actual = grads
            .get(base.as_tensor())
            .unwrap()
            .transpose(2, 3)?
            .flatten_all()?
            .to_vec1::<f64>()?;
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-12);
        }
    }
    Ok(())
}
#[test]
fn unique_max_and_average_match_central_finite_difference() -> Result<()> {
    let h = 5;
    let w = 7;
    let data: Vec<_> = (0..h * w).map(|i| i as f64 / 3.).collect();
    let upstream = vec![0.7, -1.2, 2.3, 0.4];
    for max in [false, true] {
        let expected = reference(&data, 1, 1, h, w, (2, 3), max, &upstream);
        let objective = |data: Vec<f64>| -> Result<f64> {
            let t = Tensor::from_vec(data, (1, 1, h, w), &Device::Cpu)?;
            let p = if max {
                t.max_pool2d((2, 3))?
            } else {
                t.avg_pool2d((2, 3))?
            };
            (p * Tensor::from_vec(upstream.clone(), (1, 1, 2, 2), &Device::Cpu)?)?
                .sum_all()?
                .to_scalar::<f64>()
        };
        for i in 0..data.len() {
            let mut plus = data.clone();
            let mut minus = data.clone();
            plus[i] += 1e-5;
            minus[i] -= 1e-5;
            let fd = (objective(plus)? - objective(minus)?) / 2e-5;
            assert!(
                (fd - expected[i]).abs() < 1e-9,
                "fd {fd} != {} at {i}",
                expected[i]
            );
        }
    }
    Ok(())
}
#[test]
fn overlapping_stride_remains_explicitly_unsupported() -> Result<()> {
    let input = Var::from_tensor(&Tensor::ones(
        (1, 1, 5, 7),
        candle_core::DType::F32,
        &Device::Cpu,
    )?)?;
    assert!(input
        .as_tensor()
        .max_pool2d_with_stride((2, 2), (1, 1))?
        .sum_all()?
        .backward()
        .is_err());
    assert!(input
        .as_tensor()
        .avg_pool2d_with_stride((2, 2), (1, 1))?
        .sum_all()?
        .backward()
        .is_err());
    Ok(())
}
