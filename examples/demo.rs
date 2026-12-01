use micrograd_rust::engine::Graph;
use micrograd_rust::nn::{MLP, Module};
use rand::RngExt;

fn make_moons(n: usize, noise: f64) -> (Vec<[f64; 2]>, Vec<f64>) {
    let mut rng = rand::rng();
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let outer = i < n / 2;
        let t = std::f64::consts::PI * (i % (n / 2)) as f64 / (n / 2) as f64;
        let (mut x, mut y) = if outer {
            (t.cos(), t.sin())
        } else {
            (1.0 - t.cos(), 1.0 - t.sin() - 0.5)
        };
        x += rng.random_range(-noise..noise);
        y += rng.random_range(-noise..noise);
        xs.push([x, y]);
        ys.push(if outer { -1.0 } else { 1.0 });
    }
    (xs, ys)
}

fn main() {
    let (xs, ys) = make_moons(100, 0.1);
    let mut g = Graph::new();
    let model = MLP::new(&mut g, 2, &[16, 16, 1]);

    println!("params: {}", model.parameters().len());

    for k in 0..100 {
        // forward
        let mut y_hats: Vec<usize> = Vec::with_capacity(ys.len());
        for xrow in &xs {
            let x0 = g.new_value(xrow[0]);
            let x1 = g.new_value(xrow[1]);
            let y_hat = model.forward(&mut g, &[x0, x1])[0];
            y_hats.push(y_hat);
        }

        let one = g.new_value(1.0);
        let mut loss = g.new_value(0.0);
        let mut correct = 0;
        for (yi, &s) in ys.iter().zip(y_hats.iter()) {
            let ynode = g.new_value(*yi);
            let neg_ys = g.mul(ynode, s);
            let neg_ys = g.neg(neg_ys);
            let m = g.add(one, neg_ys);
            let l = g.relu(m);
            loss = g.add(loss, l);
            if (g.data(s) > 0.0) == (*yi > 0.0) {
                correct += 1;
            }
        }

        let n = g.new_value(xs.len() as f64);
        let inv = g.div(one, n);
        let data_loss = g.mul(loss, inv);
        let alpha = g.new_value(1e-4);
        let mut reg = g.new_value(0.0);
        for &p in &model.parameters() {
            let pp = g.mul(p, p);
            reg = g.add(reg, pp);
        }
        let reg_loss = g.mul(alpha, reg);
        let total = g.add(data_loss, reg_loss);

        // backward
        model.zero_grad(&mut g);
        g.backward(total);

        // update (sgd)
        let lr = 1.0 - 0.9 * k as f64 / 100.0;
        for &p in &model.parameters() {
            let grad = g.grad(p);
            g.nodes[p].data -= lr * grad;
        }

        if k % 10 == 0 {
            println!(
                "step {k} loss {:.4} acc {}/{}",
                g.data(total),
                correct,
                xs.len()
            );
        }
    }

    // visualize decision boundary -> decision.png (plotters, like demo.ipynb cell 8)
    let h = 0.25;
    let (mut x_min, mut x_max, mut y_min, mut y_max) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for xrow in &xs {
        x_min = x_min.min(xrow[0]);
        x_max = x_max.max(xrow[0]);
        y_min = y_min.min(xrow[1]);
        y_max = y_max.max(xrow[1]);
    }
    x_min -= 1.0;
    x_max += 1.0;
    y_min -= 1.0;
    y_max += 1.0;

    use plotters::prelude::*;
    let root = BitMapBackend::new("decision.png", (640, 640)).into_drawing_area();
    root.fill(&WHITE).unwrap();
    let mut chart = ChartBuilder::on(&root)
        .caption("moons decision boundary", ("sans-serif", 20))
        .build_cartesian_2d(x_min..x_max, y_min..y_max)
        .unwrap();
    chart.configure_mesh().draw().unwrap();

    let nx = ((x_max - x_min) / h).ceil() as usize;
    let ny = ((y_max - y_min) / h).ceil() as usize;
    for ix in 0..nx {
        for iy in 0..ny {
            let gx = x_min + (ix as f64 + 0.5) * h;
            let gy = y_min + (iy as f64 + 0.5) * h;
            let x0 = g.new_value(gx);
            let x1 = g.new_value(gy);
            let out = model.forward(&mut g, &[x0, x1])[0];
            let col = if g.data(out) > 0.0 {
                BLUE.mix(0.2).filled()
            } else {
                RED.mix(0.2).filled()
            };
            chart
                .draw_series(std::iter::once(Rectangle::new(
                    [
                        (x_min + ix as f64 * h, y_min + iy as f64 * h),
                        (x_min + (ix + 1) as f64 * h, y_min + (iy + 1) as f64 * h),
                    ],
                    col,
                )))
                .unwrap();
        }
    }
    for (xrow, yi) in xs.iter().zip(ys.iter()) {
        let col = if *yi > 0.0 {
            BLUE.filled()
        } else {
            RED.filled()
        };
        chart
            .draw_series(std::iter::once(Circle::new((xrow[0], xrow[1]), 5, col)))
            .unwrap();
    }
    root.present().unwrap();
    println!("wrote decision.png");
}
