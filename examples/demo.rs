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
}
