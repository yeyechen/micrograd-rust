use micrograd_rust::engine::*;

#[test]
fn value_new() {
    let v = Value::new(2.0);
    assert_eq!(v.data, 2.0);
    assert_eq!(v.grad, 0.0);
    assert!(v.prev.is_empty());
    assert_eq!(v.op, Op::None);
}

#[test]
fn graph_new_value() {
    let mut g = Graph::new();
    let a = g.new_value(1.0);
    let b = g.new_value(2.0);

    // handles are positions
    assert_eq!(a, 0);
    assert_eq!(b, 1);
}

#[test]
fn graph_add() {
    let mut g = Graph::new();
    let a = g.new_value(1.0);
    let b = g.new_value(2.0);
    let c = g.add(a, b);

    assert_eq!(g.data(c), 3.0);
    assert_eq!(g.grad(c), 0.0);
    assert_eq!(g.prev(c), vec![a, b]);
    assert_eq!(g.op(c), Op::Add);
    assert_eq!(c, 2);
}

#[test]
fn graph_mul() {
    let mut g = Graph::new();
    let a = g.new_value(2.0);
    let b = g.new_value(3.0);
    let c = g.mul(a, b);

    assert_eq!(g.data(c), 6.0);
    assert_eq!(g.grad(c), 0.0);
    assert_eq!(g.prev(c), vec![a, b]);
    assert_eq!(g.op(c), Op::Mul);
    assert_eq!(c, 2);
}

#[test]
fn graph_pow() {
    let mut g = Graph::new();
    let a = g.new_value(2.0);
    let b = g.pow(a, 3.0);

    assert_eq!(g.data(b), 8.0);
    assert_eq!(g.grad(b), 0.0);
    assert_eq!(g.prev(b), vec![a]);
    assert_eq!(g.op(b), Op::Pow(3.0));
    assert_eq!(b, 1);
}

#[test]
fn graph_relu() {
    let mut g = Graph::new();
    let a = g.new_value(2.0);
    let b = g.relu(a);

    assert_eq!(g.data(b), 2.0);
    assert_eq!(g.grad(b), 0.0);
    assert_eq!(g.prev(b), vec![a]);
    assert_eq!(g.op(b), Op::ReLU);
    assert_eq!(b, 1);

    let a = g.new_value(-2.0);
    let b = g.relu(a);

    assert_eq!(g.data(b), 0.0);
}

#[test]
fn graph_add_backward() {
    let mut g = Graph::new();
    let a = g.new_value(1.0);
    let b = g.new_value(2.0);
    let c = g.add(a, b);

    g.backward(c);
    assert_eq!(g.grad(a), 1.0);
    assert_eq!(g.grad(b), 1.0);
    assert_eq!(g.grad(c), 1.0);
    assert_eq!(g.data(c), 3.0);
    assert_eq!(g.prev(c), vec![a, b]);
    assert_eq!(g.op(c), Op::Add);
    assert_eq!(c, 2);
}

#[test]
fn graph_mul_backward() {
    let mut g = Graph::new();
    let a = g.new_value(2.0);
    let b = g.new_value(3.0);
    let c = g.mul(a, b);

    g.backward(c);
    assert_eq!(g.grad(a), 3.0);
    assert_eq!(g.grad(b), 2.0);
    assert_eq!(g.grad(c), 1.0);
    assert_eq!(g.data(c), 6.0);
    assert_eq!(g.prev(c), vec![a, b]);
    assert_eq!(g.op(c), Op::Mul);
    assert_eq!(c, 2);
}

#[test]
fn graph_pow_backward() {
    let mut g = Graph::new();
    let a = g.new_value(2.0);
    let b = g.pow(a, 3.0);

    g.backward(b);
    assert_eq!(g.grad(a), 12.0);
    assert_eq!(g.data(b), 8.0);
    assert_eq!(g.grad(b), 1.0);
    assert_eq!(g.prev(b), vec![a]);
    assert_eq!(g.op(b), Op::Pow(3.0));
    assert_eq!(b, 1);
}

#[test]
fn graph_relu_backward() {
    let mut g = Graph::new();
    let a = g.new_value(2.0);
    let b = g.relu(a);

    g.backward(b);
    assert_eq!(g.grad(a), 1.0);
    assert_eq!(g.grad(b), 1.0);
    assert_eq!(g.data(b), 2.0);
    assert_eq!(g.prev(b), vec![a]);
    assert_eq!(g.op(b), Op::ReLU);
    assert_eq!(b, 1);

    let a = g.new_value(-2.0);
    let b = g.relu(a);

    g.backward(b);
    assert_eq!(g.grad(a), 0.0);
    assert_eq!(g.grad(b), 1.0);
    assert_eq!(g.data(b), 0.0);
}

#[test]
fn graph_backward_topology() {
    let mut g = Graph::new();
    let a = g.new_value(1.0);
    let b = g.new_value(2.0);
    let c = g.new_value(3.0);
    let d = g.mul(a, b);
    let e = g.add(c, d);

    g.backward(e);

    // d = a * b
    // e =  c + d
    // dL/dc = dL/de * 1.0
    // dL/dd = dL/de * 1.0
    // dL/db = dL/dd * a = dL/de * a
    // dL/da = dL/dd * b = dL/de * b
    assert_eq!(g.grad(a), g.data(b));
    assert_eq!(g.grad(b), g.data(a));
    assert_eq!(g.grad(c), 1.0);
    assert_eq!(g.grad(d), 1.0);
}

#[test]
fn graph_backward_diamond() {
    let mut g = Graph::new();
    let a = g.new_value(1.0);
    let b = g.add(a, a);

    g.backward(b);

    assert_eq!(g.grad(b), 1.0);
    assert_eq!(g.grad(a), 2.0);
}

#[test]
fn graph_sanity_check() {
    let mut g = Graph::new();
    let x = g.new_value(-4.0);
    let two = g.new_value(2.0);
    // z = 2*x + 2 + x
    let t1 = g.mul(two, x);
    let t2 = g.add(t1, two);
    let z = g.add(t2, x);
    // q = relu(z) + z*x
    let zr = g.relu(z);
    let t3 = g.mul(z, x);
    let q = g.add(zr, t3);
    // h = relu(z*z)
    let t4 = g.mul(z, z);
    let h = g.relu(t4);
    // y = h + q + q*x
    let t5 = g.add(h, q);
    let t6 = g.mul(q, x);
    let y = g.add(t5, t6);

    g.backward(y);
    assert_eq!(g.data(y), -20.0);
    assert_eq!(g.grad(x), 46.0);
}
