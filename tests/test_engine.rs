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
fn graph_add_sums_data() {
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
