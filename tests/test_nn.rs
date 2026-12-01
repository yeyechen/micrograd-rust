use micrograd_rust::engine::Graph;
use micrograd_rust::nn::Neuron;

#[test]
fn neuron_forward_linear() {
    let mut g = Graph::new();
    let x0 = g.new_value(3.0);
    let x1 = g.new_value(4.0);
    let n = Neuron::new(&mut g, 2, false);
    g.nodes[n.w[0]].data = 1.0;
    g.nodes[n.w[1]].data = 2.0;
    let y = n.forward(&mut g, &[x0, x1]);
    assert_eq!(g.data(y), 11.0);
}

#[test]
fn neuron_forward_relu() {
    let mut g = Graph::new();
    let x0 = g.new_value(3.0);
    let x1 = g.new_value(4.0);
    let n = Neuron::new(&mut g, 2, true);
    g.nodes[n.w[0]].data = 1.0;
    g.nodes[n.w[1]].data = 2.0;
    let y = n.forward(&mut g, &[x0, x1]);
    assert_eq!(g.data(y), 11.0);

    let mut g = Graph::new();
    let x0 = g.new_value(3.0);
    let x1 = g.new_value(4.0);
    let n = Neuron::new(&mut g, 2, true);
    g.nodes[n.w[0]].data = -1.0;
    g.nodes[n.w[1]].data = -2.0;
    let y = n.forward(&mut g, &[x0, x1]);
    assert_eq!(g.data(y), 0.0);
}
