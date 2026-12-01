use micrograd_rust::engine::Graph;
use micrograd_rust::nn::{Layer, Module, Neuron, MLP};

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

#[test]
fn layer_forward() {
    let mut g = Graph::new();
    let x0 = g.new_value(1.0);
    let x1 = g.new_value(2.0);
    let layer = Layer::new(&mut g, 2, 2, false);
    g.nodes[layer.neurons[0].w[0]].data = 1.0;
    g.nodes[layer.neurons[0].w[1]].data = 0.0;
    g.nodes[layer.neurons[1].w[0]].data = 0.0;
    g.nodes[layer.neurons[1].w[1]].data = 1.0;
    g.nodes[layer.neurons[1].b].data = 1.0;
    let out = layer.forward(&mut g, &[x0, x1]);
    assert_eq!(out.len(), 2);
    assert_eq!(g.data(out[0]), 1.0);
    assert_eq!(g.data(out[1]), 3.0);
}

#[test]
fn mlp_params_and_forward() {
    let mut g = Graph::new();
    let mlp = MLP::new(&mut g, 2, &[2, 1]);
    assert_eq!(mlp.parameters().len(), 9);
    for &p in &mlp.parameters() {
        g.nodes[p].data = 0.0;
    }
    let x0 = g.new_value(1.0);
    let x1 = g.new_value(2.0);
    let out = mlp.forward(&mut g, &[x0, x1]);
    assert_eq!(out.len(), 1);
    assert_eq!(g.data(out[0]), 0.0);
}
