use crate::engine::Graph;

pub trait Module {
    fn zero_grad(&self, g: &mut Graph) {
        for p in self.parameters() {
            g.nodes[p].grad = 0.0;
        }
    }

    fn parameters(&self) -> Vec<usize> {
        Vec::new()
    }
}

pub struct Neuron {
    pub w: Vec<usize>,
    pub b: usize,
    pub nonlin: bool,
}

impl Neuron {
    pub fn new(g: &mut Graph, nin: usize, nonlin: bool) -> Self {
        let mut w: Vec<usize> = Vec::with_capacity(nin);
        for _ in 0..nin {
            w.push(g.new_value(0.0));
        }
        Self {
            w,
            b: g.new_value(0.0),
            nonlin,
        }
    }

    pub fn forward(&self, g: &mut Graph, x: &[usize]) -> usize {
        assert_eq!(x.len(), self.w.len());

        let mut act = self.b;
        for (wi, xi) in self.w.iter().zip(x) {
            let t = g.mul(*wi, *xi);
            act = g.add(act, t);
        }
        if self.nonlin { g.relu(act) } else { act }
    }
}

impl Module for Neuron {
    fn parameters(&self) -> Vec<usize> {
        let mut p = self.w.clone();
        p.push(self.b);
        p
    }
}
