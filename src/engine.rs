use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Op {
    #[default]
    None,
    Add,
    Mul,
    Pow(f64),
    ReLU,
}
pub struct Value {
    pub data: f64,
    pub grad: f64,
    pub prev: Vec<usize>,
    pub op: Op,
}

impl Value {
    pub fn new(data: f64) -> Self {
        Self {
            data,
            grad: 0.0,
            prev: Vec::new(),
            op: Op::None,
        }
    }
}

// "arena"
pub struct Graph {
    pub nodes: Vec<Value>,
}

impl Graph {
    pub fn new() -> Self {
        Graph { nodes: Vec::new() }
    }

    // getters
    pub fn data(&self, handle: usize) -> f64 {
        self.nodes[handle].data
    }

    pub fn grad(&self, handle: usize) -> f64 {
        self.nodes[handle].grad
    }

    pub fn prev(&self, handle: usize) -> &[usize] {
        &self.nodes[handle].prev
    }

    pub fn op(&self, handle: usize) -> Op {
        self.nodes[handle].op
    }

    pub fn new_value(&mut self, data: f64) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(Value::new(data));
        idx
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        self.nodes.push(Value {
            data: self.data(a) + self.data(b),
            grad: 0.0,
            prev: vec![a, b],
            op: Op::Add,
        });

        self.nodes.len() - 1
    }

    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        self.nodes.push(Value {
            data: self.data(a) * self.data(b),
            grad: 0.0,
            prev: vec![a, b],
            op: Op::Mul,
        });

        self.nodes.len() - 1
    }

    pub fn pow(&mut self, a: usize, exp: f64) -> usize {
        // "only supporting int/float powers for now"
        self.nodes.push(Value {
            data: self.data(a).powf(exp),
            grad: 0.0,
            prev: vec![a],
            op: Op::Pow(exp),
        });

        self.nodes.len() - 1
    }

    pub fn relu(&mut self, a: usize) -> usize {
        self.nodes.push(Value {
            data: self.data(a).max(0.0),
            grad: 0.0,
            prev: vec![a],
            op: Op::ReLU,
        });

        self.nodes.len() - 1
    }

    pub fn neg(&mut self, a: usize) -> usize {
        let m = self.new_value(-1.0);
        self.mul(a, m)
    }

    pub fn sub(&mut self, a: usize, b: usize) -> usize {
        let neg_b = self.neg(b);
        self.add(a, neg_b)
    }

    pub fn div(&mut self, a: usize, b: usize) -> usize {
        let d = self.pow(b, -1.0);
        self.mul(a, d)
    }

    fn build_topo(&self, topo: &mut Vec<usize>, visited: &mut HashSet<usize>, out: usize) {
        if !visited.contains(&out) {
            visited.insert(out);
            for &child in self.prev(out) {
                self.build_topo(topo, visited, child);
            }
            topo.push(out);
        }
    }

    pub fn backward(&mut self, out: usize) {
        let mut topo: Vec<usize> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::new();
        self.build_topo(&mut topo, &mut visited, out);
        self.nodes[out].grad = 1.0;
        for v in topo.iter().rev() {
            self.backward_step(*v);
        }
    }

    fn backward_step(&mut self, out: usize) {
        let out_grad = self.grad(out);
        match self.op(out) {
            Op::None => {}
            Op::Add => {
                let this = self.nodes[out].prev[0];
                let other = self.nodes[out].prev[1];
                self.nodes[this].grad += out_grad;
                self.nodes[other].grad += out_grad;
            }
            Op::Mul => {
                let this = self.nodes[out].prev[0];
                let other = self.nodes[out].prev[1];
                self.nodes[this].grad += self.data(other) * out_grad;
                self.nodes[other].grad += self.data(this) * out_grad;
            }
            Op::Pow(exp) => {
                let this = self.nodes[out].prev[0];
                self.nodes[this].grad += (exp * self.data(this).powf(exp - 1.0)) * out_grad;
            }
            Op::ReLU => {
                let this = self.nodes[out].prev[0];
                self.nodes[this].grad += if self.data(out) > 0.0 { out_grad } else { 0.0 };
            }
        };
    }
}
