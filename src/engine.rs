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
}
