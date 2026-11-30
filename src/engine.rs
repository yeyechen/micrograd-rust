#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Op {
    #[default]
    None,
    Add,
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
        let idx = self.nodes.len();
        let new_data = self.nodes[a].data + self.nodes[b].data;
        self.nodes.push(Value {
            data: new_data,
            grad: 0.0,
            prev: vec![a, b],
            op: Op::Add,
        });
        idx
    }
}
