# micrograd-rust

A Rust port of Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), built as a learning exercise.

## Design: index arena

Python micrograd attaches a `_backward` closure to every `Value`. Closures borrowing their parents don't fit Rust's borrow checker, so this port uses an **arena**: a single `Graph` owns all `Value` nodes in a `Vec`, and everything else is a `usize` handle into it.

**Pros:** no `Rc<RefCell>` or lifetimes; backprop is one central `match` on `Op` instead of per-node closures; topological sort is a simple `Vec<bool>` + `Vec<usize>` DFS.

**Cons:** the graph only grows (nodes are never freed); handles are meaningless outside their `Graph`; bugs surface as wrong indices rather than borrow errors.

## Example

```rust
let mut g = Graph::new();
let a = g.new_value(2.0);
let b = g.new_value(3.0);
let c = g.add(a, b); // handle to 5.0, no `+ - * /` overloading: use methods
g.backward(c);
assert_eq!(g.grad(a), 1.0);

let neg_a = g.neg(a);        // -a
let s = g.sub(a, b);         // a - b
let d = g.mul(a, b);         // a * b
let e = g.div(a, b);         // a / b
let f = g.pow(a, 2.0);       // a ** 2
let r = g.relu(a);           // max(0, a)

let n = Neuron::new(&mut g, 2, true); // 2 inputs, ReLU
let y = n.forward(&mut g, &[x0, x1]);
let mlp = MLP::new(&mut g, 2, &[16, 16, 1]);
let out = mlp.forward(&mut g, &[x0, x1]); // Vec<usize>, len 1 here
```

## Demo

Trains `MLP(2, [16, 16, 1])` on a generated two-moons dataset with an SVM max-margin loss + L2, SGD for 100 steps:

```sh
cargo run --example demo
```

<img src="moon_mlp.png" alt="moons MLP decision boundary" width="400">

## Tests

```sh
cargo test
```
