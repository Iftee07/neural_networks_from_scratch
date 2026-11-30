# Neural Networks from Scratch

A small neural network built in plain Python, starting from the definition of a derivative and ending with a multi-layer perceptron trained by gradient descent. The network uses its own scalar autograd engine, with no deep learning framework.

## What's inside

| Notebook | Contents |
|---|---|
| [`nerual.ipynb`](nerual.ipynb) | Derivatives, the autograd engine, graph visualization, the neural network and its training loop |
| [`neural_pytorch.ipynb`](neural_pytorch.ipynb) | A single neuron and its gradients in PyTorch, for comparison |

The main notebook builds things up in this order:

1. **Derivatives:** estimating slopes numerically.
2. **`Value`:** a scalar that records the operations applied to it and backpropagates gradients through them. It has `tanh`, `exp` and arithmetic operators.
3. **Visualization:** drawing the computation graph, with the data and gradient of each node, using Graphviz.
4. **`Neuron`, `Layer`, `MLP`:** a network assembled from `Value` objects.
5. **Training:** gradient descent on a tiny dataset.

## How training works

The network is `MLP(3, [4, 4, 1])`: 3 inputs, two hidden layers of 4 neurons and 1 output, for 41 parameters. It learns to map four inputs to targets of `1.0` or `-1.0`.

Each training step:

```python
# forward pass
ypred = [n(x) for x in xs]
loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

# reset gradients
for p in n.parameters():
    p.grad = 0.0

# backward pass
loss.backward()

# update
for p in n.parameters():
    p.data += -0.05 * p.grad
```

Weights start out random, so the numbers differ from run to run.

## Setup

You need Python 3 and Jupyter (or VS Code with the Jupyter extension).

```bash
pip install numpy matplotlib graphviz notebook
pip install torch   # only for neural_pytorch.ipynb
```

Drawing the graphs also requires the Graphviz system package:

```bash
sudo apt install graphviz   # Debian / Ubuntu
brew install graphviz       # macOS
```

## Usage

```bash
git clone https://github.com/Iftee07/neural_networks_from_scratch.git
cd neural_networks_from_scratch
jupyter notebook nerual.ipynb
```

Run the cells from top to bottom, since later cells depend on earlier ones.

## Credits

I built this by following Andrej Karpathy's ([@karpathy](https://github.com/karpathy)) tutorial [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0). The `Value` class and the neural network design come from [micrograd](https://github.com/karpathy/micrograd).
