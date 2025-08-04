# WISER Quantum Project: Quantum Algorithm as a PDE Solver for Computational Fluid Dynamics (CFD)

This project explores the integration of **quantum computing** and **artificial intelligence** to solve Partial Differential Equations (PDEs) in Computational Fluid Dynamics (CFD). We simulate the quantum **HHL algorithm** (Harrow-Hassidim-Lloyd) to solve a 1D Poisson equation and train a **PyTorch-based AI surrogate model** that learns to predict the solutions rapidly.

---

## Project Highlights

- Simulated quantum PDE solver using Qiskit’s HHL algorithm  
- Dataset generation from Poisson systems commonly found in CFD  
- Neural network surrogate model for fast solution approximation  
- Demonstrates hybrid quantum-classical AI synergy for scientific computing  

---

### Prerequisites
- Python 3.10+
- Qiskit
- PyTorch
- NumPy
- SciPy

Install dependencies:
```bash
pip install -r requirements.txt
```

Run the project:
```
python wiser_quantum_cfd.py
```

Example of Output:
```
Epoch 0, Loss: 0.194320
...
Epoch 500, Loss: 0.000185
```
Quantum solution (HHL):

Quantum (simulated) solution: [0.1592 0.2636 0.2636 0.1592]

Evaluation
```
True solution:      [0.1592 0.2636 0.2636 0.1592]
AI Predicted sol.:  [0.1601 0.2629 0.2642 0.1583]
```