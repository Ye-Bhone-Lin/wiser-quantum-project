import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from qiskit.algorithms.linear_solvers import HHL
from qiskit.algorithms.linear_solvers.observables import AbsoluteAverage
from qiskit.algorithms.linear_solvers.matrices import Matrix
from qiskit.algorithms.linear_solvers.vectors import Vector
from qiskit.utils import algorithm_globals
from qiskit import Aer
from qiskit.utils import QuantumInstance
from scipy.sparse import diags

# Set random seed
algorithm_globals.random_seed = 42

### Step 1: Generate 1D Poisson problem Ax = b
def generate_poisson_system(n=4):
    h = 1.0 / (n + 1)
    main_diag = 2.0 * np.ones(n)
    off_diag = -1.0 * np.ones(n - 1)
    A = diags([main_diag, off_diag, off_diag], [0, -1, 1]).toarray()
    f = np.sin(np.pi * np.linspace(h, 1 - h, n)) * h**2
    return A, f

### Step 2: Solve using Qiskit HHL
def solve_with_hhl(A, f):
    matrix = Matrix(A)
    vector = Vector(f)
    hhl = HHL()
    result = hhl.solve(matrix, vector)
    return result.solution

### Step 3: Generate training data for AI surrogate
def generate_dataset(n=4, samples=100):
    X, y = [], []
    for _ in range(samples):
        A, f = generate_poisson_system(n)
        sol = np.linalg.solve(A, f)
        X.append(f)
        y.append(sol)
    return np.array(X), np.array(y)

### Step 4: Define AI surrogate model
class SurrogateNet(nn.Module):
    def __init__(self, size=4):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(size, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, size)
        )

    def forward(self, x):
        return self.model(x)

### Step 5: Train the AI model
def train_ai_model(X, y, input_size=4, epochs=500):
    model = SurrogateNet(size=input_size)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    for epoch in range(epochs):
        model.train()
        pred = model(X_tensor)
        loss = criterion(pred, y_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.6f}")
    return model

### Step 6: Evaluate the AI model
def evaluate(model, A_test, f_test):
    true_sol = np.linalg.solve(A_test, f_test)
    input_tensor = torch.tensor([f_test], dtype=torch.float32)
    pred_sol = model(input_tensor).detach().numpy()[0]

    print("\n🧪 Evaluation")
    print("True solution:     ", np.round(true_sol, 4))
    print("AI Predicted sol.: ", np.round(pred_sol, 4))

### Main execution
if __name__ == "__main__":
    X, y = generate_dataset(n=4, samples=100)

    model = train_ai_model(X, y, input_size=4)

    A_test, f_test = generate_poisson_system(n=4)

    print("\nQuantum solution (HHL):")
    quantum_sol = solve_with_hhl(A_test, f_test)
    print("Quantum (simulated) solution:", np.round(quantum_sol, 4))

    evaluate(model, A_test, f_test)
