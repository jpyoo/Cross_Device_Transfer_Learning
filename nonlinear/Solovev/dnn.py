import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import Dataset, DataLoader

from scipy.sparse import diags, lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.interpolate import griddata

import matplotlib.pyplot as plt

# delta is the triangularity
a = 0.78
# Major radius
R0 = 1.0

epsilon = a / R0
kappa = 2.
delta = 0.35

# Arbitrary constants
A = 0.2
C = 0.8

# P parameter P = C*R0^2 / (A+ C*R0^2)
P = C * R0**2 / (A + C * R0**2)

# Vacuum permeability constant
mu_0 = 4 * np.pi * 1e-7

# mu0 * r^2 * dp/dpsi = -C r^2
# dp/dpsi = -C/mu0
dp_dpsi = -C / mu_0
# psi0 = R0^2(A + C*R0^2)
psi_0 = R0**2 * (A + C * R0**2)

# 1/2 dF^2/dpsi = -A
dF2_dpsi = -A * 2

class DeepNeuralNetwork(nn.Module):
    def __init__(self, input_size=2, hidden_layers=[20, 20, 20], output_size=1):
        super(DeepNeuralNetwork, self).__init__()
        
        layers = []
        in_features = input_size
        
        # Adding hidden layers
        for idx, hidden_units in enumerate(hidden_layers):
            layers.append(nn.Linear(in_features, hidden_units))
            layers.append(nn.Sigmoid())
            in_features = hidden_units
        
        # Output layer
        layers.append(nn.Linear(in_features, output_size))
        
        # Combine all layers into a sequential model
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class SampleDataset(Dataset):
    def __init__(self, num_samples=1000):
        super(SampleDataset, self).__init__()
        # X is the points at boundary condition, and inside the boundary.
        # Y is the psi value at the points in X

        self.X = equi_points(num_samples)
        self.X.requires_grad_(True)
        self.y = equi_values(self.X)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def equi_points(num_samples):
# Boundary condition:  R = 1 + epsilon * cos(tau + arcsin(delta * sin(tau)))
# Z = epsilon*kappa*sin(tau)
# Where epsilon = a/R0 is the inverse aspect ratio, kappa is the elongation, delta is the triangularity, and tau [0, 2pi]
    tau = np.random.rand(num_samples) * 2 * np.pi
    R = 1 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    Z = epsilon * kappa * np.sin(tau)

#find values inside the boundary
#Find random value that has smaller absolute value in Z plane. for all Z values
    Z_inside = np.array([])
    for z_item in Z:
        inner_z = np.random.rand() * z_item
        Z_inside = np.append(Z_inside, inner_z)
    R_inside = R
    
    R = np.concatenate([R, R_inside])
    Z = np.concatenate([Z, Z_inside])

    return torch.tensor(np.stack([R, Z], axis=1), dtype=torch.float32)

def grid_equi_points(num_boundary_samples, grid_density = 50):
    # Boundary condition:  R = 1 + epsilon * cos(tau + arcsin(delta * sin(tau)))
    # Z = epsilon*kappa*sin(tau)
    # Where epsilon = a/R0 is the inverse aspect ratio, kappa is the elongation, delta is the triangularity, and tau [0, 2pi]
    tau = np.linspace(0, 2 * np.pi, num_boundary_samples)
    R_boundary = 1 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    Z_boundary = epsilon * kappa * np.sin(tau)

    # Find min and max values for R and Z
    min_R, max_R = np.min(R_boundary), np.max(R_boundary)
    min_Z, max_Z = np.min(Z_boundary), np.max(Z_boundary)

    # Calculate epsilon_R and epsilon_Z
    epsilon_R = (max_R - min_R) / grid_density
    epsilon_Z = (max_Z - min_Z) / grid_density
    
    # Generate grid points
    Z_grid = np.arange(min_Z, max_Z + epsilon_Z, epsilon_Z)

    # Initialize lists for interior points
    R_interior = []
    Z_interior = []

    # from min_R to max_R
    for z in Z_grid:
        Rs = get_Rs_for_Z(z, epsilon_R)
        R_interior = R_interior + Rs
        for _ in Rs:
            Z_interior.append(z)

    # # Combine boundary and interior points
    R = np.concatenate([R_boundary, R_interior])
    Z = np.concatenate([Z_boundary, Z_interior])

    return torch.tensor(np.stack([R, Z], axis=1), dtype=torch.float32)

def get_Rs_for_Z(Z, epsilon_R):
    # Calculate tau from Z (assuming -pi/2 <= tau <= pi/2)
    tau = np.arcsin(Z / (epsilon * kappa))
    # the tau of the other side.
    tau_2 = np.pi - tau
    # Calculate the expected R for the boundary
    R_expected = 1 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    R_expected_2 = 1 + epsilon * np.cos(tau_2 + np.arcsin(delta) * np.sin(tau_2))
    # Check if the point is inside the boundary
    if R_expected_2 < R_expected:
        R_expected, R_expected_2 = R_expected_2, R_expected
    Rs = [R_expected + i * epsilon_R for i in range(int((R_expected_2 - R_expected) / epsilon_R) + 1)]
    return Rs


def is_on_boundary(X, tol=1e-6):
    R = X[:, 0]
    Z = X[:, 1]
    # Convert to numpy if input is torch tensor
    if isinstance(R, torch.Tensor):
        R = R.numpy()
    if isinstance(Z, torch.Tensor):
        Z = Z.numpy()
    
    # Calculate tau from Z (assuming -pi/2 <= tau <= pi/2)
    tau = np.arcsin(Z / (epsilon * kappa))

    # the tau of the other side.
    tau_2 = np.pi - tau

    # Calculate the expected R for the boundary
    R_expected = 1 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    R_expected_2 = 1 + epsilon * np.cos(tau_2 + np.arcsin(delta) * np.sin(tau_2))

    # Check if the point is on the boundary
    is_boundary = np.isclose(R, R_expected, atol=tol) | np.isclose(R, R_expected_2, atol=tol)
    
    return is_boundary

def is_inside_boundary(X):
    R = X[:, 0]
    Z = X[:, 1]
    # Convert to numpy if input is torch tensor
    if isinstance(R, torch.Tensor):
        R = R.numpy()
    if isinstance(Z, torch.Tensor):
        Z = Z.numpy()
    
    # Calculate tau from Z (assuming -pi/2 <= tau <= pi/2)
    tau = np.arcsin(Z / (epsilon * kappa))

    # the tau of the other side.
    tau_2 = np.pi - tau

    # Calculate the expected R for the boundary
    R_expected = 1 + epsilon * np.cos(tau + np.arcsin(delta) * np.sin(tau))
    R_expected_2 = 1 + epsilon * np.cos(tau_2 + np.arcsin(delta) * np.sin(tau_2))

    # make sure R_expected is always smaller than R_expected_2
    if R_expected_2 < R_expected:
        R_expected, R_expected_2 = R_expected_2, R_expected
    # Check if the point is inside the boundary
    is_inside = (R > R_expected) & (R < R_expected_2)
    
    return is_inside

def diff(y, xs):
    grad = y
    ones = torch.ones_like(y)
    for x in xs:
        grad = torch.autograd.grad(grad, x, grad_outputs=ones, create_graph=True)[0] # Zero grad issue.
        #grad = torch.autograd.grad(grad, x, grad_outputs=ones, create_graph=True, allow_unused=True)[0] # Zero grad issue.
        #if grad is None:
        #    return torch.zeros_like(x)
    return grad