# Neural-Network-Solver-for-the-1D-Heat-Equation
This project explores how neural networks can be used to solve a classical partial differential equation from physics: **the Heat Equation.**

Instead of using traditional numerical methods such as finite difference solvers, we train a **neural network** to approximate the solution by enforcing the governing physical laws directly in the loss function. 

This approach belongs to a class of models known as Physics-Informed Neural Networks (PINNs).

The model is implemented using PyTorch and trained in a Google Colab notebook.

## Problem Overview
We consider the one-dimensional heat equation:

∂u/∂t = α ∂²u/∂x²

where:
  - u(x,t) represents the temperature distribution
  - x is the spatial coordinate
  - t is time
  - α is the thermal diffusivity constant

The goal is to learn the function u(x,t) over a spatial domain and time interval.

## Initial Boundary Conditions
To define a well-posed problem we impose:

Initial condition:  
u(x,0) = sin(πx)

Boundary conditions: 
u(0,t) = 0
u(1,t) = 0

These conditions represent a rod whose ends are held at zero temperature while the initial temperature distribution follows a sinusoidal profile.

## Method: Physics-Informed Neural Network
A neural network is used to approximate the solution: uθ(x,t)
where θ represents the network parameters.

Instead of fitting labeled data, the model learns by minimizing the residual of the governing differential equation. Using Automatic Differentiation, the required derivatives are computed directly through the neural network.

The training loss consists of three components:

**PDE Residual Loss**

The network is penalized when it violates the heat equation:  u_t − α u_xx = 0

**Initial Condition Loss**

Ensures the model matches the initial temperature profile.

**Boundary Condition Loss**

Enforces the fixed temperature at the boundaries.

By minimizing these losses simultaneously, the network learns a function that satisfies the physical constraints of the system.

## Neural Network Architecture

The solution is approximated using a fully connected neural network with multiple hidden layers and tanh activation functions.

Inputs:  (x, t)

Output:  predicted temperature u(x,t)
This network acts as a continuous function approximator over the space–time domain.

## Visualization

After training, the learned function is evaluated over a grid of spatial and temporal coordinates to visualize the temperature evolution.

The result is plotted as a heatmap showing how the temperature distribution evolves over time according to the learned physical dynamics.

## Why This Project Matters

Physics-Informed Neural Networks provide an alternative to traditional numerical solvers for **Partial Differential Equation problems. They are particularly useful in situations where:

- labeled data is scarce
- governing equations are known
- solutions must respect physical laws
