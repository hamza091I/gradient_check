# Deep Learning Gradient Checking Implementation

A comprehensive implementation of **1D and N-Dimensional Gradient Checking** for neural network architectures using Python and NumPy. This project verifies analytical gradients computed via Backpropagation against finite-difference numerical approximations to ensure gradient accuracy during model optimization.

---



##  Overview

Gradient checking is a critical verification tool in Deep Learning. During backpropagation, subtle bugs in derivative calculations can often lead to slow convergence or unstable training without throwing explicit runtime errors. 

This repository provides step-by-step implementations ranging from simple single-parameter derivative checks to complete multi-layer neural network gradient verifications using relative error metrics.

---

##  Key Features

- **1D Linear Forward & Backward Propagation**: Implements elementary scalar propagation for verification logic.
- **1D Finite Difference Check**: Calculates central difference gradient approximation for single-parameter functions.
- **N-Dimensional Gradient Checking**: Evaluates gradient matrices across multi-layer networks using dictionary unrolling and L2 norm ratios.
- **Synthetic Dataset Generator**: Generates synthetic binary classification datasets and initial parameters to evaluate functions natively.
- **Color-Coded Output Formatting**: Visually asserts test passes and logs gradient discrepancy warnings using Terminal ANSI formatting.

---

