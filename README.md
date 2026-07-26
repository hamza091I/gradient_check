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

## 📐 Mathematical Background

Gradient checking uses the **centered finite difference formula** to approximate derivatives:

$$\frac{\partial J}{\partial \theta} \approx \frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon}$$

where $\epsilon \approx 10^{-7}$. 

To verify the analytical gradient $d\theta$ against the numerical approximation $g_{approx}$, the relative difference is computed via the L2 norm:

$$\text{Difference} = \frac{\|g_{\text{analytical}} - g_{\text{approx}}\|_2}{\|g_{\text{analytical}}\|_2 + \|g_{\text{approx}}\|_2}$$

* **Difference $\le 10^{-7}$**: Gradient calculation is correct.
* **Difference $> 10^{-7}$**: Potential bug in backpropagation code.

---

## 🛠️ Exercises Breakdown

### Exercise 1: `forward_propagation(x, theta)`
Computes cost $J(\theta) = \theta \cdot x$.

### Exercise 2: `backward_propagation(x, theta)`
Computes derivative $\frac{\partial J}{\partial \theta} = x$.

### Exercise 3: `gradient_check(x, theta, epsilon, print_msg)`
Implements 1D gradient checking using positive/negative perturbations and evaluates relative error.

### Exercise 4: `gradient_check_n(parameters, gradients, X, Y, epsilon, print_msg)`
Iterates over all unrolled parameter vectors in a 3-layer neural network, perturbs each parameter individually by $\pm\epsilon$, and compares analytical gradients against finite differences across the model parameter space.

---
