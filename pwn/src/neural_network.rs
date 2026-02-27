/// Vectorized (Matrix/Tensor) Representation of a Multi-Layer Neural Network

/// A simple struct to represent mathematical matrices.
#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    // Flattened data representation
    pub data: Vec<f64>,
}

impl Matrix {
    /// Multiplies the matrix by a vector and adds a bias vector: (M * v) + b
    pub fn multiply_add(&self, input: &Vector, bias: &Vector) -> Vector {
        assert_eq!(self.cols, input.size, "Matrix columns must match input vector size");
        assert_eq!(self.rows, bias.size, "Matrix rows must match bias vector size");
        
        let mut output_data = vec![0.0; self.rows];
        
        for r in 0..self.rows {
            let mut sum = 0.0;
            for c in 0..self.cols {
                sum += self.data[r * self.cols + c] * input.data[c];
            }
            output_data[r] = sum + bias.data[r];
        }
        
        Vector {
            size: self.rows,
            data: output_data,
        }
    }

    /// Multiplies the transpose of this matrix by a vector: M^T * v
    /// Used in backpropagation to propagate gradients to the previous layer.
    pub fn transpose_multiply(&self, v: &Vector) -> Vector {
        assert_eq!(self.rows, v.size, "Matrix rows must match vector size for transpose multiply");
        // self is (rows x cols), self^T is (cols x rows)
        // result has size = self.cols
        let mut result = vec![0.0; self.cols];
        for c in 0..self.cols {
            for r in 0..self.rows {
                result[c] += self.data[r * self.cols + c] * v.data[r];
            }
        }
        Vector { size: self.cols, data: result }
    }
}

/// A simple struct to represent mathematical vectors.
#[derive(Clone, Debug)]
pub struct Vector {
    pub size: usize,
    pub data: Vec<f64>,
}

/// Common activation functions used in neural networks.
#[derive(Clone)]
pub enum ActivationFunction {
    ReLU,
    Sigmoid,
    Tanh,
    Softmax,
}

impl ActivationFunction {
    /// Applies the individual scalar activation function.
    pub fn apply(&self, x: f64) -> f64 {
        match self {
            ActivationFunction::ReLU => if x > 0.0 { x } else { 0.0 },
            ActivationFunction::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            ActivationFunction::Tanh => x.tanh(),
            ActivationFunction::Softmax => x, // Softmax is handled at the vector level
        }
    }
    
    /// Applies the activation to a whole vector (modifies in place).
    pub fn apply_vector(&self, vec: &mut Vector) {
        if matches!(self, ActivationFunction::Softmax) {
            // Softmax specific logic for numerical stability
            let max_val = vec.data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum_exp = 0.0;
            for val in &mut vec.data {
                *val = (*val - max_val).exp();
                sum_exp += *val;
            }
            for val in &mut vec.data {
                *val /= sum_exp;
            }
        } else {
            // Element-wise application for others
            for val in &mut vec.data {
                *val = self.apply(*val);
            }
        }
    }

    /// Returns the derivative of the activation function applied element-wise to a pre-activation scalar.
    /// For Softmax, the combined gradient with CrossEntropy is handled externally (returns 1.0).
    pub fn apply_derivative(&self, x: f64) -> f64 {
        match self {
            ActivationFunction::ReLU     => if x > 0.0 { 1.0 } else { 0.0 },
            ActivationFunction::Sigmoid  => { let s = 1.0 / (1.0 + (-x).exp()); s * (1.0 - s) },
            ActivationFunction::Tanh     => 1.0 - x.tanh().powi(2),
            ActivationFunction::Softmax  => 1.0, // gradient already combined with CrossEntropy loss
        }
    }
}

/// Represents a single dense (fully connected) layer.
#[derive(Clone)]
pub struct DenseLayer {
    /// Number of neurons in the previous layer
    pub input_size: usize,
    /// Number of neurons in the current layer
    pub output_size: usize,

    // Learnable parameters
    /// Shape: (output_size, input_size)
    pub weights: Matrix, 
    /// Shape: (output_size, 1)
    pub biases: Vector,  

    // State variables (cached during forward pass for use in backpropagation)
    /// The linear transformation: z = (weights * input) + biases
    pub pre_activations: Vector,
    /// The applied activation: a = activation_function(z)
    pub activations: Vector,
    /// The input received during the last forward pass (a_{l-1}), needed to compute ∂L/∂W
    pub input_cache: Vector,

    /// The activation function applied to this layer's outputs
    pub activation_function: ActivationFunction,
}

impl DenseLayer {
    /// Performs the forward pass through this layer.
    pub fn forward(&mut self, input: &Vector) -> &Vector {
        // Cache input for use during backpropagation
        self.input_cache = input.clone();

        // z = W * a_{l-1} + b
        self.pre_activations = self.weights.multiply_add(input, &self.biases);

        // a = f(z)
        self.activations = self.pre_activations.clone();
        self.activation_function.apply_vector(&mut self.activations);

        &self.activations
    }

    /// Performs the backward pass through this layer.
    ///
    /// `upstream_gradient` is:
    ///   - the loss gradient ∂L/∂a  for the output layer, or
    ///   - W_{l+1}^T · δ_{l+1}     for hidden layers.
    ///
    /// Returns W_l^T · δ_l to be fed as `upstream_gradient` to the previous layer.
    /// Also updates weights and biases in place using gradient descent.
    pub fn backward(&mut self, upstream_gradient: &Vector, learning_rate: f64) -> Vector {
        // δ_l = upstream_gradient ⊙ f'(z_l)
        // For Softmax + CrossEntropy the combined gradient bypasses the pointwise derivative.
        let delta: Vec<f64> = upstream_gradient.data.iter().enumerate().map(|(i, &g)| {
            g * self.activation_function.apply_derivative(self.pre_activations.data[i])
        }).collect();

        // ─── Update weights: W -= lr · δ · a_{l-1}^T ───────────────────────────
        for r in 0..self.weights.rows {
            for c in 0..self.weights.cols {
                self.weights.data[r * self.weights.cols + c] -=
                    learning_rate * delta[r] * self.input_cache.data[c];
            }
        }

        // ─── Update biases: b -= lr · δ ─────────────────────────────────────────
        for i in 0..self.biases.size {
            self.biases.data[i] -= learning_rate * delta[i];
        }

        // ─── Propagate gradient to the previous layer: W^T · δ ──────────────────
        let delta_vec = Vector { size: self.output_size, data: delta };
        self.weights.transpose_multiply(&delta_vec)
    }
}

/// Common loss functions for training.
#[derive(Clone)]
pub enum LossFunction {
    MeanSquaredError,
    CrossEntropy,
}

impl LossFunction {
    /// Computes the scalar loss value.
    pub fn compute(&self, predictions: &Vector, targets: &Vector) -> f64 {
        assert_eq!(predictions.size, targets.size, "Predictions and targets must have the same size");
        match self {
            LossFunction::MeanSquaredError => {
                let n = predictions.size as f64;
                predictions.data.iter().zip(targets.data.iter())
                    .map(|(p, t)| (p - t).powi(2))
                    .sum::<f64>() / n
            }
            LossFunction::CrossEntropy => {
                // Assumes predictions are probabilities (post-Softmax)
                predictions.data.iter().zip(targets.data.iter())
                    .map(|(p, t)| -t * p.max(f64::MIN_POSITIVE).ln())
                    .sum::<f64>()
            }
        }
    }

    /// Computes ∂L/∂a (gradient of the loss w.r.t. the network output).
    ///
    /// For CrossEntropy + Softmax the derivative simplifies to (a - y),
    /// which already incorporates the Softmax Jacobian.
    pub fn gradient(&self, predictions: &Vector, targets: &Vector) -> Vector {
        assert_eq!(predictions.size, targets.size, "Predictions and targets must have the same size");
        let data: Vec<f64> = match self {
            LossFunction::MeanSquaredError => {
                let n = predictions.size as f64;
                predictions.data.iter().zip(targets.data.iter())
                    .map(|(p, t)| 2.0 * (p - t) / n)
                    .collect()
            }
            // Combined CrossEntropy + Softmax gradient: ∂L/∂z = a - y
            LossFunction::CrossEntropy => {
                predictions.data.iter().zip(targets.data.iter())
                    .map(|(p, t)| p - t)
                    .collect()
            }
        };
        Vector { size: predictions.size, data }
    }
}

/// Multi-Layer Perceptron (MLP) Architecture
#[derive(Clone)]
pub struct MultiLayerNeuralNetwork {
    /// Ordered collection of layers (Hidden -> Output)
    pub layers: Vec<DenseLayer>, 
    /// Size of the initial input vector
    pub input_dimension: usize,  

    // Training configurations
    /// Step size for gradient descent
    pub learning_rate: f64,      
    /// The loss function used during training
    pub loss_function: LossFunction,
}

impl MultiLayerNeuralNetwork {
    /// Performs a full forward pass through the entire network.
    pub fn forward(&mut self, input: &Vector) -> Vector {
        assert_eq!(self.input_dimension, input.size, "Input size must match network input dimension");

        let mut current_activation = input.clone();

        for layer in &mut self.layers {
            let output = layer.forward(&current_activation);
            current_activation = output.clone();
        }

        current_activation
    }

    /// Computes the scalar loss between the network's predictions and the targets.
    pub fn compute_loss(&self, predictions: &Vector, targets: &Vector) -> f64 {
        self.loss_function.compute(predictions, targets)
    }

    /// Performs a full backward pass through the entire network.
    ///
    /// Must be called **after** `forward` so that each layer has valid cached state.
    /// Updates all weights and biases in place via gradient descent.
    pub fn backward(&mut self, predictions: &Vector, targets: &Vector) {
        let lr = self.learning_rate;

        // Seed gradient: ∂L/∂a at the output layer
        let mut gradient = self.loss_function.gradient(predictions, targets);

        // Propagate gradient backwards through each layer
        for layer in self.layers.iter_mut().rev() {
            gradient = layer.backward(&gradient, lr);
        }
    }

    /// Convenience method: forward pass → compute loss → backward pass → return loss.
    ///
    /// This is the standard training step for one sample.
    pub fn train_step(&mut self, input: &Vector, targets: &Vector) -> f64 {
        let predictions = self.forward(input);
        let loss = self.compute_loss(&predictions, targets);
        self.backward(&predictions, targets);
        loss
    }
}
