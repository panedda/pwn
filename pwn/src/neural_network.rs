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

    /// The activation function applied to this layer's outputs
    pub activation_function: ActivationFunction,
}

impl DenseLayer {
    /// Performs the forward pass through this layer.
    pub fn forward(&mut self, input: &Vector) -> &Vector {
        // z = W * a_{l-1} + b
        self.pre_activations = self.weights.multiply_add(input, &self.biases);
        
        // a = f(z)
        self.activations = self.pre_activations.clone();
        self.activation_function.apply_vector(&mut self.activations);
        
        &self.activations
    }
}

/// Common loss functions for training.
#[derive(Clone)]
pub enum LossFunction {
    MeanSquaredError,
    CrossEntropy,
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
            // Forward pass for the current layer
            let output = layer.forward(&current_activation);
            // Prepare for the next layer
            current_activation = output.clone();
        }
        
        // Return a clone of the final output activation
        current_activation
    }
}
