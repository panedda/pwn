mod neural_network;

use neural_network::{
    ActivationFunction, DenseLayer, LossFunction, Matrix, MultiLayerNeuralNetwork, Vector,
};

fn main() {
    // Helper function to create a matrix of zeros
    let create_zero_matrix = |rows, cols| Matrix {
        rows,
        cols,
        data: vec![0.0; rows * cols],
    };

    // Helper function to create a vector of zeros
    let create_zero_vector = |size| Vector {
        size,
        data: vec![0.0; size],
    };

    // Define the dimensions
    let input_size = 5;
    let hidden_1_size = 5;
    let hidden_2_size = 5;
    let output_size = 5;

    // Layer 1 (Hidden 1: 5 inputs -> 5 outputs)
    let layer_1 = DenseLayer {
        input_size,
        output_size: hidden_1_size,
        weights: create_zero_matrix(hidden_1_size, input_size),
        biases: create_zero_vector(hidden_1_size),
        pre_activations: create_zero_vector(hidden_1_size),
        activations: create_zero_vector(hidden_1_size),
        input_cache: create_zero_vector(input_size),
        activation_function: ActivationFunction::ReLU,
    };

    // Layer 2 (Hidden 2: 5 inputs -> 5 outputs)
    let layer_2 = DenseLayer {
        input_size: hidden_1_size,
        output_size: hidden_2_size,
        weights: create_zero_matrix(hidden_2_size, hidden_1_size),
        biases: create_zero_vector(hidden_2_size),
        pre_activations: create_zero_vector(hidden_2_size),
        activations: create_zero_vector(hidden_2_size),
        input_cache: create_zero_vector(hidden_1_size),
        activation_function: ActivationFunction::ReLU,
    };

    // Layer 3 (Output: 5 inputs -> 5 outputs)
    let layer_output = DenseLayer {
        input_size: hidden_2_size,
        output_size,
        weights: create_zero_matrix(output_size, hidden_2_size),
        biases: create_zero_vector(output_size),
        pre_activations: create_zero_vector(output_size),
        activations: create_zero_vector(output_size),
        input_cache: create_zero_vector(hidden_2_size),
        activation_function: ActivationFunction::Softmax,
    };

    // Instantiate the full multi-layer neural network
    let mut mlp = MultiLayerNeuralNetwork {
        layers: vec![layer_1, layer_2, layer_output],
        input_dimension: input_size,
        learning_rate: 0.01,
        loss_function: LossFunction::CrossEntropy,
    };

    println!(
        "Successfully instantiated a Neural Network with {} inputs, {} hidden layers, and {} outputs.",
        mlp.input_dimension,
        mlp.layers.len() - 1,
        mlp.layers.last().unwrap().output_size
    );

    // Create a dummy input and one-hot target vector
    let input = Vector {
        size: input_size,
        data: vec![1.0, 0.5, -0.5, 2.0, -1.0],
    };
    let target = Vector {
        size: output_size,
        data: vec![0.0, 1.0, 0.0, 0.0, 0.0], // one-hot: class 1
    };

    // Perform a forward pass
    let output = mlp.forward(&input);
    println!("Output after feed-forward:  {:?}", output.data);

    // Perform a training step (forward + backward + weight update)
    let loss = mlp.train_step(&input, &target);
    println!("Loss after train_step:      {:.6}", loss);

    let output2 = mlp.forward(&input);
    println!("Output after backward pass: {:?}", output2.data);
}
