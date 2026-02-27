# Multi-Layer Neural Network Data Structure

Below are two common ways to represent a multi-layer neural network in pseudo-code. The first is a **Node-based (Object-Oriented) representation**, which is intuitive for understanding the biological inspiration. The second is a **Vectorized (Matrix) representation**, which is how modern deep learning frameworks (like PyTorch or TensorFlow) actually implement them for computational efficiency.

## 1. Vectorized (Matrix/Tensor) Representation
This is the standard approach in modern machine learning. Instead of representing individual neurons, we represent entire layers as mathematical objects (matrices and vectors).

```pseudo
// Represents a single dense (fully connected) layer
struct DenseLayer {
    int input_size          // Number of neurons in the previous layer
    int output_size         // Number of neurons in the current layer
    
    // Learnable parameters
    Matrix weights          // Shape: (output_size, input_size)
    Vector biases           // Shape: (output_size, 1)
    
    // State variables (cached during forward pass for use in backpropagation)
    Vector pre_activations  // The linear transformation: z = (weights * input) + biases
    Vector activations      // The applied activation: a = activation_function(z)
    
    // Operations
    Function activation_function        // e.g., ReLU, Sigmoid, Tanh, Softmax
    Function activation_derivative      // e.g., derivative of ReLU, Sigmoid, etc.
}

// Multi-Layer Perceptron (MLP) Architecture
struct MultiLayerNeuralNetwork {
    List<DenseLayer> layers             // Ordered collection of layers (Hidden -> Output)
    int input_dimension                 // Size of the initial input vector
    
    // Training configurations
    float learning_rate                 // Step size for gradient descent
    Function loss_function              // e.g., MeanSquaredError, CrossEntropy
    Function loss_derivative            // Gradient of the loss with respect to output
}
```

## 2. Node-based (Object-Oriented) Representation
This approach represents each neuron and connection individually. It is rarely used in production due to poor performance (lack of linear algebra optimization), but it is excellent for educational purposes.

```pseudo
// Represents a single weighted connection between two neurons
struct Connection {
    Neuron source_neuron
    Neuron target_neuron
    float weight
    float weight_gradient   // Accumulated gradient for weight update
}

// Represents a single node in the network
struct Neuron {
    float bias
    float bias_gradient     // Accumulated gradient for bias update
    
    float pre_activation    // z = sum(weights * inputs) + bias
    float activation_value  // a = activation_function(z)
    float delta             // Error term used during backpropagation
    
    List<Connection> incoming_connections
    List<Connection> outgoing_connections
}

// Represents a collection of neurons operating at the same depth
struct Layer {
    int num_neurons
    List<Neuron> neurons
    
    Function activation_function
    Function activation_derivative
}

// The overall network graph
struct NeuralNetworkGraph {
    Layer input_layer
    List<Layer> hidden_layers
    Layer output_layer
    
    float learning_rate
    Function loss_function
}
```
