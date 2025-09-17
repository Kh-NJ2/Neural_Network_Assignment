import math

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def neuron_output(input, weights, bias):
    total = bias
    for i in range(len(input)):
        total += input[i] * weights[i]
    return sigmoid(total)

inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
targets = [0, 1, 1, 0]

weights_hidden = [[0.5, -0.5], [-0.5, 0.5]]
bias_hidden = [0.0, 0.0]

weights_output = [0.7, 0.7]
bias_output = -0.5

print("MLP Testing for XOR problem:")

for i in range(4):
    hidden_outputs = []
    for j in range(2):
        hidden_outputs.append(neuron_output(inputs[i], weights_hidden[j], bias_hidden[j]))

    final_output = neuron_output(hidden_outputs, weights_output, bias_output)

    print(f"Input: ({inputs[i][0]:.1f}, {inputs[i][1]:.1f}), Target: {targets[i]:.1f}, Predicted: {final_output:.3f}")
