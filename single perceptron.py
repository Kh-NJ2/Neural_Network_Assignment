import numpy as np
import matplotlib.pyplot as plt

def perceptron(weights, bias, inputs):
    total = bias + np.dot(weights, inputs)
    return 1 if total >= 0 else 0 

def main():
    dim = int(input("Enter the dimension: "))
    samples_no = int(input("Enter the number of samples: "))
    weights = []
    print("Enter the weights: ")
    weights = [float(input(f"Weight {i + 1}: ")) for i in range(dim)]
    bias = float(input("Enter the bias: "))

    inputs = []
    targets = []
    print("Enter the input data and target labels: ")
    for i in range(samples_no):
        print(f"Sample {i + 1}:")
        sample = list(map(float, input("Enter features: ").split()))
        target = int(input("Enter target (0 or 1): "))
        inputs.append(sample)
        targets.append(target)

    #converting into numoy arrays
    inputs = np.array(inputs)
    targets = np.array(targets)    

    plot_data_and_boundary(inputs, targets, weights, bias)

    print("\nTesting Perceptron...")
    for i in range(samples_no):
        output = perceptron(weights, bias, inputs[i])
        print(f"Sample {i + 1}: Input: {inputs[i]}, Target: {targets[i]}, Predicted: {output}")


def plot_data_and_boundary(inputs, targets, weights, bias):
    plt.figure(figsize=(8, 6))
    for i, input_point in enumerate(inputs):
        color = 'red' if targets[i] == 1 else 'blue'
        plt.scatter(input_point[0], input_point[1], color=color, label=f"Class {targets[i]}" if f"Class {targets[i]}" not in plt.gca().get_legend_handles_labels()[1] else "")

    x_values = np.linspace(min(inputs[:, 0]) - 1, max(inputs[:, 0]) + 1, 100)
    if len(weights) == 2: 
        y_values = -(weights[0] * x_values + bias) / weights[1]
        plt.plot(x_values, y_values, label="Decision Boundary", color='green')

    plt.title("Dataset and Decision Boundary")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.grid()
    plt.show()

if __name__ == "__main__":
    main()