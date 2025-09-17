
LEARNING_RATE = 0.1
ROUNDS = 100

def perceptron_output(w, b, input):
    total = b
    for i in range(len(input)):
        total += w[i] * input[i]
    return 1 if total >= 0 else 0  # Step function

def main():
    dim = 2  
    s = 4    # samples

    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]
    targets = [0, 0, 0, 1]

    w = [0, 0]
    b = 0

    for r in range(ROUNDS):
        for i in range(s):
            output = perceptron_output(w, b, inputs[i])

            error = targets[i] - output

            for j in range(dim):
                w[j] += LEARNING_RATE * error * inputs[i][j]
            b += LEARNING_RATE * error

    print(f"Trained Weights: {w[0]}, {w[1]} | Bias: {b}")

    print("Testing Perceptron:")
    for i in range(s):
        output = perceptron_output(w, b, inputs[i])
        print(f"Input: ({inputs[i][0]:.1f}, {inputs[i][1]:.1f}), Target: {targets[i]}, Predicted: {output}")

if __name__ == "__main__":
    main()
