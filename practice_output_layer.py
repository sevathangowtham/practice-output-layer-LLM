
import math

words = ["the", "river", "bank", "money",'he']

V, D = 4, 2

X = [
    [0.75, 0.15],
    [1.059, 0.253],
    [0.882, 0.194]
]

W = [
    [1.0, 0.0, 2.0, -1.0],
    [0.0, 1.0, 1.0, 0.5]
]

b = [0.0, 0.0, 0.5, 0.0]


#  Matrix multiplication

def matmul(A, B):

    n = len(A)
    m = len(B)
    p = len(B[0])

    result = []

    for i in range(n):

        row = []

        for j in range(p):

            total = 0

            for k in range(m):

                total += A[i][k] * B[k][j]

            row.append(total)

        result.append(row)

    return result


#  Softmax

def softmax(scores):

    m = max(scores)

    exps = []

    for s in scores:

        exps.append(math.exp(s - m))

    total = sum(exps)

    shares = []

    for e in exps:

        shares.append(e / total)

    return shares


#  Output layer

def output_layer(X, W, b):

    logits = matmul(X, W)

    for i in range(len(logits)):

        for j in range(len(logits[i])):

            logits[i][j] += b[j]

    return logits


# Convert all logits into probabilities

def all_probabilities(logits):

    probabilities = []

    for row in logits:

        probabilities.append(softmax(row))

    return probabilities


#  Get probabilities for the next token

def next_token_probs(X, W, b):

    logits = output_layer(X, W, b)

    probabilities = all_probabilities(logits)

    return probabilities[-1]


#  Select the highest probability token

def greedy_token(probs):

    biggest = max(probs)

    return probs.index(biggest)


#  Apply temperature

def probs_with_temperature(logits_row, T):

    if T <= 0:

        raise ValueError("Temperature must be greater than zero")

    scaled_logits = []

    for value in logits_row:

        scaled_logits.append(value / T)

    return softmax(scaled_logits)


#  Calculate average loss

def average_loss(all_probs, targets):

    if len(all_probs) != len(targets):

        raise ValueError("Probability rows and targets must match")

    if len(targets) == 0:

        raise ValueError("Targets cannot be empty")

    total_loss = 0

    for i in range(len(targets)):

        target_index = targets[i]

        probability = all_probs[i][target_index]

        if probability <= 0:

            raise ValueError("Target probability must be positive")

        loss = -math.log(probability)

        total_loss += loss

    return total_loss / len(targets)


# Compare expected and actual values

def close(a, c, tol=1e-3):

    if isinstance(a, (list, tuple)):

        return len(a) == len(c) and all(
            close(x, y, tol) for x, y in zip(a, c)
        )

    return abs(a - c) <= tol


#  Output layer

def t1():

    L = output_layer(X, W, b)

    assert len(L) == 3 and all(
        len(r) == 4 for r in L
    ), "shape should be 3 x 4"

    assert close(
        L[0], [0.75, 0.15, 2.15, -0.675]
    ), "row 0 got %s" % L[0]

    assert close(
        L[2], [0.882, 0.194, 2.458, -0.785]
    ), "row 2 got %s" % L[2]


#  All probabilities

def t2():

    P = all_probabilities(output_layer(X, W, b))

    assert close(
        P[0], [0.1711, 0.0939, 0.6938, 0.0412]
    ), "row 0 got %s" % P[0]

    assert all(
        abs(sum(r) - 1) < 1e-9 for r in P
    ), "every row must add up to 1"


#  Next token probabilities

def t3():

    p = next_token_probs(X, W, b)

    assert close(
        p, [0.1532, 0.077, 0.7409, 0.0289]
    ), "got %s" % p


#  Greedy token

def t4():

    assert greedy_token([0.1, 0.7, 0.2]) == 1

    assert greedy_token([0.4, 0.4, 0.2]) == 0


#  Temperature

def t5():

    row = output_layer(X, W, b)[2]

    assert close(
        probs_with_temperature(row, 1.0),
        [0.1532, 0.077, 0.7409, 0.0289]
    )

    assert close(
        probs_with_temperature(row, 0.5),
        [0.0405, 0.0102, 0.9478, 0.0014]
    )

    assert close(
        probs_with_temperature(row, 2.0),
        [0.2303, 0.1633, 0.5064, 0.1001]
    )


#  Average loss

def t6():

    P = all_probabilities(output_layer(X, W, b))

    got = average_loss(P, [1, 2, 3])

    assert close(got, 2.0461), "got %s" % got


# RUN ALL TESTS

def run():

    tests = [
        ("1 output_layer", t1),
        ("2 all_probabilities", t2),
        ("3 next_token_probs", t3),
        ("4 greedy_token", t4),
        ("5 probs_with_temperature", t5),
        ("6 average_loss", t6)
    ]

    passed = 0

    for name, fn in tests:

        try:

            fn()

            print("PASS ", name)

            passed += 1

        except Exception as e:

            print("FAIL ", name, "-", e)

    print("\n%d of %d passed" % (passed, len(tests)))

    if passed == 6:

        p = next_token_probs(X, W, b)

        index = greedy_token(p)

        print(
            "\nAfter 'the river bank', "
            "the model predicts: %s" % words[index]
        )

        print(
            "Probability: %.1f%%" % (100 * max(p))
        )


if __name__ == "__main__":

    run()
