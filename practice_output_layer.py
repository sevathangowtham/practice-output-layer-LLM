import math

words = ["the", "river", "bank", "money"]          # the vocabulary, V = 4 words
V, D = 4, 2

# the cards that came OUT of the last block for the sentence "the river bank" (n = 3 words, D = 2)
X = [[0.75, 0.15], [1.059, 0.253], [0.882, 0.194]]

W = [[1.0, 0.0, 2.0, -1.0],                         # D x V : one column of weights for every word
     [0.0, 1.0, 1.0,  0.5]]
b = [0.0, 0.0, 0.5, 0.0]   

def matmul(A , B):
    n, m, p= len(A) , len(B) , len(B[0])
    result = []
    for i in range(n):
        row = []
        for j in range(p):
            total = 0
            for k in range(m):
                total += A[i][k] * B[k][j]
            row .append(total)
        result.append(row)
    return result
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

def output_layer(X ,W ,b):
    raise NotImplementedError("write output_layer")

def allprobabilytis(logits):
    raise NotImplementedError("write all_probabilities")
def next_token_probs(X, W, b):
    raise NotImplementedError("write next_token_probs")
def greedy_token(probs):
    raise NotImplementedError("write greedy_token")
def probs_with_temperature(logits_row, T):
    raise NotImplementedError("write probs_with_temperature")

def average_loss(all_probs, targets):
    raise NotImplementedError("write average_loss")

def close(a, c, tol=1e-3):
    if isinstance(a, (list, tuple)):
        return len(a) == len(c) and all(close(x, y, tol) for x, y in zip(a, c))
    return abs(a - c) <= tol

def t1():
    L = output_layer(X, W, b)
    assert len(L) == 3 and all(len(r) == 4 for r in L), "shape should be 3 x 4 (n x V)"
    assert close(L[0], [0.75, 0.15, 2.15, -0.675]), "row 0 got %s" % L[0]
    assert close(L[2], [0.882, 0.194, 2.458, -0.785]), "row 2 got %s" % L[2]

def t2():
    P = all_probabilities(output_layer(X, W, b))
    assert close(P[0], [0.1711, 0.0939, 0.6938, 0.0412]), "row 0 got %s" % P[0]
    assert all(abs(sum(r) - 1) < 1e-9 for r in P), "every row must add up to 1"

def t3():
    p = next_token_probs(X, W, b)
    assert close(p, [0.1532, 0.077, 0.7409, 0.0289]), "got %s (use the LAST row only)" % p

def t4():
    assert greedy_token([0.1, 0.7, 0.2]) == 1, "the biggest is at index 1"
    assert greedy_token([0.4, 0.4, 0.2]) == 0, "on a tie, take the first"

def t5():
    row = output_layer(X, W, b)[2]
    assert close(probs_with_temperature(row, 1.0), [0.1532, 0.077, 0.7409, 0.0289]), "T = 1 is plain softmax"
    assert close(probs_with_temperature(row, 0.5), [0.0405, 0.0102, 0.9478, 0.0014]), "T = 0.5 got %s" % probs_with_temperature(row, 0.5)
    assert close(probs_with_temperature(row, 2.0), [0.2303, 0.1633, 0.5064, 0.1001]), "T = 2 got %s" % probs_with_temperature(row, 2.0)

def t6():
    P = all_probabilities(output_layer(X, W, b))
    got = average_loss(P, [1, 2, 3])           # the -> river, river -> bank, bank -> money
    assert close(got, 2.0461), "got %s (expected about 2.046)" % got

def run():
    tests = [("1 output_layer", t1), ("2 all_probabilities", t2), ("3 next_token_probs", t3),
             ("4 greedy_token", t4), ("5 probs_with_temperature", t5), ("6 average_loss", t6)]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS  ", name)
            passed += 1
        except NotImplementedError as e:
            print("TODO  ", name, "-", e)
        except AssertionError as e:
            print("FAIL  ", name, "-", e)
        except Exception as e:
            print("ERROR ", name, "-", type(e).__name__, e)
    print("\n%d of %d passed" % (passed, len(tests)))
    if passed >= 4:
        try:
            p = next_token_probs(X, W, b)
            print("\nafter 'the river bank' the model's next word is: %r  (probability %.1f%%)"
                  % (words[greedy_token(p)], 100 * max(p)))
            print("(the weights are not trained, so this guess is not meaningful yet)")
        except Exception:
            pass

if __name__ == "__main__":
    run()
