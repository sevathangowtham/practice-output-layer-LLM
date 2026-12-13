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
        