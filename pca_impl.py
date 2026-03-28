#!/usr/bin/env python3
"""pca_impl - PCA using eigendecomposition (power iteration)."""
import sys, random, math
def mean(arr): return sum(arr)/len(arr)
def center(X):
    n, d = len(X), len(X[0])
    means = [mean([X[i][j] for i in range(n)]) for j in range(d)]
    return [[X[i][j]-means[j] for j in range(d)] for i in range(n)], means
def cov_matrix(X):
    n, d = len(X), len(X[0])
    C = [[0]*d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            C[i][j] = sum(X[k][i]*X[k][j] for k in range(n))/(n-1)
    return C
def power_iteration(C, n_iter=100):
    d = len(C); v = [random.gauss(0,1) for _ in range(d)]
    for _ in range(n_iter):
        nv = [sum(C[i][j]*v[j] for j in range(d)) for i in range(d)]
        norm = math.sqrt(sum(x**2 for x in nv))
        v = [x/norm for x in nv]
    eigenvalue = sum(sum(C[i][j]*v[j] for j in range(d))*v[i] for i in range(d))
    return eigenvalue, v
if __name__=="__main__":
    random.seed(42); n = 100
    X = [[random.gauss(0,3)+random.gauss(0,1), random.gauss(0,1)+random.gauss(0,3)] for _ in range(n)]
    Xc, means = center(X); C = cov_matrix(Xc)
    ev, pc1 = power_iteration(C)
    print(f"First eigenvalue: {ev:.4f}"); print(f"PC1: [{pc1[0]:.4f}, {pc1[1]:.4f}]")
    total_var = sum(C[i][i] for i in range(len(C)))
    print(f"Variance explained: {ev/total_var:.1%}")
