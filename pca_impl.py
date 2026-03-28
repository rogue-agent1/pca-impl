#!/usr/bin/env python3
"""Principal Component Analysis — zero-dep implementation."""
import sys, math

def mean(v): return sum(v)/len(v)
def sub(a,b): return [x-y for x,y in zip(a,b)]
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def scale(s,v): return [s*x for x in v]
def norm(v): return math.sqrt(dot(v,v))
def normalize(v):
    n=norm(v)
    return [x/n for x in v] if n>0 else v

def center(data):
    n=len(data); d=len(data[0])
    mu=[mean([r[i] for r in data]) for i in range(d)]
    return [[r[i]-mu[i] for i in range(d)] for r in data], mu

def cov_matrix(data):
    n=len(data); d=len(data[0])
    C=[[0]*d for _ in range(d)]
    for i in range(d):
        for j in range(i,d):
            s=sum(data[k][i]*data[k][j] for k in range(n))/(n-1)
            C[i][j]=C[j][i]=s
    return C

def power_iteration(M, iters=200):
    d=len(M); v=[1.0/math.sqrt(d)]*d
    for _ in range(iters):
        mv=[sum(M[i][j]*v[j] for j in range(d)) for i in range(d)]
        v=normalize(mv)
    ev=dot([sum(M[i][j]*v[j] for j in range(d)) for i in range(d)],v)
    return ev,v

def deflate(M,ev,vec):
    d=len(M)
    return [[M[i][j]-ev*vec[i]*vec[j] for j in range(d)] for i in range(d)]

def pca(data, k=2):
    centered, mu = center(data)
    C = cov_matrix(centered)
    components=[]; eigenvalues=[]
    for _ in range(min(k,len(C))):
        ev,vec = power_iteration(C)
        eigenvalues.append(ev); components.append(vec)
        C = deflate(C, ev, vec)
    projected = [[dot(row, comp) for comp in components] for row in centered]
    return projected, components, eigenvalues

if __name__=="__main__":
    data=[[2.5,2.4],[0.5,0.7],[2.2,2.9],[1.9,2.2],[3.1,3.0],[2.3,2.7],[2,1.6],[1,1.1],[1.5,1.6],[1.1,0.9]]
    proj,comps,evals=pca(data,2)
    print("Eigenvalues:",["%.4f"%e for e in evals])
    print("Components:"); [print(["%.4f"%x for x in c]) for c in comps]
    print("Projected (first 5):"); [print(["%.4f"%x for x in p]) for p in proj[:5]]
    var_ratio=[e/sum(evals) for e in evals]
    print("Variance explained:",["%.1f%%"%(100*v) for v in var_ratio])
