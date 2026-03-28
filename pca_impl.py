#!/usr/bin/env python3
"""pca_impl - Principal Component Analysis from scratch."""
import sys,math
def mean_vec(data):
    n=len(data);d=len(data[0]);return[sum(row[j] for row in data)/n for j in range(d)]
def center(data):
    m=mean_vec(data);return[[row[j]-m[j] for j in range(len(m))] for row in data]
def cov_matrix(data):
    n=len(data);d=len(data[0]);C=[[0]*d for _ in range(d)]
    for i in range(d):
        for j in range(d):C[i][j]=sum(data[k][i]*data[k][j] for k in range(n))/(n-1)
    return C
def power_iteration(A,num_iter=100):
    n=len(A);v=[1/math.sqrt(n)]*n
    for _ in range(num_iter):
        Av=[sum(A[i][j]*v[j] for j in range(n)) for i in range(n)]
        norm=math.sqrt(sum(x**2 for x in Av));v=[x/norm for x in Av]
    eigenval=sum(v[i]*sum(A[i][j]*v[j] for j in range(n)) for i in range(n))
    return eigenval,v
def pca(data,n_components=2):
    centered=center(data);C=cov_matrix(centered);components=[];d=len(C)
    for _ in range(min(n_components,d)):
        val,vec=power_iteration(C)
        components.append({"eigenvalue":round(val,4),"eigenvector":[round(v,4) for v in vec]})
        for i in range(d):
            for j in range(d):C[i][j]-=val*vec[i]*vec[j]
    return components
if __name__=="__main__":
    import random;random.seed(42)
    data=[[random.gauss(0,1),random.gauss(0,1)+random.gauss(0,0.5)] for _ in range(100)]
    result=pca(data,2)
    for i,comp in enumerate(result):
        print(f"PC{i+1}: eigenvalue={comp['eigenvalue']}, direction={comp['eigenvector']}")
    total=sum(c["eigenvalue"] for c in result)
    for i,c in enumerate(result):print(f"  PC{i+1} explains {c['eigenvalue']/total*100:.1f}% of variance")
