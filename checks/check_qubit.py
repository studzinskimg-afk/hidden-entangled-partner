"""Recompute the spin-sector overlaps of the qubit paper, using only math."""
from math import comb, sqrt, fsum

def evaluate(N, mode, return_coefficients=False):
    k=(N-3)//2
    B=4/(3*N)
    mu=2/(N-1)
    a={0:1/N, 1:(N-3)/((N-1)*(N-2))}
    b={0:mu}
    c={}
    if N%2:
        c[k]=4/(3*(N-1))
    else:
        b[k+1]=B
        c[k]=2*(2*N-1)/(3*N*(N-2))
    for r in range(1,k+1):
        s=N-2*r
        al=(s-2)*(N+s)/(2*(s-1))
        be=(N-s+2)*(s+1)/(4*(s-1))
        ga=(N-s)*(s+2)/(2*(s+1))
        de=(N+s+2)*(s-1)/(4*(s+1))
        lo,hi=0,min(1/be,1/de)
        for _ in range(70):
            m=(lo+hi)/2
            if m in (lo,hi): break
            if (1-be*m)<=0 or (1-de*m)<=0 or ((s+1)*sqrt(al/(1-be*m))+(s-1)*sqrt(ga/(1-de*m))>2*s/sqrt(m)): hi=m
            else: lo=m
        opt=(lo+hi)/2
        b[r]={'opt':opt,'uniform':B*(1+(s*s-4)/(2*(N-1)*(N-2))),'fixed':B,
              'capped':min(mu,max(opt,(1-mu*al)/be,(1-mu*ga)/de))}[mode]
        a[r+1]=(1-be*b[r])/al
        c[r-1]=(1-de*b[r])/ga
    if return_coefficients:
        return a,b,c
    terms=[]
    for block,shift in [(a,2),(b,0),(c,-2)]:
        for r,v in block.items():
            coeff=(comb(N-1,r)-(comb(N-1,r-1) if r else 0))*(N-2*r+shift)
            terms.append((coeff/2**(N-1),v))
    assert abs(fsum(x*y for x,y in terms)*N/4-1)<1e-9
    p=max(t[1] for t in terms)
    if mode=='uniform': assert abs(p-mu-max(0,(N-6)/(3*N*(N-2))))<1e-10
    if mode=='capped': assert abs(p-mu)<1e-10
    return N/12 * fsum(x*sqrt(max(0,y)) for x,y in terms)**2

if __name__ == '__main__':
    print('N    optimum      global average    constant b     capped')
    for N in range(3,301):
        vals=[evaluate(N,m) for m in ('opt','uniform','fixed','capped')]
        if N in (3,4,5,6,7,8,10,20,50,100,300):
            print(N,*(f'{v:.10f}' for v in vals))
        assert vals[0]>=max(vals)-1e-13
