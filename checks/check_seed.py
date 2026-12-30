from collections import defaultdict
from fractions import Fraction as f
from itertools import product
def check(d):
    def swap(v,i,j):
        v=list(v);v[i],v[j]=v[j],v[i]
        return tuple(v)
    def inner(v):
        return sum(c*c for c in v.values())
    def add_outer(m,v,c):
        c=c/inner(v)
        for i,vi in v.items():
            for j,vj in v.items():
                m[i,j]+=c*vi*vj
    def combine(vs,c):
        v=defaultdict(int)
        for i,a in enumerate(c):
            for k,b in vs[i].items():
                v[k]+=a*b
        return v
    PI=defaultdict(int)
    H=defaultdict(int)
    for t in (1,-1):
        for x in range(d):
            for y in range(x+(t==-1),d):
                vs=[]
                for i in range(3):
                    v=defaultdict(int)
                    for z in range(d):
                        for a,b,u in [(x,y,1),(y,x,t)]:
                            seq=[z,a,b]
                            v[tuple(seq[3-i:]+seq[:3-i]+[z])]+=u
                    vs.append(v)
                A=combine(vs,[-2*t,d,d]);B=combine(vs,[0,1,-1])
                for v in (vs[0],A,B):
                    add_outer(PI,v,f(-1))
                a=f(d,2*(d-t))
                add_outer(H,A,a)
                add_outer(H,B,1-a)
    for i in product(range(d),repeat=4):PI[i,i]+=1
    delta=f(1,d*(d*d-1)*(d*d-2))
    for (i,j),v in PI.items():
        if not v:continue
        H[i,j]+=v/3 if isinstance(v,f) else f(v,3)
        H[i,swap(j,1,2)]-=2*v*delta/3
        H[i,swap(j,0,1)]+=v*delta/3
        H[i,swap(j,0,2)]+=v*delta/3
    HC=defaultdict(int)
    partial=defaultdict(int)
    err=defaultdict(int)
    for (i,j),v in H.items():
        if not v:continue
        for l in range(3):HC[swap(i,0,l),swap(j,0,l)]+=v
        if i[2]==j[2]:partial[i[:2]+i[3:],j[:2]+j[3:]]+=v/d
        if j[0]==j[3]:err[i,j[1:3]]+=v
    assert all(v==int(i==j) for (i,j),v in HC.items()) and sum(HC[i,i] for i in product(range(d),repeat=4))==d**4
    assert all(v==0 for v in err.values())
    def Pi(v,a):
        X=defaultdict(int)
        for i,x in v.items():
            if i[a]==i[2]:
                for r in range(d):
                    j=list(i);j[a]=j[2]=r
                    X[tuple(j)]+=x*f(1,d)
        return X
    def Q(v):
        return combine([v,Pi(v,0)],[1,-1])
    p=f(1,d*d-1)
    b=1-p
    mu=d*d*p/3
    for i in product(range(d),repeat=3):
        q=Q({i:1})
        t=combine([q,Q(Pi(q,1))],[-p,1+p])
        target=combine([q,t],[mu,mu/(2*b)])
        for j in product(range(d),repeat=3):
            assert partial[i,j]==target[j], (i,j,partial[i,j],target[j])
    print('d =',d,'exact rational arithmetic: completeness, exclusion and conditional marginal passed')
for d in [3,4,5,6]:check(d)
