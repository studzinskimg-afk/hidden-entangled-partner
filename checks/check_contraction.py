"""Compare a direct two-round Bell measurement with the map on retained ports.
This tests the transpose, conditioning and normalization with complex matrices.
We use a generic normalized first branch, independent of any symmetry.
"""
import numpy as np
rng = np.random.default_rng(607)
def random_matrix(n):
    return (rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n)))/np.sqrt(n)
def test(n,d):
    L=d**n
    h=L*d*d
    # A retained, F=(Ai,C1) to be traced, B retained, P=(Bi,R1) traced.
    X=random_matrix(h)
    H=X.conj().T@X
    H /= np.linalg.norm(H,2)
    prob=np.trace(H@H).real/h
    # Pure state after branch i with fresh Bell input.
    psi=np.einsum('afbp,cr->afbpcr',H.reshape(L,d*d,L,d*d),np.eye(d))/np.sqrt(h*d*prob)
    assert np.allclose(np.linalg.norm(psi),1)
    # Independently form the rescaled Kraus operators for the conditional state.
    K=H.reshape(L,d*d,L,d*d).transpose(1,3,0,2).reshape(d**4,L,L)/(d*np.sqrt(prob))
    for j in range(n):
        E=random_matrix(L*d)
        E=E.conj().T@E
        E/=np.linalg.norm(E,2)
        # Apply a Bell bra on Bj, R2 to the six-register pure state.
        v=psi.reshape([L,d*d]+[d]*n+[d*d,d,d])
        v=np.trace(v,axis1=2+j,axis2=-1)/np.sqrt(d)
        v=v.swapaxes(1,-1).reshape(L*d,-1)
        first=np.trace((v@v.conj().T)@E).real
        # Form the ideal normalized second signal from basis states.
        sig=np.zeros((L*d,L*d))
        m=np.arange(L).reshape([d]*n)
        cols=np.moveaxis(m,j,0).reshape(d,-1)
        for col in cols.T:
            ix=col*d+np.arange(d)
            sig[np.ix_(ix,ix)]=1/L
        sig2=sum(np.kron(k,np.eye(d))@sig@np.kron(k.conj().T,np.eye(d)) for k in K)
        second=np.trace(E@sig2).real/(d*d)
        assert np.isclose(np.trace(sig2),1) and abs(first-second)<1e-12,(d,n,j,first,second)
    print(f'N={n+1}, d={d}, all {n} ports: direct Bell contraction matches reduced signals')
if __name__=='__main__':
    for n,d in [(2,2),(3,2),(4,2),(2,3),(3,3),(2,4)]:
        test(n,d)
