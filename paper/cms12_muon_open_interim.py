# Interim test of CMS 2012 open muon pairs at 190-201 GeV against one smooth curve (separate 1 GeV bins, no smoothing).
import numpy as np, glob
from scipy.optimize import minimize
fs = sorted(glob.glob('out/auto/cms12_dimuon_open/part_*.npz'))
m=[];q=[]
for f in fs:
    d=np.load(f)['rows']; m.append(d[:,0]); q.append(d[:,6])
m=np.concatenate(m); q=np.concatenate(q)
print('parts', len(fs), 'of 247 | pairs kept', len(m), '| mass range %.0f-%.0f GeV'%(m.min(), m.max()))
edges=np.arange(130,301,1.0); c=0.5*(edges[1:]+edges[:-1])
def test(sel, name):
    n=np.histogram(m[sel],edges)[0].astype(float)
    x=np.log(c/200.)
    side=(c<190)|(c>201)
    def nll(p, w):
        mu=np.exp(np.polyval(p,x)); return np.sum((mu-n*np.log(mu))[w])
    p0=np.polyfit(x[side],np.log(np.maximum(n[side],0.5)),3)
    r=minimize(nll,p0,args=(side,),method='BFGS')
    mu=np.exp(np.polyval(r.x,x))
    chi=np.sum(((n-mu)**2/mu)[side])/(side.sum()-4)
    w=(c>190)&(c<201)
    o=n[w].sum(); e=mu[w].sum()
    print('%s: 190-201 GeV observed %d pairs, expected %.1f pairs, difference %+.1f pairs, %+.1f sigma (raw), %+.1f sigma (scaled by scatter %.2f)'%(name,o,e,o-e,(o-e)/np.sqrt(e),(o-e)/np.sqrt(e*max(chi,1)),np.sqrt(chi)))
    w=(c>183)&(c<188); o=n[w].sum(); e=mu[w].sum()
    print('   183-188 GeV observed %d pairs, expected %.1f pairs, %+.1f sigma'%(o,e,(o-e)/np.sqrt(e)))
    return n,mu
no,muo=test(q<0,'opposite charge'); ns,mus=test(q>0,'same charge (control)')
print('\nmass GeV | opposite observed pairs | expected pairs | same-charge pairs')
for i in range(len(c)):
    if 180<=edges[i]<205: print('%d-%d | %d | %.1f | %d'%(edges[i],edges[i+1],no[i],muo[i],ns[i]))
