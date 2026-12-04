import numpy as np

def bh(p):
    p=np.asarray(p); order=np.argsort(p); q=np.empty(len(p));q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];return np.minimum(q,1)
def ranks(x,w):
    order=np.argsort(x,kind='stable');sx=np.asarray(x)[order];start=np.r_[0,np.flatnonzero(np.diff(sx)!=0)+1];inv=np.empty(len(x),int);inv[order]=np.repeat(np.arange(len(start)),np.diff(np.r_[start,len(x)]))
    total=np.add.reduceat(w[:,order],start,axis=1)
    return (np.cumsum(total,axis=1)-total/2+.5)[:,inv]

def weighted_rho(x,y,w):
    rx=ranks(x,w);ry=ranks(y,w);n=w.sum(1);mx=(w*rx).sum(1)/n;my=(w*ry).sum(1)/n;rx-=mx[:,None];ry-=my[:,None]
    with np.errstate(divide='ignore',invalid='ignore'):return (w*rx*ry).sum(1)/np.sqrt((w*rx**2).sum(1)*(w*ry**2).sum(1))

def weighted_auc(x,y,w):
    r=ranks(x,w);p=(w*y).sum(1);neg=w.sum(1)-p
    with np.errstate(divide='ignore',invalid='ignore'):return ((w*y*r).sum(1)-p*(p+1)/2)/(p*neg)


def cluster_weights(cluster_ids, repetitions, seed):
    """Whole-cluster multinomial resampling, expanded to observation weights."""
    ids, inverse = np.unique(cluster_ids, return_inverse=True)
    if not len(ids) or repetitions < 1:
        raise ValueError("Nonempty clusters and positive repetitions required")
    counts = np.random.default_rng(seed).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=repetitions)
    return counts[:, inverse]


def paired_cluster_contrasts(patient_template_means, repetitions, seed):
    """Percentile CIs of paired template means; rows are complete patients."""
    a = np.asarray(patient_template_means, float)
    if a.ndim != 2 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected a finite patient-by-template matrix")
    weights = cluster_weights(np.arange(len(a)), repetitions, seed)
    means = weights @ a / len(a)
    result = []
    for i in range(a.shape[1]):
        for j in range(i + 1, a.shape[1]):
            lo, hi = np.quantile(means[:, i] - means[:, j], [.025, .975])
            result.append((i, j, float((a[:, i] - a[:, j]).mean()), float(lo), float(hi)))
    return result
