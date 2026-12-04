import numpy as np

def agreement(t):
    t=np.asarray(t,dtype=float);n=t.sum(axis=(-1,-2)); k=t.shape[-1];v=np.arange(k,dtype=float)
    a=t.sum(-1);b=t.sum(-2);diff=(v[:,None]-v[None,:])**2
    observed=(t*diff).sum((-1,-2))/n;expected=(a[..., :,None]*b[...,None,:]*diff).sum((-1,-2))/n**2
    out={'quadratic_weighted_kappa':1-observed/expected,'exact_agreement':np.trace(t,axis1=-2,axis2=-1)/n}
    if k==2:out['cohen_kappa']=out.pop('quadratic_weighted_kappa');return out
    out['within_one_agreement']=(t*(np.abs(v[:,None]-v[None,:])<=1)).sum((-1,-2))/n
    s1=(a*v).sum(-1);s2=(b*v).sum(-1);ss1=(a*v*v).sum(-1);ss2=(b*v*v).sum(-1);cross=(t*v[:,None]*v[None,:]).sum((-1,-2));grand=(s1+s2)/(2*n)
    mst=((ss1+ss2+2*cross)/2-2*n*grand**2)/(n-1)
    msr=n*((s1/n-grand)**2+(s2/n-grand)**2)
    mse=((ss1+ss2-2*cross)/2-msr)/(n-1)
    out['ICC_A_1']=(mst-mse)/(mst+mse+2*(msr-mse)/n)
    out['ICC_A_2']=(mst-mse)/(mst+(msr-mse)/n)
    return out
def statistics(t):
    t=np.asarray(t,float);n=t.sum((-1,-2));a=t[...,1,:].sum(-1);b=t[...,:,1].sum(-1);agree=(t[...,0,0]+t[...,1,1])/n;expected=(a*b+(n-a)*(n-b))/n**2
    with np.errstate(divide='ignore',invalid='ignore'):
        k=(agree-expected)/(1-expected);pa=2*t[...,1,1]/(2*t[...,1,1]+t[...,0,1]+t[...,1,0]);na=2*t[...,0,0]/(2*t[...,0,0]+t[...,0,1]+t[...,1,0])
    return {'kappa':k,'agreement':agree,'first_rater_prevalence':a/n,'second_rater_prevalence':b/n,'positive_agreement':pa,'negative_agreement':na}

def interval(v):
    v=np.asarray(v);finite=v[np.isfinite(v)];return ([float(x) for x in np.quantile(finite,[.025,.975])] if len(finite) else [None,None],int(len(v)-len(finite)))
