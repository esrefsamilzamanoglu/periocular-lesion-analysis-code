import numpy as np
import torch

class Mixed:
    def __init__(self,d,outcome,nodes):
        d = d.sort_values(['patient_id', 'prompt_variant_index', 'seed_trial_index']).copy()
        sizes = d.groupby('patient_id').size()
        if len(sizes) == 0 or sizes.nunique() != 1:
            raise ValueError('Mixed models require equal-size nonempty patient clusters')
        if d.duplicated(['patient_id', 'prompt_variant_index', 'seed_trial_index']).any():
            raise ValueError('Duplicate patient/template/seed rows')
        if not d.prompt_variant_index.isin(range(9)).all() or not d.seed_trial_index.isin(range(3)).all():
            raise ValueError('Expected template indices 0..8 and seed indices 0..2')
        self.ngroups = len(sizes)
        self.noutputs = int(sizes.iloc[0])
        self.outcome=outcome;self.ordinal=outcome!='strict_success';self.nodes=nodes
        p=d.prompt_variant_index.to_numpy();s=d.seed_trial_index.to_numpy();n=len(d)
        x=np.column_stack([p==i for i in range(1,9)]+[s==i for i in [1,2]]).astype(float)
        if self.ordinal:
            # A second random intercept pairs the two ratings of each output.
            x=np.repeat(x[:,None,:],2,axis=1);x=np.concatenate([x,np.broadcast_to(np.array([0.,1.])[None,:,None],(n,2,1))],axis=-1)
            y=d[[outcome+'_score_r1',outcome+'_score_r2']].to_numpy().astype(int)-1
            self.y=torch.tensor(y.reshape(self.ngroups,self.noutputs,1,1,2), dtype=torch.long);self.x=torch.tensor(x.reshape(self.ngroups,self.noutputs,2,11), dtype=torch.float64); self.nbeta=11
        else:
            x=np.column_stack([np.ones(n),x]);self.x=torch.tensor(x.reshape(self.ngroups,self.noutputs,11), dtype=torch.float64);self.y=torch.tensor(d.strict_success.to_numpy().reshape(self.ngroups,self.noutputs,1),dtype=torch.float64);self.nbeta=11
        z,w=np.polynomial.hermite.hermgauss(nodes);self.z=torch.tensor(z*np.sqrt(2));self.lw=torch.tensor(np.log(w/np.sqrt(np.pi)))
    def losses(self,t):
        if not self.ordinal:
            eta=(self.x@t[:11])[...,None]+torch.exp(t[-1])*self.z
            ll=(self.y*torch.nn.functional.logsigmoid(eta)+(1-self.y)*torch.nn.functional.logsigmoid(-eta)).sum(1)
            return -torch.logsumexp(ll+self.lw,dim=-1)
        base=torch.einsum('gork,k->gor',self.x,t[:11])
        eta=base[:,:,None,None,:]+torch.exp(t[-2])*self.z[None,None,:,None,None]+torch.exp(t[-1])*self.z[None,None,None,:,None]
        cuts=torch.cat([t[11:12],t[11:12]+torch.cumsum(torch.nn.functional.softplus(t[12:15]),0)])
        # Stable log(CDF(upper)-CDF(lower)) for logistic link.
        yy=self.y;upper=cuts[torch.clamp(yy,max=3)]-eta;lower=cuts[torch.clamp(yy-1,min=0)]-eta
        inner=torch.nn.functional.logsigmoid(upper)+torch.nn.functional.logsigmoid(-lower)+torch.log(-torch.expm1(lower-upper).clamp(max=-1e-15))
        lp=torch.where(yy==0,torch.nn.functional.logsigmoid(upper),torch.where(yy==4,torch.nn.functional.logsigmoid(-lower),inner))
        peroutput=torch.logsumexp(lp.sum(-1)+self.lw[None,None,None,:],dim=-1)
        return -torch.logsumexp(peroutput.sum(1)+self.lw,dim=-1)
    def fg(self,v):
        t=torch.tensor(v,dtype=torch.float64,requires_grad=True);f=self.losses(t).sum();g=torch.autograd.grad(f,t)[0];return float(f.detach()),g.detach().numpy()
    def init(self):
        if self.ordinal:return np.r_[np.zeros(11),-1.5,np.repeat(.6,3),-.3,0.]
        return np.r_[-2.,np.zeros(10),-.3]
class AdaptiveMixed(Mixed):
    proposal=None
    def losses(self,t):
        sigma=torch.exp(t[-2] if self.ordinal else t[-1])
        if self.proposal is None:
            u=(sigma*self.z)[None,:].expand(self.ngroups,-1); lw=self.lw[None,:].expand(self.ngroups,-1)
        else:
            mu,sd=self.proposal;u=mu[:,None]+sd[:,None]*self.z
            lw=self.lw[None,:]-torch.log(sigma)+torch.log(sd[:,None])-.5*(u/sigma)**2+.5*self.z[None,:]**2
        if not self.ordinal:
            eta=(self.x@t[:11])[...,None]+u[:,None,:]
            ll=(self.y*torch.nn.functional.logsigmoid(eta)+(1-self.y)*torch.nn.functional.logsigmoid(-eta)).sum(1)
        else:
            base=torch.einsum('gork,k->gor',self.x,t[:11])
            eta=base[:,:,None,None,:]+u[:,None,:,None,None]+torch.exp(t[-1])*self.z[None,None,None,:,None]
            cuts=torch.cat([t[11:12],t[11:12]+torch.cumsum(torch.nn.functional.softplus(t[12:15]),0)])
            yy=self.y;upper=cuts[torch.clamp(yy,max=3)]-eta;lower=cuts[torch.clamp(yy-1,min=0)]-eta
            inner=torch.nn.functional.logsigmoid(upper)+torch.nn.functional.logsigmoid(-lower)+torch.log(-torch.expm1(lower-upper).clamp(max=-1e-15))
            lp=torch.where(yy==0,torch.nn.functional.logsigmoid(upper),torch.where(yy==4,torch.nn.functional.logsigmoid(-lower),inner))
            ll=torch.logsumexp(lp.sum(-1)+self.lw[None,None,None,:],dim=-1).sum(1)
        if getattr(self,'capture',False):
            with torch.no_grad():
                w=torch.softmax(ll+lw,dim=-1);mu=(w*u).sum(-1);sd=torch.sqrt((w*(u-mu[:,None])**2).sum(-1)).clamp(min=.1)
                self.next_proposal=(mu.detach(),sd.detach())
        return -torch.logsumexp(ll+lw,dim=-1)
