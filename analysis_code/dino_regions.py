import numpy as np

def union_area(rectangles):
    rects=[r for r in rectangles if r[2]>r[0] and r[3]>r[1]]
    xs=sorted({x for r in rects for x in [r[0],r[2]]});total=0.
    for a,b in zip(xs,xs[1:]):
        ys=sorted((r[1],r[3]) for r in rects if r[0]<b and r[2]>a)
        if not ys:continue
        lo,hi=ys[0];length=0.
        for c,d in ys[1:]:
            if c>hi:length+=hi-lo;lo,hi=c,d
            else:hi=max(hi,d)
        total+=(b-a)*(length+hi-lo)
    return total

def bbox_patch_weights(boxes,grid,source_size):
    """Exact rectangle-union/patch-cell intersection fractions, not center tests."""
    gh,gw=grid;sw,sh=source_size;weights=np.zeros(grid,np.float64)
    for y in range(gh):
        for x in range(gw):
            x0,x1=x*sw/gw,(x+1)*sw/gw;y0,y1=y*sh/gh,(y+1)*sh/gh
            clipped=[[max(x0,a),max(y0,b),min(x1,c),min(y1,d)] for a,b,c,d in boxes]
            weights[y,x]=union_area(clipped)/((x1-x0)*(y1-y0))
    return np.clip(weights,0,1)

def spatial_summary(distance,weights,valid,threshold):
    d=np.asarray(distance,float);v=np.asarray(valid,bool);w=np.asarray(weights,float)*v;outside=(1-weights)*v
    if d.shape!=w.shape or not np.isfinite(d[v]).all() or np.any(d[v]<0):raise ValueError('Invalid distance map')
    ni,no=w.sum(),outside.sum();total=d[v].sum();inside=float((w*d).sum());out=float((outside*d).sum())
    area=float(ni/v.sum()) if v.sum() else None
    c=inside/total if total>0 and ni>0 else None
    return {'inside_mean':inside/ni if ni>0 else None,'outside_mean':out/no if no>0 else None,
            'inside_minus_outside':inside/ni-out/no if ni>0 and no>0 else None,
            'bbox_change_concentration':c,'bbox_area_fraction':area,
            'enrichment':c/area if c is not None and area and area>0 else None,
            'inside_above_threshold_fraction':float((w*(d>threshold)).sum()/ni) if ni>0 else None,
            'outside_above_threshold_fraction':float((outside*(d>threshold)).sum()/no) if no>0 else None,
            'valid_patch_area':int(v.sum()),'bbox_patch_area':float(ni),'outside_patch_area':float(no),
            'undefined_reason':';'.join(x for x,yes in [('zero_total_change',total<=0),('zero_bbox_area',ni<=0),('zero_outside_area',no<=0),('no_valid_area',v.sum()==0)] if yes)}

def global_vector(features):
        import torch.nn.functional as F
        # Concatenation gives every layer equal weight; same rule for full and isolated ROI images.
        v=F.normalize(features.mean(dim=(-2,-1)),dim=1).flatten()
        return F.normalize(v,dim=0).detach().cpu().numpy().astype(np.float32)

def patch_mean(features):
        import torch.nn.functional as F
        return F.normalize(features.mean(dim=0),dim=0).detach().cpu().numpy().astype(np.float16)
