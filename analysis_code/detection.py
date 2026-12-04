"""Deterministic detection metrics and paired patient-cluster bootstrap.

Boxes use COCO xywh pixels. AP uses 101-point interpolated precision, IoUs
0.50:0.05:0.95, all object sizes and at most 500 exported detections/image.
No ignored/crowd annotations are supported by this lesion-positive cohort.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np

def require(condition, message):
    if not condition:
        raise ValueError(message)

IOUS = np.round(np.arange(.5, .951, .05), 2)
RECALL_GRID = np.linspace(0,1,101)


def iou_matrix(pred, gt):
    a, b = np.asarray(pred, float).reshape(-1,4), np.asarray(gt,float).reshape(-1,4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, :2]+a[:, None, 2:], b[None, :, :2]+b[None, :, 2:])
    intersection = np.maximum(rb-lt,0).prod(axis=2)
    union = a[:,2:].prod(axis=1)[:,None]+b[:,2:].prod(axis=1)[None,:]-intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union>0)


def greedy_matches(pred, gt, class_aware=True):
    """Descending confidence, input index ties; highest IoU unmatched GT,
    lowest annotation index on IoU ties. Wrong class is FP plus unmatched FN.
    Score ties are admitted together on FROC/PR curves.
    """
    order = sorted(range(len(pred)), key=lambda i:(-pred[i]["score"],i))
    pred = [pred[i] for i in order]
    overlaps = iou_matrix([p["bbox"] for p in pred], [g["bbox"] for g in gt])
    match = np.zeros((len(pred),len(IOUS)),dtype=np.uint8)
    for j, threshold in enumerate(IOUS):
        used = set()
        for i,p in enumerate(pred):
            candidates = [k for k,g in enumerate(gt) if k not in used and (not class_aware or p["category_id"]==g["category_id"]) and overlaps[i,k]>=threshold]
            if candidates:
                k = min(candidates, key=lambda k:(-overlaps[i,k],k))
                used.add(k)
                match[i,j]=1
    return pred, match


class CompiledDetections:
    """Per-image matching is invariant under patient resampling and is cached.

    Multiplicity weights exactly repeat all images, GT objects and predictions
    of a patient. Ranking, PR/FROC, AP and operating points are recomputed for
    every replicate; fitted models and validation thresholds remain fixed.
    """
    def __init__(self, records, patient_ids, category=None, class_aware=True, max_dets=500):
        self.patient_ids = list(patient_ids)
        pindex = {p:i for i,p in enumerate(patient_ids)}
        self.gt = np.zeros(len(patient_ids),int)
        self.images = np.zeros(len(patient_ids),int)
        all_rows = []
        require(len({r["image_id"] for r in records}) == len(records), "Duplicate evaluation photographs")
        for r in sorted(records,key=lambda r:r["image_id"]):
            pi = pindex[r["patient_id"]]
            self.images[pi]+=1
            gt = [g for g in r["ground_truth"] if category is None or g["category_id"] == category]
            # Cap precedes class filtering, matching the published export contract.
            pred = sorted(r["predictions"],key=lambda p:-p["score"])[:max_dets]
            pred = [p for p in pred if category is None or p["category_id"] == category]
            require(all(np.isfinite(p["score"]) and 0 <= p["score"] <= 1 for p in pred), "Invalid prediction score")
            require(all(np.isfinite(p["bbox"]).all() and p["bbox"][2] >= 0 and p["bbox"][3] >= 0 for p in pred+gt), "Invalid prediction/GT boxes")
            self.gt[pi]+=len(gt)
            pred, matches = greedy_matches(pred,gt,class_aware)
            for p,m in zip(pred,matches):
                all_rows.append((p["score"],pi,m,r.get("prospective_thresholds",{})))
        all_rows.sort(key=lambda r:-r[0])  # stable image/box order on score ties
        self.scores = np.array([r[0] for r in all_rows],float)
        self.patient = np.array([r[1] for r in all_rows],int)
        self.matches = np.array([r[2] for r in all_rows],dtype=np.uint8).reshape(-1,len(IOUS))
        self.ends = np.r_[np.flatnonzero(np.diff(self.scores)!=0),len(self.scores)-1] if len(self.scores) else np.array([],int)
        # AP's precision envelope can improve only at a true-positive rank.
        # FROC target sensitivity can first be attained only in a score block
        # containing a TP. Retain those ranks plus their complete tied blocks;
        # count EVERY intervening false positive by patient, with no truncation.
        tp_indices=np.flatnonzero(self.matches.any(axis=1))
        tp_block_ends=self.ends[np.searchsorted(self.ends,tp_indices)] if len(tp_indices) else np.array([],int)
        self.summary_indices=np.union1d(tp_indices,tp_block_ends)
        self.summary_ends=np.searchsorted(self.summary_indices,np.unique(tp_block_ends))
        self.summary_counts=np.zeros((len(self.summary_indices),len(patient_ids)),dtype=np.float64)
        for pi in range(len(patient_ids)):
            ranks=np.flatnonzero(self.patient==pi)
            self.summary_counts[:,pi]=np.searchsorted(ranks,self.summary_indices,side="right")
        self.fixed_tp=np.bincount(self.patient[self.scores>=.5],weights=self.matches[self.scores>=.5,0],minlength=len(patient_ids))
        self.fixed_total=np.bincount(self.patient[self.scores>=.5],minlength=len(patient_ids))
        self.prospective = {}
        self.prospective_complete = {}
        self.prospective_counts = {}
        prefix = "localization" if not class_aware else "detection"
        for target in (80,90):
            key = f"{prefix}/{target}"
            self.prospective_complete[target] = np.array([all(r.get("prospective_thresholds",{}).get(key) is not None for r in records if r["patient_id"]==p) for p in patient_ids])
            self.prospective[target] = np.array([r[0]>=r[3].get(key,2) if r[3].get(key) is not None else False for r in all_rows], dtype=bool)
            mask=self.prospective[target]
            self.prospective_counts[target]=(np.bincount(self.patient[mask],weights=self.matches[mask,0],minlength=len(patient_ids)),
                                             np.bincount(self.patient[mask],minlength=len(patient_ids)))

    def evaluate(self, weights=None, threshold=.5, curves=False):
        if weights is None:
            weights=np.ones(len(self.patient_ids),int)
        weights=np.asarray(weights)
        require(weights.shape==(len(self.patient_ids),) and np.all(weights>=0), "Invalid patient multiplicities")
        nimages=float(weights@self.images)
        ngt=float(weights@self.gt)
        require(nimages>0, "Empty evaluation cohort")
        if curves:
            scores,ends=self.scores,self.ends
            dw=weights[self.patient]
            tp=np.cumsum(self.matches*dw[:,None],axis=0,dtype=float)
            total=np.cumsum(dw,dtype=float)
        else:
            idx=self.summary_indices
            scores,ends=self.scores[idx],self.summary_ends
            dw=weights[self.patient[idx]]
            tp=np.cumsum(self.matches[idx]*dw[:,None],axis=0,dtype=float)
            total=np.einsum("ij,j->i",self.summary_counts,weights,optimize=False)
        fp=total[:,None]-tp
        recall=tp/ngt if ngt else np.zeros_like(tp)
        precision=np.divide(tp,total[:,None],out=np.zeros_like(tp),where=total[:,None]>0)
        ap=[]
        for j in range(len(IOUS)):
            if ngt==0:
                ap.append(None)
            elif not len(tp):
                ap.append(0.)
            else:
                envelope=np.maximum.accumulate(precision[::-1,j])[::-1]
                idx=np.searchsorted(recall[:,j],RECALL_GRID,side="left")
                ap.append(float(np.r_[envelope,0][idx].mean()))
        if threshold==.5:
            t=float(self.fixed_tp@weights)
            f=float(self.fixed_total@weights-t)
        else:
            keep=self.scores>=threshold
            t=float(np.sum(self.matches[keep,0]*weights[self.patient[keep]]))
            f=float(np.sum(weights[self.patient[keep]])-t)
        p=t/(t+f) if t+f else 0.
        r=t/ngt if ngt else None
        out={"ap50":ap[0],"map50_95":float(np.mean(ap)) if ngt else None,
             "precision":p,"recall":r,"f1":2*p*r/(p+r) if r is not None and p+r else (None if r is None else 0.),
             "tp":t,"fp":f,"fn":ngt-t,"fp_per_image":f/nimages,
             "images":nimages,"objects":ngt}
        # Empirical FROC uses entire tied-score blocks and never interpolates.
        for target in (80,90):
            possible=ends[recall[ends,0]>=target/100] if ngt else []
            idx=possible[0] if len(possible) else None
            out[f"fp_per_image_at_{target}_retrospective"]=float(fp[idx,0]/nimages) if idx is not None else None
            out[f"sensitivity_at_{target}_retrospective"]=float(recall[idx,0]) if idx is not None else None
            out[f"threshold_at_{target}_retrospective"]=float(scores[idx]) if idx is not None else None
            complete=np.all(self.prospective_complete[target][weights>0])
            pc=self.prospective_counts[target]
            pt=float(pc[0]@weights)
            pf=float(pc[1]@weights-pt)
            out[f"fp_per_image_validation_target_{target}"]=pf/nimages if complete else None
            out[f"sensitivity_validation_target_{target}"]=pt/ngt if complete and ngt else None
        if curves:
            out["curve"]={"threshold":[None]+self.scores[self.ends].tolist(),
                          "recall":[0.]+recall[self.ends,0].tolist(),
                          "precision":[1.]+precision[self.ends,0].tolist(),
                          "fp_per_image":[0.]+(fp[self.ends,0]/nimages).tolist()}
        return out


class MetricBundle:
    def __init__(self, records, patient_ids):
        self.parts={"localization":CompiledDetections(records,patient_ids,class_aware=False),
                    "detection":CompiledDetections(records,patient_ids),
                    "benign":CompiledDetections(records,patient_ids,category=1),
                    "malignant":CompiledDetections(records,patient_ids,category=2)}

    def evaluate(self, weights=None, curves=False):
        parts={k:p.evaluate(weights,curves=curves) for k,p in self.parts.items()}
        # Class-aware mAP is macro mean of per-class AP, not micro pooled AP.
        for metric in ("ap50","map50_95"):
            v=[parts[c][metric] for c in ("benign","malignant")]
            parts["detection"][metric]=float(np.mean(v)) if all(x is not None for x in v) else None
        return {f"{k}/{m}":v for k,p in parts.items() for m,v in p.items()}


def validation_thresholds(records):
    patients=sorted({r["patient_id"] for r in records})
    values=MetricBundle(records,patients).evaluate()
    return {f"{mode}/{target}":values[f"{mode}/threshold_at_{target}_retrospective"] for mode in ("localization","detection") for target in (80,90)}


def finite_mean(values):
    return float(np.mean(values)) if len(values) and all(v is not None and np.isfinite(v) for v in values) else None


def paired_summary(values):
    values=np.array([np.nan if v is None else v for v in values],float)
    if not len(values) or not np.isfinite(values).all():
        return {k:None for k in ("mean_difference","sd_difference","median_difference","iqr_difference","standardized_paired_difference_descriptive")}
    sd=float(values.std(ddof=1)) if len(values)>1 else 0.
    return {"mean_difference":float(values.mean()),"sd_difference":sd,
            "median_difference":float(np.median(values)),"iqr_difference":float(np.percentile(values,75)-np.percentile(values,25)),
            "standardized_paired_difference_descriptive":float(values.mean()/sd) if sd else None}


def bootstrap_bundles(bundles, patient_ids, replicates=10000, seed=20261204, progress=None):
    """bundles[(repetition, training_seed, arm)] covers the SAME complete OOF cohort.
    Each replicate uses one patient draw across all cells, then equally averages
    metrics across repetition/seed cells. No seeds/repetitions become patients.
    """
    require(replicates>=10000, "At least 10,000 cluster bootstrap replicates")
    cells=sorted({(r,s) for r,s,a in bundles})
    require(set(bundles)=={(r,s,a) for r,s in cells for a in ("A","B","C")}, "Incomplete paired arm cells")
    require(all(b.parts["localization"].patient_ids==list(patient_ids) for b in bundles.values()), "Patient order differs")
    require(all(np.all(b.parts["localization"].images>0) for b in bundles.values()), "Incomplete OOF cohort")
    observed={key:b.evaluate() for key,b in bundles.items()}
    metric_keys=[k for k in next(iter(observed.values())) if "/threshold_" not in k and not k.endswith(("/images","/objects"))]
    aggregate={a:{m:finite_mean([observed[(r,s,a)][m] for r,s in cells]) for m in metric_keys} for a in ("A","B","C")}
    samples={a:np.full((replicates,len(metric_keys)),np.nan) for a in ("A","B","C")}
    rng=np.random.default_rng(seed)
    n=len(patient_ids)
    for i in range(replicates):
        multiplicities=np.bincount(rng.integers(n,size=n),minlength=n)
        metrics={key:b.evaluate(multiplicities) for key,b in bundles.items()}
        for a in samples:
            for j,m in enumerate(metric_keys):
                val=finite_mean([metrics[(r,s,a)][m] for r,s in cells])
                if val is not None:
                    samples[a][i,j]=val
        if progress and ((i+1)%100==0 or i==0):
            progress(i+1,replicates)
    intervals=[]
    for label,arr in {**samples, **{f"{a}-{b}":samples[a]-samples[b] for a,b in (("C","B"),("C","A"),("B","A"))}}.items():
        for j,m in enumerate(metric_keys):
            col=arr[:,j]
            finite=np.isfinite(col)
            # Do not silently condition CI on attainable resamples.
            lo,hi=np.percentile(col,[2.5,97.5]) if finite.all() else (None,None)
            if "-" in label:
                a,b=label.split("-")
                point=aggregate[a][m]-aggregate[b][m] if aggregate[a][m] is not None and aggregate[b][m] is not None else None
            else:
                point=aggregate[label][m]
            intervals.append({"comparison_or_arm":label,"metric":m,"estimate":point,
                              "ci_low":float(lo) if lo is not None else None,"ci_high":float(hi) if hi is not None else None,
                              "valid_replicates":int(finite.sum()),"replicates":replicates,
                              "status":"available" if finite.all() else "not_attainable_in_all_resamples"})
    return {"aggregate":aggregate,"intervals":intervals,"metric_keys":metric_keys},samples,observed
