import unittest
import numpy as np
import pandas as pd
import torch
from scipy.optimize._numdiff import approx_derivative
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from analysis_code.cluster_statistics import weighted_rho, weighted_auc, cluster_weights, paired_cluster_contrasts
from analysis_code.reliability import statistics
from analysis_code.detection import CompiledDetections
from analysis_code.dino_maps import local_cosine_dissimilarity, null_adjusted_map
from analysis_code.dino_regions import bbox_patch_weights, spatial_summary, global_vector
from analysis_code.mixed_effects import Mixed, AdaptiveMixed

class Calculations(unittest.TestCase):
    def test_weighted_statistics_equal_repeated_observations(self):
        x=np.array([1.,2.,2.,4.,3.,3.]); y=np.array([0.,1.,1.,0.,1.,0.])
        w=np.array([[1,2,2,1,3,3],[0,1,1,2,1,1]],float)
        for i in range(len(w)):
            ix=np.repeat(np.arange(len(x)),w[i].astype(int))
            self.assertAlmostEqual(weighted_rho(x,y,w[i:i+1])[0],spearmanr(x[ix],y[ix]).statistic)
            self.assertAlmostEqual(weighted_auc(x,y,w[i:i+1])[0],roc_auc_score(y[ix],x[ix]))
    def test_cluster_pairing(self):
        w=cluster_weights([0,0,1,1,2,2],100,1)
        np.testing.assert_array_equal(w[:,::2],w[:,1::2])
        np.testing.assert_array_equal(w[:,::2].sum(1),np.full(100,3))
        np.testing.assert_allclose(paired_cluster_contrasts([[2,1],[3,2],[4,3]],100,1),[(0,1,1.,1.,1.)])
    def test_agreement(self):
        a=[0,0,1,1,1,0]; b=[0,1,1,1,0,0];t=np.zeros((2,2));np.add.at(t,(a,b),1)
        self.assertAlmostEqual(statistics(t)['kappa'],cohen_kappa_score(a,b))
        self.assertTrue(np.isnan(statistics(np.array([[5,0],[0,0]]))['kappa']))
    def test_detection_and_duplicate_false_positive(self):
        box={'bbox':[0,0,10,10],'category_id':1}
        record={'image_id':0,'patient_id':'synthetic','ground_truth':[box], 'predictions':[dict(box,score=.9)]}
        r=CompiledDetections([record],['synthetic']).evaluate()
        self.assertEqual((r['ap50'],r['recall'],r['fp']),(1.,1.,0.))
        record['predictions'].append(dict(box,score=.8))
        r=CompiledDetections([record],['synthetic']).evaluate()
        self.assertEqual((r['tp'],r['fp'],r['precision']),(1.,1.,.5))
    def test_maps_and_region_union(self):
        f=torch.nn.functional.normalize(torch.arange(150,dtype=torch.float32).reshape(2,3,5,5)+1,dim=1)
        m=local_cosine_dissimilarity(f,f,1).numpy()
        np.testing.assert_allclose(m,0,atol=1e-6)
        self.assertAlmostEqual(np.linalg.norm(global_vector(f)),1.,places=6)
        w=bbox_patch_weights([[0,0,2,2],[1,0,3,2]],(1,2),(4,2))
        np.testing.assert_allclose(w,[[1.,.5]])
        z=spatial_summary(np.zeros((1,2)),w,np.ones((1,2),bool),.1)
        self.assertIsNone(z['bbox_change_concentration'])
        np.testing.assert_array_equal(null_adjusted_map(np.array([[.1,.5]]),np.array([[True,False]]),.2),[[0,0]])
    def test_mixed_gradients(self):
        d=pd.DataFrame([dict(patient_id=g,prompt_variant_index=p,seed_trial_index=s,strict_success=(g+p+s)%2,target_score_r1=1+(g+p+s)%5,target_score_r2=1+(g+p+s+1)%5) for g in range(2) for p in range(3) for s in range(2)])
        for outcome in ['strict_success','target']:
            base=Mixed(d,outcome,5); adaptive=AdaptiveMixed(d,outcome,5);v=base.init()
            loss,gradient=base.fg(v)
            self.assertTrue(np.isfinite(loss));self.assertTrue(np.isfinite(gradient).all())
            numeric=approx_derivative(lambda x:base.fg(x)[0],v).ravel()
            np.testing.assert_allclose(gradient,numeric,atol=1e-6,rtol=1e-5)
            self.assertAlmostEqual(loss,adaptive.fg(v)[0])
            adaptive.capture=True;adaptive.fg(v);adaptive.proposal=adaptive.next_proposal;adaptive.capture=False
            loss,gradient=adaptive.fg(v)
            numeric=approx_derivative(lambda x:adaptive.fg(x)[0],v).ravel()
            np.testing.assert_allclose(gradient,numeric,atol=1e-6,rtol=1e-5)

if __name__=='__main__': unittest.main()
