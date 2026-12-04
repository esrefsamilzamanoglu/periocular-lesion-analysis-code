

def summarize(data,label):
        result=data.groupby('prompt_variant_index').agg(n_outputs=('sample_id','size'),n_sources=('source_id','nunique'),
                    n_patients=('patient_id','nunique'),target_mean=('target_mean','mean'),preservation_mean=('preservation_mean','mean'),
                    mean_score=('mean_score','mean'),crop_rate=('final_crop','mean'),strict_success_rate=('strict_success','mean')).reset_index()
        result['crop_free_rate']=1-result.crop_rate
        result['strict_success_rank']=result.strict_success_rate.rank(method='min',ascending=False).astype(int)
        result['mean_score_rank']=result.mean_score.rank(method='min',ascending=False).astype(int)
        result['subset']=label;return result
