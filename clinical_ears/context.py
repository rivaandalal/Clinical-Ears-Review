"""Selected original YAMNet sigmoid indicators, without tuned decision cutoffs.

Indices verified against TensorFlow's official yamnet_class_map.csv. These
are research context, never replacements for missing labelled training data.
"""
import numpy as np

LABELS = {0:'Speech', 33:'Groan', 36:'Breathing', 37:'Wheeze', 38:'Snoring',
          39:'Gasp', 40:'Pant', 132:'Music', 406:'Mechanical fan',
          407:'Air conditioning', 507:'Noise', 514:'White noise', 518:'Television'}


def summarize_pretrained(frames):
    x=np.asarray(frames)
    if x.ndim!=2 or x.shape[1]!=521 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite framewise YAMNet scores with 521 columns')
    if np.any(x<0) or np.any(x>1):
        raise ValueError('YAMNet sigmoid indicators must be in [0,1]')
    return {name:float(x[:,index].max()) for index,name in LABELS.items()}
