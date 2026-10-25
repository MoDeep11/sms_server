import pytest
from cv_pipeline.sentence_metrics import aligned_quality,quality_scopes

def test_hand_oracle():
    x=aligned_quality([['A','B','A'],['B','C'],['A']],[['A','C','A'],['B'],['A','C']],['A','B','C'])
    assert x['aligned_token_macro_f1_ref_supported']==pytest.approx(5/9)
    assert x['wer']==.5
    assert [x[g] for g in ['substitutions','deletions','insertions']]==[1,1,1]
    assert x['per_gloss']['C']['fp']==2

def test_tie_and_repetitions():
    x=aligned_quality([['A','B']],[['B','A']],['A','B'])
    assert x['substitutions']==2 and x['aligned_token_macro_f1_ref_supported']==0
    assert aligned_quality([['A','A']],[['A','A']],['A'])['per_gloss']['A']['tp']==2

def test_zero_support_and_insertions():
    x=aligned_quality([['A']],[['A']],['A','B','C'])
    assert x['aligned_token_macro_f1_ref_supported']==1
    assert x['aligned_token_macro_f1_fixed_vocabulary_zero']==pytest.approx(1/3)
    assert x['per_gloss']['B']['f1'] is None
    assert aligned_quality([['A']],[['A','B','B','B']],['A','B'])['wer']==3
    assert aligned_quality([['A','B']],[[]],['A','B'])['aligned_token_macro_f1_ref_supported']==0

def test_empty_scope():
    x=aligned_quality([],[],['A']);assert x['wer'] is None and x['status']=='no_evaluable_samples'

def test_oov_to_known_preserves_false_positive():
    x=aligned_quality([['OOV']],[['A']],['A']);assert x['per_gloss']['A']['fp']==1
    rows=[dict(sample_id='x',reference_glosses=['A'],predicted_glosses=['A'])]
    assert quality_scopes(rows,['A'])['closed_multi']['wer'] is None
