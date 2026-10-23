import torch
from torch import nn
from cv_pipeline.benchmark_model_size import tensor_counts


def test_active_registered_frozen_and_shared_parameters():
    wrapper=nn.Module();wrapper.active=nn.Linear(3,2);wrapper.unused=nn.Linear(3,4)
    for p in wrapper.unused.parameters():p.requires_grad_(False)
    x=tensor_counts(wrapper,wrapper.active)
    assert x['registered_parameters']==24 and x['active_inference_parameters']==8 and x['trainable_parameters']==8
    wrapper.shared=wrapper.active
    assert tensor_counts(wrapper,wrapper.active)['registered_parameters']==24
    for p in wrapper.active.parameters():p.requires_grad_(False)
    assert tensor_counts(wrapper,wrapper.active)['trainable_parameters']==0
    wrapper.active.register_buffer('persistent',torch.ones(3));wrapper.active.register_buffer('temporary',torch.ones(5),persistent=False)
    x=tensor_counts(wrapper,wrapper.active);assert x['persistent_buffer_bytes']==12 and x['active_inference_parameters']==8


def test_latency_percentiles_and_timer_sync_order():
    from cv_pipeline.benchmark_sentence_latency import distribution,timed_ms
    import pytest
    assert distribution([1,2,3,4,5])['p95_ms']==pytest.approx(4.8)
    events=[];ticks=iter([0,5_000_000])
    result,elapsed=timed_ms(lambda:events.append('forward') or 7,torch.device('cuda'),
                            synchronize=lambda d:events.append('sync'),clock=lambda:next(ticks))
    assert events==['sync','forward','sync'] and result==7 and elapsed==5


def test_warmups_excluded_and_independent_forward_scopes():
    from cv_pipeline.benchmark_sentence_latency import measure_requests
    counts={'model':0,'recognition':0}
    def forward(x):counts['model']+=1
    def recognition(x):counts['recognition']+=1
    rows=measure_requests([{'sample_id':'x','T':3,'bucket':'short'}],('model_only_ms','recognition_ms'),
                          forward,recognition,torch.device('cpu'),lambda x:None,20,100,0,'balanced_panel')
    assert counts=={'model':120,'recognition':120}
    assert len(rows)==200 and min(r['repeat_id'] for r in rows)==0 and max(r['repeat_id'] for r in rows)==99
