"""Native 15fps shared encoder and optional auxiliary heads."""
from torch import nn
from cv_pipeline.sequence import CTCSignRecognizer

class Recognizer(nn.Module):
    def __init__(self, architecture, classes, task, ablation, word_classes=0, model_args=None):
        super().__init__()
        args = {'input_size':465, 'dropout':.2}
        if architecture == 'bilstm':
            args.update(hidden_size=192,num_layers=2,bidirectional=True)
        elif architecture == 'tcn':
            args.update(hidden_size=192,num_layers=4,dilations=[1,2,4,8],
                        model_contract_version='sentence-tcn-ctc-v1')
        else:
            args.update(node_width=32,num_layers=3,dilations=[1,2,4],global_width=96,fusion_width=160,
                        model_contract_version='sms-stgcn-ctc-v1')
        args.update(model_args or {})
        if args['input_size'] != 465:
            raise ValueError('Expected canonical74 features with 465 values')
        self.recognizer = CTCSignRecognizer(architecture,args,classes)
        self.task = task
        width = self.recognizer.backbone.output_size
        self.quality = nn.Linear(1,width,bias=False) if ablation in ('quality','all') else None
        self.unknown = nn.Linear(width,1) if ablation in ('unknown','all') else None
        self.question = nn.Linear(width,1) if ablation in ('question','all') else None
        self.word = nn.Linear(width,classes if task=='word' else word_classes) if task=='word' or word_classes else None
        if task=='word':
            self.recognizer.ctc_head.requires_grad_(False)

    def forward(self, x, mask, quality, task=None):
        task = self.task if task is None else task
        hidden = self.recognizer.backbone.encode_sequence(x,mask)
        if self.quality is not None:
            hidden = hidden + self.quality(quality.unsqueeze(-1)) * mask.unsqueeze(-1)
        if task=='word':
            pooled = (hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            return self.word(pooled),None,None
        unknown = self.unknown(hidden).squeeze(-1) if self.unknown is not None else None
        if self.question is not None:
            face = ((x[:,:,338:358]>.5).sum(-1)>=8) & mask
            face_pool = (hidden*face.unsqueeze(-1)).sum(1)/face.sum(1,keepdim=True).clamp_min(1)
            question = self.question(face_pool).squeeze(-1)
        else:
            question = None
        return self.recognizer.ctc_head(hidden),unknown,question
