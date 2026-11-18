"""Memory-mapped features shared by training and evaluation."""
from pathlib import Path
import collections
import numpy as np
import torch
from torch.utils.data import Dataset
from cv_pipeline.sequence import collate_sentences

class Samples(Dataset):
    def __init__(self,rows,vocabulary):
        self.rows=rows
        self.vocabulary=vocabulary
        self.arrays={}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        directory=row['cache']
        if directory not in self.arrays:
            self.arrays[directory]=tuple(np.load(Path(directory)/name,mmap_mode='r')
                                         for name in ('features.npy','aux.npy'))
        features,aux=self.arrays[directory]
        selection=slice(row['start'],row['end'])
        labels=row['glosses']
        oov=[g for g in labels if g not in self.vocabulary]
        return {**row,'features':torch.from_numpy(features[selection].copy()),
                'frame_mask':torch.ones(row['frames'],dtype=torch.bool),
                'targets':torch.tensor([] if oov else [self.vocabulary[g] for g in labels],dtype=torch.long),
                'unknown':torch.from_numpy(aux[selection,0].copy()),
                'quality':torch.from_numpy(aux[selection,1].copy()),'oov':oov}


def collate(samples):
    batch=collate_sentences(samples)
    shape=batch['frame_mask'].shape
    batch['unknown']=torch.full(shape,-1.,dtype=torch.float32)
    batch['quality']=torch.zeros(shape)
    for index,sample in enumerate(samples):
        batch['unknown'][index,:sample['frames']]=sample['unknown']
        batch['quality'][index,:sample['frames']]=sample['quality']
    batch['questions']=torch.tensor([sample['question'] for sample in samples],dtype=torch.float32)
    batch['source_counts']=dict(collections.Counter(sample['source'] for sample in samples))
    return batch
