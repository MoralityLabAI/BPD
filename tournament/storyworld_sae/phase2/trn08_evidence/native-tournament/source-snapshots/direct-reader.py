"""Bounded direct reads for the local packed expert safetensors shard.

The caller must validate the checkpoint hash. This avoids Windows mmap slices;
no checkpoint tensor is downloaded or changed.
"""
import json,math,struct
from pathlib import Path
import torch

class DirectSlice:
    def __init__(self,owner,key):self.owner=owner;self.key=key;self.entry=owner.header[key]
    def get_shape(self):return self.entry['shape']
    def __getitem__(self,index):
        if not isinstance(index,slice) or index.step not in (None,1):raise IndexError('only contiguous first-axis slices are supported')
        shape=self.entry['shape']; start,stop,step=index.indices(shape[0]);
        if stop<=start:raise IndexError('empty expert slice')
        dt=self.entry['dtype'];dtype,size={'F32':(torch.float32,4),'U8':(torch.uint8,1),'F8_E4M3':(torch.float8_e4m3fn,1)}[dt]
        row=math.prod(shape[1:])*size; begin,end=self.entry['data_offsets'];length=(stop-start)*row;offset=begin+start*row
        if offset+length>end:raise ValueError('slice outside tensor')
        self.owner.file.seek(self.owner.data_offset+offset);payload=bytearray(self.owner.file.read(length))
        if len(payload)!=length:raise IOError('short checkpoint read')
        return torch.frombuffer(payload,dtype=torch.uint8).view(dtype).reshape([stop-start,*shape[1:]])

class DirectWeights:
    def __init__(self,path):
        self.path=Path(path);self.file=self.path.open('rb');raw=self.file.read(8)
        if len(raw)!=8:raise ValueError('missing safetensors header')
        n=struct.unpack('<Q',raw)[0]
        if not 2<=n<=100_000_000:raise ValueError('invalid safetensors header size')
        self.header=json.loads(self.file.read(n));self.header.pop('__metadata__',None);self.data_offset=8+n;self.size=self.path.stat().st_size
        for key,e in self.header.items():
            lo,hi=e['data_offsets']
            if not 0<=lo<=hi<=self.size-self.data_offset:raise ValueError('invalid tensor offsets: '+key)
    def keys(self):return self.header.keys()
    def get_slice(self,key):
        if key not in self.header:raise KeyError(key)
        return DirectSlice(self,key)
    def close(self):self.file.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
