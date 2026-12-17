# Architecture excerpt from MoralityLabAI/BPD 7ee624416f8a2cf6a93a30ea56bcde94f6be5d2c.
# Only definitions used by local_followup.py; no checkpoint loading.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def rms_norm(x, eps=1e-5):
    orig = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(orig)

def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_rope(q,k,cos,sin):
    orig = q.dtype
    qf,kf = q.to(cos.dtype),k.to(cos.dtype)
    c,s = cos.unsqueeze(-2),sin.unsqueeze(-2)
    return ((qf*c)+(rotate_half(qf)*s)).to(orig), ((kf*c)+(rotate_half(kf)*s)).to(orig)

class TRMBlock(nn.Module):
    def __init__(self, hidden_size=512, num_heads=8, expansion=4, eps=1e-5):
        super().__init__()
        self.hidden_size=hidden_size
        self.num_heads=num_heads
        self.head_dim=hidden_size//num_heads
        self.eps=eps
        raw_inter=int(round(expansion*hidden_size*2.0/3.0))
        inter=((raw_inter+255)//256)*256 if hidden_size>=256 else hidden_size*3
        self.qkv_proj=nn.Linear(hidden_size,3*hidden_size,bias=False)
        self.o_proj=nn.Linear(hidden_size,hidden_size,bias=False)
        self.gate_up_proj=nn.Linear(hidden_size,2*inter,bias=False)
        self.down_proj=nn.Linear(inter,hidden_size,bias=False)
    def forward(self,h,cos,sin):
        b,s,d=h.shape
        q,k,v=[t.view(b,s,self.num_heads,self.head_dim) for t in self.qkv_proj(h).chunk(3,dim=-1)]
        q,k=apply_rope(q,k,cos,sin)
        attn=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2))
        attn=attn.transpose(1,2).reshape(b,s,d)
        h=rms_norm(h+self.o_proj(attn),self.eps)
        gate,up=self.gate_up_proj(h).chunk(2,dim=-1)
        h=rms_norm(h+self.down_proj(F.silu(gate)*up),self.eps)
        return h

class PureSudokuTRM(nn.Module):
    def __init__(self,hidden_size=512,num_heads=8,l_layers=2,h_cycles=3,l_cycles=6,puzzle_emb_len=16,seq_len=81):
        super().__init__()
        self.hidden_size=hidden_size
        self.h_cycles=h_cycles
        self.l_cycles=l_cycles
        self.puzzle_emb_len=puzzle_emb_len
        self.seq_len=seq_len
        self.total_len=puzzle_emb_len+seq_len
        self.register_buffer('H_init',torch.zeros(hidden_size))
        self.register_buffer('L_init',torch.zeros(hidden_size))
        self.embed_tokens=nn.Embedding(11,hidden_size)
        self.register_buffer('puzzle_weight',torch.zeros(1,hidden_size))
        self.layers=nn.ModuleList([TRMBlock(hidden_size,num_heads) for _ in range(l_layers)])
        self.lm_head=nn.Linear(hidden_size,11,bias=False)
        self.q_head=nn.Linear(hidden_size,2,bias=True)
        head_dim=hidden_size//num_heads
        inv_freq=1.0/(10000.0**(torch.arange(0,head_dim,2,dtype=torch.float32)/head_dim))
        freqs=torch.outer(torch.arange(self.total_len,dtype=torch.float32),inv_freq)
        emb=torch.cat((freqs,freqs),dim=-1)
        self.register_buffer('cos',emb.cos(),persistent=False)
        self.register_buffer('sin',emb.sin(),persistent=False)
    def encode_inputs(self,inputs):
        b=inputs.shape[0]
        dt=self.embed_tokens.weight.dtype
        emb=self.embed_tokens(inputs)
        puz=F.pad(self.puzzle_weight.to(dt),(0,(self.puzzle_emb_len-1)*self.hidden_size))
        puz=puz.view(1,self.puzzle_emb_len,self.hidden_size).expand(b,-1,-1)
        return math.sqrt(self.hidden_size)*torch.cat([puz,emb],dim=1)
    def init_states(self,batch_size):
        dt=self.embed_tokens.weight.dtype
        dev=self.embed_tokens.weight.device
        zh=self.H_init.to(device=dev,dtype=dt).view(1,1,-1).expand(batch_size,self.total_len,-1).clone()
        zl=self.L_init.to(device=dev,dtype=dt).view(1,1,-1).expand(batch_size,self.total_len,-1).clone()
        return zh,zl
    def run_l_level(self,state,injection):
        h=state+injection
        for blk in self.layers:
            h=blk(h,self.cos,self.sin)
        return h
    def act_step(self,z_h,z_l,x_emb,grad_last_only=False):
        ambient_grad=torch.is_grad_enabled()
        for hc in range(self.h_cycles):
            use_grad=ambient_grad and (not grad_last_only or hc==self.h_cycles-1)
            with torch.set_grad_enabled(use_grad):
                for _ in range(self.l_cycles):
                    z_l=self.run_l_level(z_l,z_h+x_emb)
                z_h=self.run_l_level(z_h,z_l)
        return z_h,z_l
    def digit_logits(self,z_h):
        return self.lm_head(z_h)[:,self.puzzle_emb_len:,2:11].float()

def encode_questions(questions,device):
    return torch.tensor([[1 if ch=='.' else int(ch)+1 for ch in q] for q in questions],dtype=torch.long,device=device)
