"""Exercise the pinned real Theta architecture with synthetic random weights, CPU only."""
import argparse,hashlib,importlib,json,os,subprocess,sys,types
from pathlib import Path
import torch
from torch import nn
from research.bpd_foundations.theta01 import probe

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('upstream',type=Path);p.add_argument('inputs',type=Path);p.add_argument('root',type=Path)
p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--lease-id');p.add_argument('--vramorama',type=Path)
args=p.parse_args()
args.lease_id=args.lease_id or os.environ.get('VRAMORAMA_LEASE')
if args.device=='cuda' and not (args.lease_id and args.vramorama):p.error('CUDA requires an actual lease and VRAMorama executable')
upstream=args.upstream.resolve();inputs=args.inputs.resolve();root=args.root.resolve()
head=subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
if head!='4c77ccff3332889664bd60f9fd81ff9ac7562998': raise ValueError('unexpected Theta source')
root.mkdir(parents=True,exist_ok=False)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';probe.configure()

# Import upstream architecture without installing optional HF/diffusers packages.
# LAPE_GUIDANCE is error text only; the actual signal preparation code is upstream.
theta=types.ModuleType('theta');theta.__path__=[str(upstream/'src'/'theta')];sys.modules['theta']=theta
lape_stub=types.ModuleType('theta.lape');lape_stub.LAPE_GUIDANCE='synthetic test only';sys.modules['theta.lape']=lape_stub
windowing=importlib.import_module('theta.windowing')
tokenizer=importlib.import_module('theta.tokenizer')
prompt=importlib.import_module('theta.prompt')
autoencoder=importlib.import_module('theta.model.autoencoder')

class SyntheticTheta(nn.Module):
    def __init__(self):
        super().__init__()
        transformer={'adaln_every_n_layers':1,'d_model':128,'nhead':1,'num_layers':1,'pos_columns':[1,2]}
        config={'condition_dim':128,'encoder':transformer,'decoder':{**transformer,'output_dim':256},
                'input_dim':256,'latent_dim':128,'sampler':{'prior':'NormalGaussian'}}
        signals={'description':{'conditioning':{'adaln':['decoder']},'dropout':.1},
                 'lape':{'conditioning':{'position_encoding_concat':['encoder','decoder']},'dropout':0.}}
        self.autoencoder=autoencoder.ThetaAutoEncoder.from_config(config,signals,{'description':512,'lape':512})
    def encode(self,*args,**kwargs):return self.autoencoder.batch_encode(*args,**kwargs)
    def decode(self,*args,**kwargs):return self.autoencoder.batch_decode(*args,**kwargs)

class SyntheticPipeline:
    """Adapter only: no checkpoint is loaded and every model weight is random."""
    def __init__(self):
        torch.manual_seed(4242);self.model=SyntheticTheta();self.tokenizer=tokenizer.ThetaTokenizer()
    @classmethod
    def from_pretrained(cls,path,**kwargs):
        if not kwargs.get('local_files_only'):raise ValueError('offline synthetic adapter only')
        return cls()
    def to(self,device):self.model.to(device);return self
    def prepare_state(self,state,lape):
        windows=windowing.make_windows(state,self.tokenizer,window_size=2048)
        prompt.attach_signals(windows,{'description':torch.zeros(512),'lape':lape},state,self.tokenizer,
                              {'description':512,'lape':512})
        return windows
theta.WeightSpacePipeline=SyntheticPipeline

# The marker is synthetic metadata, not a pretrained checkpoint.
fake=root/'synthetic-metadata';fake.mkdir()
marker=fake/'marker.txt';marker.write_text('random synthetic architecture; no checkpoint\n',encoding='utf8')
manifest=root/'metadata-manifest.json'
manifest.write_text(json.dumps({'files':[{'path':marker.name,'sha256':hashlib.sha256(marker.read_bytes()).hexdigest()}]})+'\n')
state=torch.load(inputs/'base.pt',weights_only=True,map_location='cpu')
gen=torch.Generator().manual_seed(3002)
vectors={k:torch.randn(512,generator=gen) for k in state}
lape_file=root/'synthetic-lape.pt';torch.save(vectors,lape_file)
out=root/'probe';out.mkdir()
(root/'scope.json').write_text(json.dumps({'evidence':'synthetic random Theta architecture',
    'device':args.device,
    'upstream_commit':head,'no_pretrained_checkpoint':True,'input_scope':'engineering-smoke roots only'},indent=2)+'\n')
probe.probe(out,inputs,fake,lape_file,manifest,torch.device(args.device),args.lease_id,args.vramorama)
print(json.dumps({'status':'PASS','scope':'synthetic random Theta architecture; not Theta-200M','device':args.device}))
