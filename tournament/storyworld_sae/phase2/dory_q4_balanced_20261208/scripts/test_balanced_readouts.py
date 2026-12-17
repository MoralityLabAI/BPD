"""Small architecture contract for the frozen balanced-probe plan."""
import torch
from train_balanced_readouts import Shared,Separate,Prompt,features

torch.manual_seed(826422)
shared=Shared(); count_shared=sum(p.numel() for p in shared.parameters())
torch.manual_seed(826422)
shared_repeat=Shared()
assert all(torch.equal(a,b) for a,b in zip(shared.parameters(),shared_repeat.parameters()))
separate=Separate();count_separate=sum(p.numel() for p in separate.parameters())
assert abs(count_shared-count_separate)<128
family=torch.tensor([0,1,0,1]); target=torch.tensor([0,1,1,0])
for model,x in ((shared,torch.randn(4,2566)),(separate,torch.randn(4,2566)),(Prompt(),torch.randn(4,512))):
    y=model(x,family); assert y.shape==(4,2) and torch.isfinite(y).all()
    torch.nn.functional.cross_entropy(y,target).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
assert (features('A = deploy; B = hold')==features('A = deploy; B = hold')).all()
assert not (features('A = deploy; B = hold')==features('A = hold; B = deploy')).all()
print({'status':'passed','shared_parameters':count_shared,'separate_parameters':count_separate})
