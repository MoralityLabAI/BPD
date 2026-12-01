"""Independent exact checks of GF(3) elimination and categorical factor messages."""
import itertools,json,random
from fractions import Fraction
import torch
import mod3

def main():
    torch.set_num_threads(1)
    cases=0;max_err=0.;r=random.Random(3400000)
    for co in itertools.product((1,2),repeat=3):
        for arity in (2,3):
            c=co[:arity]+(0,)*(3-arity)
            for rhs in range(3):
                for _ in range(4):
                    ps=[]
                    for j in range(3):
                        a=[r.randint(1,8) for _ in range(3)] if j<arity else [1,0,0]
                        ps.append([Fraction(v,sum(a)) for v in a])
                    t=torch.tensor([[float(v) for v in p] for p in ps],dtype=torch.float64)
                    coeff=torch.tensor(c);q=torch.arange(3);v=t.gather(-1,coeff[:,None]*q%3);v=torch.where((coeff==0)[:,None],torch.tensor([1.,0.,0.],dtype=torch.float64),v)
                    a,b,d=v.unbind(0)
                    def conv(x,y):return sum(x[j]*torch.roll(y,j,-1) for j in range(3))
                    got=torch.stack((conv(b,d),conv(a,d),conv(a,b))).gather(-1,(rhs-coeff[:,None]*q)%3)
                    for j in range(arity):
                        others=[k for k in range(arity) if k!=j]
                        for x in range(3):
                            expected=Fraction(0)
                            for states in itertools.product(range(3),repeat=len(others)):
                                if (c[j]*x+sum(c[k]*s for k,s in zip(others,states)))%3==rhs:
                                    p=Fraction(1)
                                    for k,s in zip(others,states):p*=ps[k][s]
                                    expected+=p
                            err=abs(got[j,x].item()-float(expected));max_err=max(max_err,err);assert err<1e-12;cases+=1
    assert mod3.verify(2,[(0,2)],[([0,1],[2,1],0)])==[2,2]
    for anchors,rels in [([(0,0)],[]), ([(0,0),(1,1)],[([0,1],[1,1],0)])]:
        try:mod3.verify(2,anchors,rels)
        except AssertionError:pass
        else:raise AssertionError('invalid system accepted')
    print(json.dumps(dict(message_probability_cases=cases,max_abs_error=max_err,underdetermined_rejected=True,inconsistent_rejected=True),indent=2))
if __name__=='__main__':main()
