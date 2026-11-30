"""Exact logical-batch objective with bounded activation memory and RNG replay.

Evaluate physical chunks without a parameter graph; differentiate the complete
logical objective with respect to its predictions; replay those chunks with the
prediction adjoints. Corr/weights are never recomputed as physical-micro means.
"""
import torch

class PredictionReplay:
    def __init__(self,model,inputs,physical_micro,transform=None):
        self.model,self.inputs,self.micro=model,inputs,physical_micro
        self.transform=transform or (lambda x:x);self.device=inputs.device
        self.rng=[];chunks=[]
        with torch.no_grad():
            for start in range(0,len(inputs),physical_micro):
                self.rng.append(self.capture())
                chunks.append(self.transform(model(inputs[start:start+physical_micro])).detach())
        self.after=self.capture();self.pred=torch.cat(chunks).detach().requires_grad_()

    def capture(self):
        return (torch.get_rng_state(),torch.cuda.get_rng_state(self.device) if self.device.type=='cuda' else None)

    def restore(self,state):
        torch.set_rng_state(state[0])
        if state[1] is not None:torch.cuda.set_rng_state(state[1],self.device)

    def backward(self,objective,retain_graph=False):
        adjoint=torch.autograd.grad(objective,self.pred,retain_graph=retain_graph)[0].detach()
        try:
            for j,start in enumerate(range(0,len(self.inputs),self.micro)):
                self.restore(self.rng[j]);stop=start+self.micro
                prediction=self.transform(self.model(self.inputs[start:stop]))
                if not torch.equal(prediction.detach(),self.pred.detach()[start:stop]):
                    raise RuntimeError('Physical forward/RNG replay not exact')
                prediction.backward(adjoint[start:stop])
        finally:self.restore(self.after)

    def gradient_norm(self,objective):
        parameters=[p for p in self.model.parameters() if p.requires_grad]
        for p in parameters:p.grad=None
        self.backward(objective,retain_graph=True)
        value=float(torch.sqrt(sum((p.grad.detach().double().square().sum() for p in parameters if p.grad is not None),self.pred.new_zeros((),dtype=torch.float64))))
        for p in parameters:p.grad=None
        return value
