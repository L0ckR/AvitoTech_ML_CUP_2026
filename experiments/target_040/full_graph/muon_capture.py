"""Replay the original PyTorch Muon kernels at constant LR using persistent gradient inputs."""
import sys

import torch


class PlateauMuon:
    def __init__(self, optimizer, plateau_lr=.002):
        self.optimizer = optimizer
        self.plateau_lr = plateau_lr
        self.original = optimizer.step
        self.stream = torch.cuda.Stream()
        self.reset()

    def reset(self):
        self.graph = None
        self.inputs = []
        self.identity = None
        self.warmed = 0

    @torch.no_grad()
    def step(self, closure=None):
        groups = self.optimizer.param_groups
        if closure is not None or len(groups) != 1 or groups[0]["lr"] != self.plateau_lr:
            return self.original(closure)
        pg = groups[0]
        params = [p for p in pg["params"] if p.grad is not None]
        if not params:
            return self.original()
        current = torch.cuda.current_stream()
        if self.warmed < 3:
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                self.original()
            current.wait_stream(self.stream)
            self.warmed += 1
            return
        bufs = [self.optimizer.state[p]["momentum_buffer"] for p in params]
        keys = ("lr","weight_decay","momentum","nesterov","ns_coefficients","ns_steps","eps","adjust_lr_fn")
        options = {k:pg[k] for k in keys}
        identity = (tuple(id(p) for p in params),tuple(id(b) for b in bufs),tuple(options.values()))
        if identity != self.identity:
            self.graph = torch.cuda.CUDAGraph()
            self.inputs = [torch.empty_like(p.grad) for p in params]
            fn = sys.modules[type(self.optimizer).__module__]._single_tensor_muon
            with torch.cuda.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
                fn(params,self.inputs,bufs,**options,has_complex=False)
            self.identity = identity
        torch._foreach_copy_(self.inputs,[p.grad for p in params])
        self.graph.replay()

