# ==========================================================
# (a) Loss vs communication rounds — θ̂(Φ,w,α)
# Algos: CHOCO-SGD (No-Comp), CHOCO-SGD (Top-k), CHOCO-SGD (Sign), DMTFL-SPARQ, VanillaSGD
# One round = B local minibatches/client + one comm step (fair)
# ==========================================================

import math, random, numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# ----------------- Repro -----------------
def set_seed(s=7):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(7)

# ----------------- Data -----------------
class MCData:
    def __init__(self, K=10, d=25, n_per=2500, relatedness=0.7, noise=0.15, seed=9):
        rs = np.random.RandomState(seed)
        self.K, self.d = K, d
        w0 = rs.randn(d)
        self.X, self.y = [], []
        for k in range(K):
            wk = relatedness*w0 + (1-relatedness)*rs.randn(d)
            Xk = rs.randn(n_per, d).astype(np.float32)
            Xk = (Xk - Xk.mean(0)) / (Xk.std(0) + 1e-6)
            z  = Xk @ wk + noise*rs.randn(n_per)
            p  = 1/(1+np.exp(-z))
            yk = (rs.rand(n_per) < p).astype(np.float32)
            self.X.append(torch.tensor(Xk)); self.y.append(torch.tensor(yk))
    def loader(self, k, bs=128, shuffle=True):
        return DataLoader(TensorDataset(self.X[k], self.y[k]), batch_size=bs, shuffle=shuffle)

# ----------------- Model & Loss -----------------
def make_model(d):
    m = nn.Linear(d, 1)
    nn.init.normal_(m.weight, std=0.05); nn.init.zeros_(m.bias)
    return m
def bce_logits(): return nn.BCEWithLogitsLoss()
crit_sum = nn.BCEWithLogitsLoss(reduction="sum")

# ----------------- Graph (Fully Connected Metropolis) -----------------
def fully_connected(K): return {k: [j for j in range(K) if j != k] for k in range(K)}
def metropolis(neigh, K):
    deg = {k: len(neigh[k]) for k in range(K)}
    W = np.zeros((K, K), dtype=float)
    for i in range(K):
        for j in neigh[i]:
            w = 1.0/(1+max(deg[i], deg[j]))
            W[i,j] = w; W[j,i] = w
    for i in range(K):
        W[i,i] = 1.0 - (W[i].sum() - W[i,i])
    return W

# ----------------- Compressors -----------------
def topk_compress(vec: torch.Tensor, k: int):
    f = vec.view(-1); k = max(1, min(k, f.numel()))
    idx = torch.topk(f.abs(), k, sorted=False).indices
    vals = f[idx]
    return {"kind":"topk", "idx": idx.cpu(), "vals": vals.cpu(), "n": f.numel()}
def topk_decompress(pkt, device, shape):
    out = torch.zeros(pkt["n"], device=device)
    out[pkt["idx"].to(device).long()] = pkt["vals"].to(device)
    return out.view(shape)

def sign_compress(vec: torch.Tensor):
    f = vec.view(-1)
    scale = f.norm(p=1) / (f.numel() + 1e-12)
    codes = (f >= 0).to(torch.uint8)
    return {"kind":"sign", "codes": codes.cpu(), "scale": float(scale), "n": f.numel()}
def sign_decompress(pkt, device, shape):
    signs = pkt["codes"].to(device).float()*2 - 1
    return (signs * pkt["scale"]).view(shape)

def none_compress(vec: torch.Tensor):
    return {"kind":"none", "vec": vec.detach().cpu(), "n": vec.numel()}
def none_decompress(pkt, device, shape):
    return pkt["vec"].to(device).view(shape)

def compress(vec, kind="topk", k=None):
    if kind=="sign": return sign_compress(vec)
    if kind=="none": return none_compress(vec)
    return topk_compress(vec, k)
def decompress(pkt, device, shape):
    if pkt["kind"]=="sign": return sign_decompress(pkt, device, shape)
    if pkt["kind"]=="none": return none_decompress(pkt, device, shape)
    return topk_decompress(pkt, device, shape)

# ----------------- Helpers -----------------
def pack_model(m: nn.Module):
    return torch.cat([p.data.view(-1) for p in m.parameters()]).clone()
def unpack_into(vec: torch.Tensor, m: nn.Module):
    off=0
    with torch.no_grad():
        for p in m.parameters():
            n=p.numel(); p.data.copy_(vec[off:off+n].view_as(p.data)); off+=n
def ensure_iters(state, data: MCData, bs):
    if "iters" not in state:
        state["iters"] = {i: iter(data.loader(i, bs, True)) for i in range(data.K)}
    return state["iters"]
def sgd_on_minibatches(m, opt, it, B, clip=3.0):
    c=bce_logits()
    for _ in range(B):
        try: X,y = next(it)
        except StopIteration: return False
        opt.zero_grad(); loss=c(m(X).squeeze(), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), clip); opt.step()
    return True

# ----------------- θ̂(Φ,w,α) -----------------
@torch.no_grad()
def Lhat_b_of_phi_i(models, data, b, i, bs=512):
    m=models[i]; m.eval()
    tot,n=0.0,0
    for X,y in data.loader(b, bs, False):
        tot += crit_sum(m(X).squeeze(), y).item(); n += len(y)
    return tot/max(1,n)

@torch.no_grad()
def compute_alpha(models, data, tau=10.0):
    K=data.K
    self_loss=np.array([Lhat_b_of_phi_i(models, data, b, b) for b in range(K)])
    A=np.zeros((K,K))
    for b in range(K):
        v=np.abs(self_loss[b]-self_loss)
        s=np.exp(-tau*(v - v.min())); s/=s.sum()+1e-12
        A[b]=s
    return A

@torch.no_grad()
def compute_w(models, data, A, rho=10.0):
    K=data.K
    base=np.zeros(K)
    for b in range(K):
        base[b]=sum(A[b,i]*Lhat_b_of_phi_i(models, data, b, i) for i in range(K))
    logits=rho*(base - base.min()); w=np.exp(logits); w/=w.sum()+1e-12
    return w, base

@torch.no_grad()
def theta_hat(models, data, w, A):
    K=data.K; out=0.0
    for b in range(K):
        inner=sum(A[b,i]*Lhat_b_of_phi_i(models, data, b, i) for i in range(K))
        out += w[b]*inner
    return out

def eval_theta(models, data):
    A = compute_alpha(models, data, tau=10.0)
    w,_ = compute_w(models, data, A, rho=10.0)
    return theta_hat(models, data, w, A)

# ----------------- Algorithms -----------------
class CHOCO_SGD:
    """CHOCO-SGD with compressor: 'topk', 'sign', or 'none'."""
    def __init__(self, models, opts, data, W, bs=128, B=10, eta0=0.025, gamma=0.28,
                 compressor="topk", k_frac=0.9):
        self.models,self.opts,self.data = models,opts,data
        self.W = W; self.bs,self.B = bs,B
        self.eta0,self.gamma = eta0,gamma
        self.compressor = compressor
        self.K = len(models)
        self.d = sum(p.numel() for p in models[0].parameters())
        self.k = max(1, int(k_frac*self.d))
        self.state={"iters": {i: iter(data.loader(i, bs, True)) for i in range(self.K)}}
        self.mem=[pack_model(m) for m in models]  # v_i = x_i^0
    def step(self, t):
        iters=self.state["iters"]; eta=self.eta0/math.sqrt(max(1,t))
        # local SGD
        for i in range(self.K):
            m,opt=self.models[i],self.opts[i]
            for g in opt.param_groups: g["lr"]=eta
            ok=sgd_on_minibatches(m,opt,iters[i],self.B)
            if not ok:
                iters[i]=iter(self.data.loader(i,self.bs,True))
                sgd_on_minibatches(m,opt,iters[i],self.B)
        # memory update
        for i in range(self.K):
            xi=pack_model(self.models[i]); diff=xi - self.mem[i]
            pkt=compress(diff, self.compressor, self.k)
            inc=decompress(pkt, self.mem[i].device, self.mem[i].shape)
            self.mem[i] = self.mem[i] + inc
        # consensus on memories
        V=torch.stack(self.mem)
        for i in range(self.K):
            mix=sum(self.W[i,j]*V[j] for j in range(self.K))
            xi=pack_model(self.models[i])
            new=xi + self.gamma*(mix - self.mem[i])
            unpack_into(new, self.models[i])

class DMTFL_SPARQ:
    """Event-triggered + compressed + consensus (Top-k)."""
    def __init__(self, models, opts, data, W, bs=128, B=10, eta0=0.025,
                 H=1, c0=5e-7, eps=0.6, k_frac=0.9, gamma=None):
        self.models,self.opts,self.data = models,opts,data
        self.W=W; self.bs,self.B=bs,B
        self.eta0,self.H,self.c0,self.eps = eta0,H,c0,eps
        self.K=len(models)
        self.d=sum(p.numel() for p in models[0].parameters())
        self.k=max(1, int(k_frac*self.d))
        self.state={"iters": {i: iter(data.loader(i, bs, True)) for i in range(self.K)}}
        self.hat=[pack_model(m) for m in models]
        if gamma is None:
            eig=np.sort(np.abs(np.linalg.eigvals(W)))[::-1]
            lam2=float(eig[1].real); delta=1.0-lam2
            self.gamma=min(0.3, 0.5*delta)
        else: self.gamma=gamma
    def step(self, t):
        iters=self.state["iters"]; eta=self.eta0/math.sqrt(max(1,t))
        c_t=self.c0*(t**(1.0 - self.eps))
        # local SGD -> ψ
        psi=[]
        for i in range(self.K):
            m,opt=self.models[i],self.opts[i]
            for g in opt.param_groups: g["lr"]=eta
            ok=sgd_on_minibatches(m,opt,iters[i],self.B)
            if not ok:
                iters[i]=iter(self.data.loader(i,self.bs,True))
                sgd_on_minibatches(m,opt,iters[i],self.B)
            psi.append(pack_model(m))
        # event trigger
        if (t % self.H)==0:
            for i in range(self.K):
                diff=psi[i] - self.hat[i]
                if (diff.norm()**2).item() > (c_t*(eta**2)):
                    pkt=topk_compress(diff, self.k)
                    inc=topk_decompress(pkt, self.hat[i].device, self.hat[i].shape)
                    self.hat[i] = self.hat[i] + inc
        # consensus on hats
        Hstack=torch.stack(self.hat)
        for i in range(self.K):
            mix=sum(self.W[i,j]*Hstack[j] for j in range(self.K))
            new=psi[i] + self.gamma*(mix - self.hat[i])
            unpack_into(new, self.models[i])

# ----------------- Vanilla (pooled) -----------------
def vanilla_round(model, opt, data: MCData, bs=256, B_total=100, state=None):
    if state is None or "iter" not in state:
        X = torch.cat([data.X[k] for k in range(data.K)], 0)
        y = torch.cat([data.y[k] for k in range(data.K)], 0)
        state = {"iter": iter(DataLoader(TensorDataset(X,y), batch_size=bs, shuffle=True))}
    c=bce_logits(); it=state["iter"]
    for _ in range(B_total):
        try: Xb,Yb = next(it)
        except StopIteration:
            X = torch.cat([data.X[k] for k in range(data.K)], 0)
            y = torch.cat([data.y[k] for k in range(data.K)], 0)
            it = iter(DataLoader(TensorDataset(X,y), batch_size=bs, shuffle=True))
            state["iter"]=it; Xb,Yb = next(it)
        opt.zero_grad(); loss=c(model(Xb).squeeze(), Yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0); opt.step()
    return state

@torch.no_grad()
def vanilla_theta(model, data):
    models = [model for _ in range(data.K)]  # replicate
    return eval_theta(models, data)

# ----------------- Run & Plot -----------------
def run_and_plot_theta(K=10, R=120, bs=128, B=10):
    data = MCData(K=K, d=25, n_per=2500, relatedness=0.7, noise=0.15, seed=9)
    W = metropolis(fully_connected(K), K)  # FC graph → faster consensus

    # CHOCO variants
    ch_none = [make_model(data.d) for _ in range(K)]
    ch_none_opt = [torch.optim.SGD(m.parameters(), lr=0.05, weight_decay=1e-4) for m in ch_none]
    choco_none = CHOCO_SGD(ch_none, ch_none_opt, data, W, bs=bs, B=B, eta0=0.025, gamma=0.28, compressor="none", k_frac=1.0)

    ch_topk = [make_model(data.d) for _ in range(K)]
    ch_topk_opt = [torch.optim.SGD(m.parameters(), lr=0.05, weight_decay=1e-4) for m in ch_topk]
    choco_topk = CHOCO_SGD(ch_topk, ch_topk_opt, data, W, bs=bs, B=B, eta0=0.025, gamma=0.28, compressor="topk", k_frac=0.9)

    ch_sign = [make_model(data.d) for _ in range(K)]
    ch_sign_opt = [torch.optim.SGD(m.parameters(), lr=0.05, weight_decay=1e-4) for m in ch_sign]
    choco_sign = CHOCO_SGD(ch_sign, ch_sign_opt, data, W, bs=bs, B=B, eta0=0.025, gamma=0.28, compressor="sign", k_frac=0.9)

    # DMTFL-SPARQ
    dm   = [make_model(data.d) for _ in range(K)]
    dm_opt = [torch.optim.SGD(m.parameters(), lr=0.05, weight_decay=1e-4) for m in dm]
    dmtfl = DMTFL_SPARQ(dm, dm_opt, data, W, bs=bs, B=B, eta0=0.025, H=1, c0=5e-7, eps=0.6, k_frac=0.9)

    # Vanilla pooled baseline
    vm = make_model(data.d); vm_opt = torch.optim.SGD(vm.parameters(), lr=0.05, weight_decay=1e-4); vm_state = {}

    logs = {
        "CHOCO-SGD (No-Comp)":([],[]),
        "CHOCO-SGD (Top-k)":([],[]),
        "CHOCO-SGD (Sign)":([],[]),
        "DMTFL-SPARQ":([],[]),
        "VanillaSGD (pooled)":([],[]),
    }

    for r in range(1, R+1):
        choco_none.step(r)
        logs["CHOCO-SGD (No-Comp)"][0].append(r); logs["CHOCO-SGD (No-Comp)"][1].append(eval_theta(ch_none, data))

        choco_topk.step(r)
        logs["CHOCO-SGD (Top-k)"][0].append(r); logs["CHOCO-SGD (Top-k)"][1].append(eval_theta(ch_topk, data))

        choco_sign.step(r)
        logs["CHOCO-SGD (Sign)"][0].append(r); logs["CHOCO-SGD (Sign)"][1].append(eval_theta(ch_sign, data))

        dmtfl.step(r)
        logs["DMTFL-SPARQ"][0].append(r); logs["DMTFL-SPARQ"][1].append(eval_theta(dm, data))

        vm_state = vanilla_round(vm, vm_opt, data, bs=256, B_total=B*data.K, state=vm_state)
        logs["VanillaSGD (pooled)"][0].append(r); logs["VanillaSGD (pooled)"][1].append(vanilla_theta(vm, data))

    # Plot
    def ma(y,k):
        if k is None or k<=1 or len(y)<k: return y
        c=np.cumsum(np.insert(y,0,0.0)); return (c[k:]-c[:-k])/float(k)
    plt.figure(figsize=(9,4.6))
    for name,(x,y) in logs.items():
        ys=ma(np.array(y), 9); xs=np.array(x)[-len(ys):]
        plt.plot(xs, ys, label=name, linewidth=1.8)
    plt.title("(a) Loss vs communication rounds — θ̂(Φ,w,α)")
    plt.xlabel("Rounds"); plt.ylabel("θ̂(Φ,w,α)")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()

# --- run ---
run_and_plot_theta(K=10, R=120, bs=128, B=10)
