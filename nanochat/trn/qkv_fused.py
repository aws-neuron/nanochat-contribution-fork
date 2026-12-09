"""Fused attention prologue for training on Trainium (LNC2), behind NANOCHAT_FUSED_QKV=1.

Replaces, inside CausalSelfAttention (training, no KV cache):
    xn = rms_norm(x); q, k, v = c_q(xn), c_k(xn), c_v(xn)
    v = v + 3 * sigmoid(ve_gate(xn[..., :12])) * ve          (value-embedding layers)
    q, k = rope(rms_norm(q)) * 1.2, rope(rms_norm(k)) * 1.2
with two NKI kernels (nanochat/trn/kernels/qkv_prologue.py) that walk 128-token tiles and overlap the
Vector/Scalar epilogue (norms, rope, gate) with the TensorE matmuls. dW = dp^T @ xn stays a torch GEMM with the
weights in their stored [out, in] layout (a transposed [C, 3C] weight on the torch side makes the compiler emit
partition-axis reductions that are 3-4x slower).

Accuracy vs a float64 reference (B=8, T=2048, d20): y 2.9e-3, dx 3.3e-3, dW 3.8e-3, dWg 1.7e-3, dve 1.8e-3 relative
error; the unfused bf16 torch path is 5.4e-3.
"""
import torch
from torch_neuronx.nki_hop import wrap_nki
from torch_neuronx.utils import get_logical_neuron_cores

from nanochat.trn.kernels.qkv_prologue import qkv_bwd, qkv_fwd

QK_SCALE = 1.2
_kf, _kb = wrap_nki(qkv_fwd), wrap_nki(qkv_bwd)


@torch._dynamo.allow_in_graph
class FusedQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg, ve, cn, sn, n_head, head_dim):
        B, T, C = x.shape
        N = B * T
        W = torch.cat([wq, wk, wv], 0)
        lnc = int(get_logical_neuron_cores())
        xf = x.reshape(N, C)
        gated = ve is not None
        vef = ve.reshape(N, C) if gated else xf
        q, k, v, rinv, sg = _kf[(lnc,)](xf, W.t().contiguous(), cn, sn, vef, wg, gated=gated)
        ctx.save_for_backward(xf, W, q, k, rinv, cn, sn, vef, sg, wg)
        ctx.meta = (B, T, C, n_head, head_dim, lnc, gated)
        s = (B, T, n_head, head_dim)
        return q.view(s), k.view(s), v.view(s)

    @staticmethod
    def backward(ctx, gq, gk, gv):
        xf, W, q, k, rinv, cn, sn, vef, sg, wg = ctx.saved_tensors
        B, T, C, _, _, lnc, gated = ctx.meta
        N = B * T
        f = lambda t: t.reshape(N, C).contiguous()
        dx, dp, xn, dve, dpre = _kb[(lnc,)](xf, W, q, k, f(gq), f(gk), f(gv), rinv, cn, sn, vef, sg, wg, gated=gated)
        dwq, dwk, dwv = (dp.t() @ xn).split(C, 0)
        if gated:
            G = wg.shape[1]
            dwg = (dpre.t() @ xn[:, :G].float()).to(wg.dtype)
            return dx.view(B, T, C), dwq, dwk, dwv, dwg, dve.view(B, T, C), None, None, None, None
        return dx.view(B, T, C), dwq, dwk, dwv, None, None, None, None, None, None


WEIGHT_SBUF_LIMIT = 160 * 1024   # bytes per partition for the resident [Wq|Wk|Wv]; d28 (C=1792) uses 150 KB


def supported(attn):
    """Shapes the kernels handle: no GQA, even head_dim <= 512 (one PSUM bank holds whole heads), and the bf16 weights
    resident in SBUF (above the limit, d32 at C=2048, the forward spills and is ~10x slower than the torch path)."""
    C, D = attn.n_embd, attn.head_dim
    gate_ok = attn.ve_gate is None or attn.ve_gate_channels <= min(C, 512)
    weight_bytes = -(-C // 128) * 3 * C * 2
    return attn.n_kv_head == attn.n_head and D % 2 == 0 and D <= 512 and gate_ok and weight_bytes <= WEIGHT_SBUF_LIMIT


def fused_qkv(attn, x, cos_sin, ve=None):
    """attn: CausalSelfAttention; x: (B, T, C) un-normalized block input. Returns q, k, v (B, T, H, D)."""
    B, T, _ = x.shape
    cos, sin = cos_sin
    dt = x.dtype
    cn = (cos[0, :T, 0].float() * QK_SCALE).to(dt).repeat(B, 1)
    sn = (sin[0, :T, 0].float() * QK_SCALE).to(dt).repeat(B, 1)
    if ve is not None:
        wg, ve = attn.ve_gate.weight.to(dt), ve.to(dt)
    else:
        wg = torch.zeros(attn.n_head, attn.ve_gate_channels, dtype=dt, device=x.device)
    return FusedQKV.apply(x, attn.c_q.weight.to(dt), attn.c_k.weight.to(dt), attn.c_v.weight.to(dt), wg, ve, cn, sn,
                          attn.n_head, attn.head_dim)
