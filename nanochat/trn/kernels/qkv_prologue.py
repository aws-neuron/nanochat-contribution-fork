"""Pipelined NKI kernels for nanochat's attention prologue (training, LNC2).

forward : x -> xn = rms_norm(x) -> p = xn @ [Wq|Wk|Wv]^T -> per-head rms_norm(q), rms_norm(k) -> rope (scaled 1.2)
backward: dq, dk, dv -> rope^T -> per-head rms_norm bwd -> dp -> dxn = dp @ W -> rms_norm bwd -> dx  (dW = dp^T xn in torch)

Both kernels walk 128-token tiles (tokens on partitions). Inside a tile, the Vector/Scalar/GpSimd epilogue of one
column block (norm, rope) and the TensorE matmuls of the next block use different PSUM/SBUF buffers, and tiles are
independent (affine_range), so the scheduler overlaps the elementwise work with the matmuls.

Layouts (all row-major, contiguous):
  x (N, C) bf16, N = B*T.  wt (C, 3C) bf16 (forward).  w (3C, C) bf16 (backward, = cat([Wq, Wk, Wv]) as stored).
  cos, sin (N, D/2) bf16, already multiplied by 1.2 (nanochat's q/k scale), nanochat sign convention:
      out1 = y1*c + y2*s,  out2 = y2*c - y1*s.
  rinv (N, 2H+1) fp32: per-head 1/rms of q (cols 0..H-1) and k (H..2H-1), and of x (col 2H).
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
BANK = 512          # fp32 columns per PSUM bank
import os
DMA_T = os.environ.get('QKV_DMA_T', '1') == '1'
ROPE_BF16 = os.environ.get('QKV_ROPE_BF16', '0') == '1'
EPS = 0.0078125     # torch.finfo(bfloat16).eps, = F.rms_norm(eps=None) on bf16


def _ld(dst, src, i=0):
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _copy_engine(i):
    return nisa.engine.vector if i % 2 == 0 else nisa.engine.scalar


def _transpose_blocks(dst, src, n_blocks):
    """dst[:, b*P:(b+1)*P] = src[:, b*P:(b+1)*P]^T for b < n_blocks (TensorE transpose, PSUM bf16, copy out)."""
    for b in range(n_blocks):
        tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=src[:, b * P:(b + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=dst[:, b * P:(b + 1) * P], src=tp, engine=_copy_engine(b))


def _rot3(dst, z, c, s, transpose):
    """dst, z: (P, H, D) views; c, s: (P, H, D/2) (cos/sin broadcast over heads). R = [[c, s], [-s, c]] per half."""
    H = z.shape[1]
    DH = c.shape[2]
    tdt = nl.bfloat16 if ROPE_BF16 else nl.float32
    a = nl.ndarray((P, H, DH), dtype=tdt, buffer=nl.sbuf)
    b = nl.ndarray((P, H, DH), dtype=tdt, buffer=nl.sbuf)
    z1, z2 = z[:, :, 0:DH], z[:, :, DH:2 * DH]
    nisa.tensor_tensor(dst=a, data1=z1, data2=c, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=b, data1=z2, data2=s, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=dst[:, :, 0:DH], data1=a, data2=b, op=nl.subtract if transpose else nl.add,
                       engine=nisa.engine.vector)
    a2 = nl.ndarray((P, H, DH), dtype=tdt, buffer=nl.sbuf)
    b2 = nl.ndarray((P, H, DH), dtype=tdt, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=a2, data1=z2, data2=c, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=b2, data1=z1, data2=s, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=dst[:, :, DH:2 * DH], data1=a2, data2=b2, op=nl.add if transpose else nl.subtract,
                       engine=nisa.engine.vector)


def _load_cs(cos, sin, n0, H, i=0):
    """(P, H, DH) cos/sin tiles for tokens n0..n0+P, broadcast over heads with a stride-0 DMA."""
    DH = cos.shape[1]
    cs = nl.ndarray((P, H, DH), dtype=cos.dtype, buffer=nl.sbuf)
    sn = nl.ndarray((P, H, DH), dtype=sin.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cos.ap(pattern=[[DH, P], [0, H], [1, DH]], offset=n0 * DH))
    nisa.dma_copy(dst=sn, src=sin.ap(pattern=[[DH, P], [0, H], [1, DH]], offset=n0 * DH))
    return cs, sn


def _rows3(t, n0, H, D):
    """HBM rows n0..n0+P of a (N, H*D) tensor as a (P, H, D) access pattern."""
    return t.ap(pattern=[[H * D, P], [D, H], [1, D]], offset=n0 * H * D)


@nki.jit
def qkv_fwd(x, wt, cos, sin, ve, wg, gated: bool = False):
    N, C = x.shape
    O = wt.shape[1]
    DH = cos.shape[1]
    D = 2 * DH
    H = C // D
    KC = C // P
    NT = N // P
    ncores = nl.num_programs(0)
    core = nl.program_id(0)
    per = NT // ncores

    q = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    k = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    v = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    rinv = nl.ndarray((N, 2 * H + 1), dtype=nl.float32, buffer=nl.shared_hbm)
    sg = nl.ndarray((N, H), dtype=nl.float32, buffer=nl.shared_hbm)   # sigmoid(gate logits), saved for bwd
    G = wg.shape[1]

    wt_sb = nl.ndarray((P, KC * O), dtype=wt.dtype, buffer=nl.sbuf)
    for c in range(KC):
        _ld(wt_sb[:, c * O:(c + 1) * O], wt[c * P:(c + 1) * P, :], c)
    eps_c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_c, value=EPS)
    if gated:
        wg_rep = nl.ndarray((P, H, G), dtype=wg.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg_rep, src=wg.ap(pattern=[[0, P], [G, H], [1, G]], offset=0))

    for t in nl.affine_range(per):
        n0 = (core * per + t) * P
        xt = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
        _ld(xt, x[nl.ds(n0, P), :], 0)
        cs, sn = _load_cs(cos, sin, n0, H)
        rv = nl.ndarray((P, 2 * H + 1), dtype=nl.float32, buffer=nl.sbuf)
        if gated:
            vet = nl.ndarray((P, H, D), dtype=ve.dtype, buffer=nl.sbuf)
            _ld(vet, _rows3(ve, n0, H, D), 1)

        sq = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        ss = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ss)
        nisa.activation(dst=rv[:, 2 * H:2 * H + 1], op=nl.rsqrt, data=ss, bias=eps_c, scale=1.0 / C)
        xn = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.activation(dst=xn, op=nl.copy, data=xt, scale=rv[:, 2 * H:2 * H + 1])
        xnT = nl.ndarray((P, KC * P), dtype=x.dtype, buffer=nl.sbuf)
        _transpose_blocks(xnT, xn, KC)
        if gated:  # gate = 3 * sigmoid(xn[:, :G] @ wg^T), per token and head
            pre = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            for h in range(H):
                junk = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
                nisa.scalar_tensor_tensor(dst=junk, data=xn[:, 0:G], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=wg_rep[:, h, :], reduce_op=nl.add, reduce_res=pre[:, h:h + 1])
            sgt = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sgt, op=nl.sigmoid, data=pre)
            g3 = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=g3, data=sgt, op0=nl.multiply, operand0=3.0)
            _ld(sg[nl.ds(n0, P), :], sgt, 1)

        ydt = nl.bfloat16 if ROPE_BF16 else nl.float32
        ys = (nl.ndarray((P, H, D), dtype=ydt, buffer=nl.sbuf), nl.ndarray((P, H, D), dtype=ydt, buffer=nl.sbuf))
        ov = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
        for o0 in range(0, O, BANK):
            w_ = min(BANK, O - o0)
            ps = nl.ndarray((P, w_), dtype=nl.float32, buffer=nl.psum)
            for c in range(KC):
                nisa.nc_matmul(dst=ps, stationary=xnT[:, c * P:(c + 1) * P],
                               moving=wt_sb[:, c * O + o0:c * O + o0 + w_], accumulate=c > 0)
            for j in range(w_ // D):
                hg = (o0 + j * D) // D
                seg, hh = hg // H, hg % H
                hs = ps[:, j * D:(j + 1) * D]
                if seg < 2:
                    sqh = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                    ssh = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.activation_reduce(dst=sqh, op=nl.square, data=hs, reduce_op=nl.add, reduce_res=ssh)
                    nisa.activation(dst=rv[:, hg:hg + 1], op=nl.rsqrt, data=ssh, bias=eps_c, scale=1.0 / D)
                    nisa.activation(dst=ys[seg][:, hh, :], op=nl.copy, data=hs, scale=rv[:, hg:hg + 1])
                elif gated:
                    nisa.scalar_tensor_tensor(dst=ov[:, hh, :], data=vet[:, hh, :], op0=nl.multiply,
                                              operand0=g3[:, hh:hh + 1], op1=nl.add, operand1=hs)
                else:
                    nisa.tensor_copy(dst=ov[:, hh, :], src=hs, engine=_copy_engine(hh))
        oq = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
        ok = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
        _rot3(oq, ys[0], cs, sn, transpose=False)
        _rot3(ok, ys[1], cs, sn, transpose=False)
        _ld(_rows3(q, n0, H, D), oq, 0)
        _ld(_rows3(k, n0, H, D), ok, 1)
        _ld(_rows3(v, n0, H, D), ov, 0)
        _ld(rinv[nl.ds(n0, P), :], rv, 1)
    return q, k, v, rinv, sg


@nki.jit
def qkv_bwd(x, w, q, k, gq, gk, gv, rinv, cos, sin, ve, sg, wg, gated: bool = False):
    N, C = x.shape
    O = w.shape[0]
    DH = cos.shape[1]
    D = 2 * DH
    H = C // D
    KO = O // P
    NT = N // P
    ncores = nl.num_programs(0)
    core = nl.program_id(0)
    per = NT // ncores
    S2 = 1.0 / (1.44 * 1.44 * D)

    dx = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    dp = nl.ndarray((N, O), dtype=x.dtype, buffer=nl.shared_hbm)
    xn_out = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    dve = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    dpre = nl.ndarray((N, H), dtype=nl.float32, buffer=nl.shared_hbm)
    G = wg.shape[1]
    fwd_out = (q, k)
    grads = (gq, gk)

    w_sb = nl.ndarray((P, KO * C), dtype=w.dtype, buffer=nl.sbuf)
    for ko in range(KO):
        _ld(w_sb[:, ko * C:(ko + 1) * C], w[ko * P:(ko + 1) * P, :], ko)
    if gated:
        wg_rep = nl.ndarray((P, H, G), dtype=wg.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg_rep, src=wg.ap(pattern=[[0, P], [G, H], [1, G]], offset=0))

    for t in nl.affine_range(per):
        n0 = (core * per + t) * P
        xt = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
        _ld(xt, x[nl.ds(n0, P), :], 0)
        rv = nl.ndarray((P, 2 * H + 1), dtype=nl.float32, buffer=nl.sbuf)
        _ld(rv, rinv[nl.ds(n0, P), :], 1)
        cs, sn = _load_cs(cos, sin, n0, H)
        rx = rv[:, 2 * H:2 * H + 1]

        dv = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
        _ld(dv, gv[nl.ds(n0, P), :], 1)
        if gated:  # v = p_v + 3 sigmoid(pre) * ve: dve = g3 * dv, dpre = 3 s (1 - s) sum_D(dv * ve), dxg = dpre @ wg
            dv3 = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
            _ld(dv3, _rows3(gv, n0, H, D), 0)
            vet = nl.ndarray((P, H, D), dtype=ve.dtype, buffer=nl.sbuf)
            _ld(vet, _rows3(ve, n0, H, D), 1)
            sgt = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            _ld(sgt, sg[nl.ds(n0, P), :], 0)
            pv = nl.ndarray((P, H, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=pv, data1=dv3, data2=vet, op=nl.multiply, engine=nisa.engine.vector)
            dg = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dg, op=nl.add, data=pv, axis=2)
            t1 = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=t1, data=sgt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
            nisa.tensor_tensor(dst=t1, data1=t1, data2=sgt, op=nl.multiply)
            dpr = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=dpr, data1=t1, data2=dg, op=nl.multiply)
            nisa.tensor_scalar(dst=dpr, data=dpr, op0=nl.multiply, operand0=3.0)
            _ld(dpre[nl.ds(n0, P), :], dpr, 1)
            g3 = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=g3, data=sgt, op0=nl.multiply, operand0=3.0)
            dvet = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
            for hh in range(H):
                nisa.activation(dst=dvet[:, hh, :], op=nl.copy, data=dv3[:, hh, :], scale=g3[:, hh:hh + 1])
            _ld(_rows3(dve, n0, H, D), dvet, 0)
            gg = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.memset(dst=gg, value=0.0)
            for h in range(H):
                nisa.scalar_tensor_tensor(dst=gg, data=wg_rep[:, h, :], op0=nl.multiply, operand0=dpr[:, h:h + 1],
                                          op1=nl.add, operand1=gg)
        dps = []
        for seg in range(2):
            ot = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
            _ld(ot, _rows3(fwd_out[seg], n0, H, D), seg)
            gt = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
            _ld(gt, _rows3(grads[seg], n0, H, D), seg + 1)
            # R' = 1.2 R (R orthogonal): mean(dy * y) = (g . o) / D and dz = R'^T (r g + m o), m = -r (g . o) / (1.44 D)
            prod = nl.ndarray((P, H, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=gt, data2=ot, op=nl.multiply, engine=nisa.engine.vector)
            sh = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=sh, op=nl.add, data=prod, axis=2)
            m = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=m, data1=sh, data2=rv[:, seg * H:(seg + 1) * H], op=nl.multiply)
            nisa.tensor_scalar(dst=m, data=m, op0=nl.multiply, operand0=-1.0 / (1.44 * D))
            wv_ = nl.ndarray((P, H, D), dtype=nl.bfloat16 if ROPE_BF16 else nl.float32, buffer=nl.sbuf)
            for hh in range(H):
                hg = seg * H + hh
                gr = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=gr, op=nl.copy, data=gt[:, hh, :], scale=rv[:, hg:hg + 1])
                nisa.scalar_tensor_tensor(dst=wv_[:, hh, :], data=ot[:, hh, :], op0=nl.multiply,
                                          operand0=m[:, hh:hh + 1], op1=nl.add, operand1=gr)
            dpg = nl.ndarray((P, H, D), dtype=x.dtype, buffer=nl.sbuf)
            _rot3(dpg, wv_, cs, sn, transpose=True)
            _ld(dp.ap(pattern=[[O, P], [D, H], [1, D]], offset=n0 * O + seg * C), dpg, seg)
            dps.append(dpg)
        _ld(dp[nl.ds(n0, P), 2 * C:3 * C], dv, 0)

        dpT = nl.ndarray((P, KO * P), dtype=x.dtype, buffer=nl.sbuf)
        for b in range(KO):
            seg, hh = b // H, b % H
            src = dps[seg][:, hh, :] if seg < 2 else dv[:, hh * D:(hh + 1) * D]
            if DMA_T:
                nisa.dma_transpose(dst=dpT[:, b * P:(b + 1) * P], src=src)
            else:
                tp = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=src, engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=dpT[:, b * P:(b + 1) * P], src=tp, engine=nisa.engine.scalar)
        pss = []
        for c0 in range(0, C, BANK):
            pss.append(nl.ndarray((P, min(BANK, C - c0)), dtype=nl.float32, buffer=nl.psum))
        for ko in range(KO):
            for i, c0 in enumerate(range(0, C, BANK)):
                w_ = min(BANK, C - c0)
                nisa.nc_matmul(dst=pss[i], stationary=dpT[:, ko * P:(ko + 1) * P],
                               moving=w_sb[:, ko * C + c0:ko * C + c0 + w_], accumulate=ko > 0)

        xnf = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=xnf, op=nl.copy, data=xt, scale=rx)
        xnb = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
        nisa.activation(dst=xnb, op=nl.copy, data=xt, scale=rx)
        _ld(xn_out[nl.ds(n0, P), :], xnb, 1)
        if gated:  # gate path gradient enters dxn columns 0..G-1 before the x-norm backward
            d0 = nl.ndarray((P, pss[0].shape[1]), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=d0, op=nl.copy, data=pss[0])
            nisa.tensor_tensor(dst=d0[:, 0:G], data1=d0[:, 0:G], data2=gg, op=nl.add, engine=nisa.engine.vector)
            pss[0] = d0
        nb = len(pss)
        sp = nl.ndarray((P, nb), dtype=nl.float32, buffer=nl.sbuf)
        for i, c0 in enumerate(range(0, C, BANK)):
            w_ = min(BANK, C - c0)
            pr = nl.ndarray((P, w_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=pr, data=pss[i], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                      operand1=xnf[:, c0:c0 + w_], reduce_op=nl.add, reduce_res=sp[:, i:i + 1])
        st = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=st, op=nl.add, data=sp, axis=1)
        mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=mx, data=st, op0=nl.multiply, operand0=rx, op1=nl.multiply, operand1=-1.0 / C)
        dxt = nl.ndarray((P, C), dtype=x.dtype, buffer=nl.sbuf)
        for i, c0 in enumerate(range(0, C, BANK)):
            w_ = min(BANK, C - c0)
            dr = nl.ndarray((P, w_), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=dr, op=nl.copy, data=pss[i], scale=rx)
            nisa.scalar_tensor_tensor(dst=dxt[:, c0:c0 + w_], data=xnf[:, c0:c0 + w_], op0=nl.multiply,
                                      operand0=mx, op1=nl.add, operand1=dr)
        _ld(dx[nl.ds(n0, P), :], dxt, 0)
    return dx, dp, xn_out, dve, dpre
