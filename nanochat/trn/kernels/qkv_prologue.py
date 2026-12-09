"""Pipelined NKI kernels for nanochat's attention prologue (training, LNC2).

forward : x -> xn = rms_norm(x) -> p = xn @ [Wq|Wk|Wv]^T -> per-head rms_norm(q), rms_norm(k) -> rope (scaled 1.2)
backward: dq, dk, dv -> rope^T -> per-head rms_norm bwd -> dp -> dxn = dp @ W -> rms_norm bwd -> dx  (dW = dp^T xn in torch)

Both kernels walk 128-token tiles (tokens on partitions). Inside a tile, the Vector/Scalar epilogue of one column
block (norm, rope) and the TensorE matmuls of the next block use different PSUM/SBUF buffers, and tiles are
independent (affine_range), so the scheduler overlaps the elementwise work with the matmuls.

Shapes: any token count N (full tiles are split across cores; the leftover full tiles and a partial last tile run
as a static tail on every core, which write identical values), any C = H * D with D even and D <= 512 (one PSUM
bank holds whole heads), any C (partial last contraction chunk). The weights stay resident in SBUF, so C is
bounded by SBUF capacity; nanochat.trn.qkv_fused.supported() checks that and the caller falls back to torch.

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
EPS = 0.0078125     # torch.finfo(bfloat16).eps, = F.rms_norm(eps=None) on bf16


def _ld(dst, src):
    nisa.dma_copy(dst=dst, src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync)


def _copy_engine(i):
    return nisa.engine.vector if i % 2 == 0 else nisa.engine.scalar


def _chunks(n):
    """(start, width) of the 128-wide chunks covering 0..n."""
    return [(s, min(P, n - s)) for s in range(0, n, P)]


def _token_tiles(N, ncores):
    """Full tiles per core for the parallel loop, and the static tail [(n0, rows)] that every core runs."""
    nfull, rem = divmod(N, P)
    per = nfull // ncores
    tail = [(i * P, P) for i in range(per * ncores, nfull)]
    if rem:
        tail.append((nfull * P, rem))
    return per, tail


def _h3(t, D):
    """(rows, H*D) tile -> (rows, H, D) view."""
    return t.reshape_dim(1, (t.shape[1] // D, D))


def _rot3(dst, z, c, s, transpose):
    """dst, z: (pr, H, D) views; c, s: (pr, H, D/2) (cos/sin broadcast over heads). R = [[c, s], [-s, c]] per half."""
    pr, H = z.shape[0], z.shape[1]
    DH = c.shape[2]
    a = nl.ndarray((pr, H, DH), dtype=nl.float32, buffer=nl.sbuf)
    b = nl.ndarray((pr, H, DH), dtype=nl.float32, buffer=nl.sbuf)
    z1, z2 = z[:, :, 0:DH], z[:, :, DH:2 * DH]
    nisa.tensor_tensor(dst=a, data1=z1, data2=c, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=b, data1=z2, data2=s, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=dst[:, :, 0:DH], data1=a, data2=b, op=nl.subtract if transpose else nl.add,
                       engine=nisa.engine.vector)
    a2 = nl.ndarray((pr, H, DH), dtype=nl.float32, buffer=nl.sbuf)
    b2 = nl.ndarray((pr, H, DH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=a2, data1=z2, data2=c, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=b2, data1=z1, data2=s, op=nl.multiply, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=dst[:, :, DH:2 * DH], data1=a2, data2=b2, op=nl.add if transpose else nl.subtract,
                       engine=nisa.engine.vector)


def _load_cs(cos, sin, n0, pr, H):
    """(pr, H, DH) cos/sin tiles for tokens n0..n0+pr, broadcast over heads with a stride-0 DMA."""
    DH = cos.shape[1]
    cs = nl.ndarray((pr, H, DH), dtype=cos.dtype, buffer=nl.sbuf)
    sn = nl.ndarray((pr, H, DH), dtype=sin.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cos.ap(pattern=[[DH, pr], [0, H], [1, DH]], offset=n0 * DH))
    nisa.dma_copy(dst=sn, src=sin.ap(pattern=[[DH, pr], [0, H], [1, DH]], offset=n0 * DH))
    return cs, sn


def _load_resident(dst, src):
    """dst (P, nchunks * F) SBUF <- src (R, F) HBM, chunk i = rows i*128 .. i*128+w (partial last chunk)."""
    F = src.shape[1]
    for i, (r0, w) in enumerate(_chunks(src.shape[0])):
        _ld(dst[0:w, i * F:(i + 1) * F], src[r0:r0 + w, :])


def _fwd_tile(x, cos, sin, ve, wg_rep, wt_sb, eps_c, q, k, v, rinv, sg, n0, pr, gated):
    C = x.shape[1]
    O = 3 * C
    DH = cos.shape[1]
    D = 2 * DH
    H = C // D
    G = wg_rep.shape[2]
    kch = _chunks(C)

    xt = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    _ld(xt, x[nl.ds(n0, pr), :])
    cs, sn = _load_cs(cos, sin, n0, pr, H)
    rv = nl.ndarray((pr, 2 * H + 1), dtype=nl.float32, buffer=nl.sbuf)
    if gated:
        vet = nl.ndarray((pr, C), dtype=ve.dtype, buffer=nl.sbuf)
        _ld(vet, ve[nl.ds(n0, pr), :])

    sq = nl.ndarray((pr, C), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((pr, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ss)
    nisa.activation(dst=rv[:, 2 * H:2 * H + 1], op=nl.rsqrt, data=ss, bias=eps_c[0:pr, :], scale=1.0 / C)
    xn = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    nisa.activation(dst=xn, op=nl.copy, data=xt, scale=rv[:, 2 * H:2 * H + 1])
    xnT = nl.ndarray((P, len(kch) * pr), dtype=x.dtype, buffer=nl.sbuf)   # chunk i: rows 0..w, cols i*pr..
    for i, (c0, w) in enumerate(kch):
        tp = nl.ndarray((w, pr), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xn[:, c0:c0 + w], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=xnT[0:w, i * pr:(i + 1) * pr], src=tp, engine=_copy_engine(i))
    if gated:  # gate = 3 * sigmoid(xn[:, :G] @ wg^T), per token and head
        pre = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        for h in range(H):
            junk = nl.ndarray((pr, G), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=junk, data=xn[:, 0:G], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                      operand1=wg_rep[0:pr, h, :], reduce_op=nl.add, reduce_res=pre[:, h:h + 1])
        sgt = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sgt, op=nl.sigmoid, data=pre)
        g3 = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g3, data=sgt, op0=nl.multiply, operand0=3.0)
        _ld(sg[nl.ds(n0, pr), :], sgt)

    ys = (nl.ndarray((pr, C), dtype=nl.float32, buffer=nl.sbuf), nl.ndarray((pr, C), dtype=nl.float32, buffer=nl.sbuf))
    ov = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    wb = (BANK // D) * D   # PSUM block of whole heads
    for o0 in range(0, O, wb):
        w_ = min(wb, O - o0)
        ps = nl.ndarray((pr, w_), dtype=nl.float32, buffer=nl.psum)
        for i, (_, w) in enumerate(kch):
            nisa.nc_matmul(dst=ps, stationary=xnT[0:w, i * pr:(i + 1) * pr],
                           moving=wt_sb[0:w, i * O + o0:i * O + o0 + w_], accumulate=i > 0)
        for j in range(w_ // D):
            hg = (o0 + j * D) // D
            seg, hh = hg // H, hg % H
            hs = ps[:, j * D:(j + 1) * D]
            cols = slice(hh * D, (hh + 1) * D)
            if seg < 2:
                sqh = nl.ndarray((pr, D), dtype=nl.float32, buffer=nl.sbuf)
                ssh = nl.ndarray((pr, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=sqh, op=nl.square, data=hs, reduce_op=nl.add, reduce_res=ssh)
                nisa.activation(dst=rv[:, hg:hg + 1], op=nl.rsqrt, data=ssh, bias=eps_c[0:pr, :], scale=1.0 / D)
                nisa.activation(dst=ys[seg][:, cols], op=nl.copy, data=hs, scale=rv[:, hg:hg + 1])
            elif gated:
                nisa.scalar_tensor_tensor(dst=ov[:, cols], data=vet[:, cols], op0=nl.multiply,
                                          operand0=g3[:, hh:hh + 1], op1=nl.add, operand1=hs)
            else:
                nisa.tensor_copy(dst=ov[:, cols], src=hs, engine=_copy_engine(hh))
    oq = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    ok = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    _rot3(_h3(oq, D), _h3(ys[0], D), cs, sn, transpose=False)
    _rot3(_h3(ok, D), _h3(ys[1], D), cs, sn, transpose=False)
    _ld(q[nl.ds(n0, pr), :], oq)
    _ld(k[nl.ds(n0, pr), :], ok)
    _ld(v[nl.ds(n0, pr), :], ov)
    _ld(rinv[nl.ds(n0, pr), :], rv)


@nki.jit
def qkv_fwd(x, wt, cos, sin, ve, wg, gated: bool = False):
    N, C = x.shape
    O = wt.shape[1]
    D = 2 * cos.shape[1]
    H = C // D
    G = wg.shape[1]
    ncores = nl.num_programs(0)
    core = nl.program_id(0)

    q = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    k = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    v = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    rinv = nl.ndarray((N, 2 * H + 1), dtype=nl.float32, buffer=nl.shared_hbm)
    sg = nl.ndarray((N, H), dtype=nl.float32, buffer=nl.shared_hbm)   # sigmoid(gate logits), saved for bwd

    wt_sb = nl.ndarray((P, len(_chunks(C)) * O), dtype=wt.dtype, buffer=nl.sbuf)
    _load_resident(wt_sb, wt)
    eps_c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=eps_c, value=EPS)
    wg_rep = nl.ndarray((P, H, G), dtype=wg.dtype, buffer=nl.sbuf)
    if gated:
        nisa.dma_copy(dst=wg_rep, src=wg.ap(pattern=[[0, P], [G, H], [1, G]], offset=0))

    args = (x, cos, sin, ve, wg_rep, wt_sb, eps_c, q, k, v, rinv, sg)
    per, tail = _token_tiles(N, ncores)
    if per > 0:
        for t in nl.affine_range(per):
            _fwd_tile(*args, (core * per + t) * P, P, gated)
    for n0, pr in tail:
        _fwd_tile(*args, n0, pr, gated)
    return q, k, v, rinv, sg


def _bwd_tile(x, q, k, gq, gk, gv, rinv, cos, sin, ve, sg, wg_rep, w_sb, dx, dp, xn_out, dve, dpre, n0, pr, gated):
    C = x.shape[1]
    DH = cos.shape[1]
    D = 2 * DH
    H = C // D
    G = wg_rep.shape[2]
    kch = _chunks(C)
    nk = len(kch)

    xt = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    _ld(xt, x[nl.ds(n0, pr), :])
    rv = nl.ndarray((pr, 2 * H + 1), dtype=nl.float32, buffer=nl.sbuf)
    _ld(rv, rinv[nl.ds(n0, pr), :])
    cs, sn = _load_cs(cos, sin, n0, pr, H)
    rx = rv[:, 2 * H:2 * H + 1]

    dv = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    _ld(dv, gv[nl.ds(n0, pr), :])
    if gated:  # v = p_v + 3 sigmoid(pre) * ve: dve = g3 * dv, dpre = 3 s (1 - s) sum_D(dv * ve), dxg = dpre @ wg
        vet = nl.ndarray((pr, C), dtype=ve.dtype, buffer=nl.sbuf)
        _ld(vet, ve[nl.ds(n0, pr), :])
        sgt = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        _ld(sgt, sg[nl.ds(n0, pr), :])
        pv = nl.ndarray((pr, H, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=pv, data1=_h3(dv, D), data2=_h3(vet, D), op=nl.multiply, engine=nisa.engine.vector)
        dg = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=dg, op=nl.add, data=pv, axis=2)
        t1 = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t1, data=sgt, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=1.0)
        nisa.tensor_tensor(dst=t1, data1=t1, data2=sgt, op=nl.multiply)
        dpr = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dpr, data1=t1, data2=dg, op=nl.multiply)
        nisa.tensor_scalar(dst=dpr, data=dpr, op0=nl.multiply, operand0=3.0)
        _ld(dpre[nl.ds(n0, pr), :], dpr)
        g3 = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=g3, data=sgt, op0=nl.multiply, operand0=3.0)
        dvet = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
        for hh in range(H):
            nisa.activation(dst=dvet[:, hh * D:(hh + 1) * D], op=nl.copy, data=dv[:, hh * D:(hh + 1) * D],
                            scale=g3[:, hh:hh + 1])
        _ld(dve[nl.ds(n0, pr), :], dvet)
        gg = nl.ndarray((pr, G), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=gg, value=0.0)
        for h in range(H):
            nisa.scalar_tensor_tensor(dst=gg, data=wg_rep[0:pr, h, :], op0=nl.multiply, operand0=dpr[:, h:h + 1],
                                      op1=nl.add, operand1=gg)

    segs = []   # per segment (q, k, v): the (pr, C) dp tile
    for seg, (o_hbm, g_hbm) in enumerate(((q, gq), (k, gk))):
        ot = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
        _ld(ot, o_hbm[nl.ds(n0, pr), :])
        gt = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
        _ld(gt, g_hbm[nl.ds(n0, pr), :])
        # R' = 1.2 R (R orthogonal): mean(dy * y) = (g . o) / D and dz = R'^T (r g + m o), m = -r (g . o) / (1.44 D)
        prod = nl.ndarray((pr, H, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=_h3(gt, D), data2=_h3(ot, D), op=nl.multiply, engine=nisa.engine.vector)
        sh = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sh, op=nl.add, data=prod, axis=2)
        m = nl.ndarray((pr, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=m, data1=sh, data2=rv[:, seg * H:(seg + 1) * H], op=nl.multiply)
        nisa.tensor_scalar(dst=m, data=m, op0=nl.multiply, operand0=-1.0 / (1.44 * D))
        wv_ = nl.ndarray((pr, C), dtype=nl.float32, buffer=nl.sbuf)
        for hh in range(H):
            hg = seg * H + hh
            cols = slice(hh * D, (hh + 1) * D)
            gr = nl.ndarray((pr, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=gr, op=nl.copy, data=gt[:, cols], scale=rv[:, hg:hg + 1])
            nisa.scalar_tensor_tensor(dst=wv_[:, cols], data=ot[:, cols], op0=nl.multiply,
                                      operand0=m[:, hh:hh + 1], op1=nl.add, operand1=gr)
        dpg = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
        _rot3(_h3(dpg, D), _h3(wv_, D), cs, sn, transpose=True)
        _ld(dp[nl.ds(n0, pr), seg * C:(seg + 1) * C], dpg)
        segs.append(dpg)
    _ld(dp[nl.ds(n0, pr), 2 * C:3 * C], dv)
    segs.append(dv)

    # dxn = dp @ W: contract over the 3C dp columns in 128-wide chunks, per segment (partial last chunk if C % 128)
    dpT = nl.ndarray((P, 3 * nk * pr), dtype=x.dtype, buffer=nl.sbuf)
    for seg in range(3):
        for i, (c0, w) in enumerate(kch):
            b = seg * nk + i
            if pr == P and w == P:   # DMA transpose: full 128 x 128 blocks only
                nisa.dma_transpose(dst=dpT[0:w, b * pr:(b + 1) * pr], src=segs[seg][:, c0:c0 + w])
            else:
                tp = nl.ndarray((w, pr), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=segs[seg][:, c0:c0 + w], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=dpT[0:w, b * pr:(b + 1) * pr], src=tp, engine=_copy_engine(b))
    banks = [(c0, min(BANK, C - c0)) for c0 in range(0, C, BANK)]
    pss = [nl.ndarray((pr, bw), dtype=nl.float32, buffer=nl.psum) for _, bw in banks]
    for b in range(3 * nk):
        w = kch[b % nk][1]
        for i, (c0, bw) in enumerate(banks):
            nisa.nc_matmul(dst=pss[i], stationary=dpT[0:w, b * pr:(b + 1) * pr],
                           moving=w_sb[0:w, b * C + c0:b * C + c0 + bw], accumulate=b > 0)

    xnf = nl.ndarray((pr, C), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=xnf, op=nl.copy, data=xt, scale=rx)
    xnb = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    nisa.activation(dst=xnb, op=nl.copy, data=xt, scale=rx)
    _ld(xn_out[nl.ds(n0, pr), :], xnb)
    if gated:  # gate path gradient enters dxn columns 0..G-1 before the x-norm backward
        d0 = nl.ndarray((pr, banks[0][1]), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=d0, op=nl.copy, data=pss[0])
        nisa.tensor_tensor(dst=d0[:, 0:G], data1=d0[:, 0:G], data2=gg, op=nl.add, engine=nisa.engine.vector)
        pss[0] = d0
    sp = nl.ndarray((pr, len(banks)), dtype=nl.float32, buffer=nl.sbuf)
    for i, (c0, bw) in enumerate(banks):
        prd = nl.ndarray((pr, bw), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=prd, data=pss[i], op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                  operand1=xnf[:, c0:c0 + bw], reduce_op=nl.add, reduce_res=sp[:, i:i + 1])
    st = nl.ndarray((pr, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=st, op=nl.add, data=sp, axis=1)
    mx = nl.ndarray((pr, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=mx, data=st, op0=nl.multiply, operand0=rx, op1=nl.multiply, operand1=-1.0 / C)
    dxt = nl.ndarray((pr, C), dtype=x.dtype, buffer=nl.sbuf)
    for i, (c0, bw) in enumerate(banks):
        dr = nl.ndarray((pr, bw), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=dr, op=nl.copy, data=pss[i], scale=rx)
        nisa.scalar_tensor_tensor(dst=dxt[:, c0:c0 + bw], data=xnf[:, c0:c0 + bw], op0=nl.multiply,
                                  operand0=mx, op1=nl.add, operand1=dr)
    _ld(dx[nl.ds(n0, pr), :], dxt)


@nki.jit
def qkv_bwd(x, w, q, k, gq, gk, gv, rinv, cos, sin, ve, sg, wg, gated: bool = False):
    N, C = x.shape
    O = w.shape[0]
    D = 2 * cos.shape[1]
    H = C // D
    G = wg.shape[1]
    ncores = nl.num_programs(0)
    core = nl.program_id(0)

    dx = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    dp = nl.ndarray((N, O), dtype=x.dtype, buffer=nl.shared_hbm)
    xn_out = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    dve = nl.ndarray((N, C), dtype=x.dtype, buffer=nl.shared_hbm)
    dpre = nl.ndarray((N, H), dtype=nl.float32, buffer=nl.shared_hbm)

    # resident W, chunked per segment so that chunk b = seg * nk + i holds W rows seg*C + i*128 .. (+w)
    nk = len(_chunks(C))
    w_sb = nl.ndarray((P, 3 * nk * C), dtype=w.dtype, buffer=nl.sbuf)
    for seg in range(3):
        _load_resident(w_sb[:, seg * nk * C:(seg + 1) * nk * C], w[seg * C:(seg + 1) * C, :])
    wg_rep = nl.ndarray((P, H, G), dtype=wg.dtype, buffer=nl.sbuf)
    if gated:
        nisa.dma_copy(dst=wg_rep, src=wg.ap(pattern=[[0, P], [G, H], [1, G]], offset=0))

    args = (x, q, k, gq, gk, gv, rinv, cos, sin, ve, sg, wg_rep, w_sb, dx, dp, xn_out, dve, dpre)
    per, tail = _token_tiles(N, ncores)
    if per > 0:
        for t in nl.affine_range(per):
            _bwd_tile(*args, (core * per + t) * P, P, gated)
    for n0, pr in tail:
        _bwd_tile(*args, n0, pr, gated)
    return dx, dp, xn_out, dve, dpre
