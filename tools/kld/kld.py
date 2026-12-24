# kld.py - Nibbler's output against the original BF16 model run by llama.cpp, in the measures llama.cpp's own
# `llama-perplexity --kl-divergence` reports (mean / percentile KLD, same top token, perplexity, delta p), so the
# numbers can be set beside the ones people publish for other engines and quantizations. README.md has the steps.
#
#   python -I tools/kld/kld.py ref   <base.kld> <out dir> <set> [--bos <id>]   llama.cpp base -> <out dir>/<set>.bin
#   python -I tools/kld/kld.py stats <base.kld> <cand> [<cand> ...] [--json <out.json>] [--worst N]
#
# <base.kld>: the file `llama-perplexity --kl-divergence-base <file>` writes for the reference (the BF16 model).
# <cand>: a gate_run output file (run with --set <set> --ref <out dir>, so it holds the gather of the reference's
# 256 ids) or another llama.cpp base file of the same text (a llama.cpp candidate, compared on the full vocabulary).
# Every candidate gets the mean with its standard errors (per position and per block of 256), the KLD tail (90 / 95 /
# 99 / 99.9 %, max, share above 0.1 and 1), same top token, perplexity and delta p with its tails; every candidate after
# the first is also compared with the first on the same positions (paired). --worst N lists each one's N worst positions.
#
# Base file (llama.cpp b13358, tools/perplexity): "_logits_", i32 n_ctx, i32 n_vocab, i32 n_chunk, i32
# tokens[n_chunk * n_ctx]; then per chunk, for the positions n_ctx/2 .. n_ctx-2 (each predicting the next token), nv =
# 2 * ((n_vocab + 1) / 2) + 4 u16 values: two f32 (scale, lowest log-probability) and n_vocab u16 q, log p = low + scale
# * q (log-probabilities more than 16 below the top one are clipped to the lowest).
import json
import os
import struct
import sys

import numpy as np

K = 256


class Base:
    """A llama.cpp KL-divergence base file, read chunk by chunk through a memory map."""

    def __init__(self, path):
        with open(path, "rb") as f:
            head = f.read(20)
        if head[:8] != b"_logits_":
            raise SystemExit(f"{path} is not a llama.cpp logits file")
        self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<3i", head[8:20])
        self.first = self.n_ctx // 2
        self.rows = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.tokens = np.fromfile(path, dtype="<i4", count=self.n_chunk * self.n_ctx, offset=20).reshape(self.n_chunk, self.n_ctx)
        off = 20 + self.tokens.nbytes
        self.data = np.memmap(path, dtype="<u2", mode="r", offset=off, shape=(self.n_chunk, self.rows, self.nv))

    def logp(self, c, r0, r1):
        """Log-probabilities [r1 - r0, n_vocab] (f32) of the scored rows r0..r1 of chunk c (row 0 = position n_ctx/2)."""
        raw = np.asarray(self.data[c, r0:r1])
        sc = raw[:, 0:4].copy().view("<f4")   # [rows, 2]: scale, lowest log p
        return sc[:, 1:2] + sc[:, 0:1] * raw[:, 4:4 + self.n_vocab].astype(np.float32)

    def next_ids(self, c, r0, r1):
        return self.tokens[c, self.first + 1 + r0:self.first + 1 + r1]

    def blocks(self, step=256):
        """(chunk, r0, r1) over every scored row, a block at a time (a whole chunk is 4 GB as f64)."""
        for c in range(self.n_chunk):
            for r0 in range(0, self.rows, step):
                yield c, r0, min(self.rows, r0 + step)


def top_k(lp):
    """The K largest log-probabilities of every row, largest first, with their ids (the same selection everywhere)."""
    idx = np.argpartition(-lp, K, axis=1)[:, :K]
    v = np.take_along_axis(lp, idx, axis=1)
    o = np.argsort(-v, axis=1, kind="stable")
    return np.take_along_axis(idx, o, axis=1), np.take_along_axis(v, o, axis=1)


def write_ref(base_path, out_dir, set_name, bos):
    b = Base(base_path)
    os.makedirs(out_dir, exist_ok=True)
    meta = json.dumps({"form": "llama.cpp KL-divergence base", "file": os.path.basename(base_path), "n_ctx": b.n_ctx,
                       "scored_from": b.first, "n_vocab": b.n_vocab}).encode()
    with open(os.path.join(out_dir, set_name + ".bin"), "wb") as f:
        f.write(b"NBGATE01" + struct.pack("<4I", K, b.n_chunk, 0, len(meta)) + meta)
        for c in range(b.n_chunk):
            name = f"{set_name}/chunk{c:03d}".encode()
            toks = b.tokens[c].copy()
            if bos is not None:
                toks[0] = bos   # llama-perplexity puts BOS in front of every chunk
            f.write(struct.pack("<I", len(name)) + name + struct.pack("<I", b.n_ctx) + toks.astype("<i4").tobytes())
        for c in range(b.n_chunk):
            n = b.n_ctx
            top_id = np.zeros((n, K), np.int32)
            top_lp = np.zeros((n, K), np.float32)
            rest = np.full(n, np.nan, np.float32)      # NaN: a position llama.cpp did not score
            next_lp = np.full(n, np.nan, np.float32)
            for r0 in range(0, b.rows, 256):
                r1 = min(b.rows, r0 + 256)
                lp = b.logp(c, r0, r1)
                idx, v = top_k(lp)
                s = slice(b.first + r0, b.first + r1)
                top_id[s], top_lp[s] = idx, v
                rest[s] = np.maximum(0.0, 1.0 - np.exp(v.astype(np.float64)).sum(axis=1))
                next_lp[s] = np.take_along_axis(lp, b.next_ids(c, r0, r1)[:, None], axis=1)[:, 0]
            for a in (top_id, top_lp, rest, next_lp):
                f.write(a.astype("<i4" if a.dtype == np.int32 else "<f4").tobytes())
    print(f"{set_name}: {b.n_chunk} chunks of {b.n_ctx} tokens, {b.n_chunk * b.rows} scored positions -> {out_dir}")


def read_gate(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != b"NBGATE01":
        raise SystemExit(f"{path} is not a gate file")
    k, nd, flags, ml = struct.unpack_from("<4I", raw, 8)
    pos = 24 + ml
    meta = json.loads(raw[24:pos])
    docs = []
    for _ in range(nd):
        (nl,) = struct.unpack_from("<I", raw, pos)
        name = raw[pos + 4:pos + 4 + nl].decode()
        pos += 4 + nl
        (n,) = struct.unpack_from("<I", raw, pos)
        toks = np.frombuffer(raw, "<i4", n, pos + 4)
        pos += 4 + 4 * n
        docs.append({"name": name, "tokens": toks})
    for d in docs:
        n = len(d["tokens"])

        def arr(dt, cnt):
            nonlocal pos
            a = np.frombuffer(raw, dt, cnt, pos)
            pos += a.nbytes
            return a

        d["top_id"] = arr("<i4", n * k).reshape(n, k)
        d["top_lp"] = arr("<f4", n * k).reshape(n, k)
        d["rest"] = arr("<f4", n)
        d["next_lp"] = arr("<f4", n)
        if flags & 1:
            d["g_lp"] = arr("<f4", n * k).reshape(n, k).astype(np.float64)
            d["g_rest"] = arr("<f4", n).astype(np.float64)
    return meta, flags, docs


BLOCK = 256   # positions per block of the block standard errors (neighbouring positions' KLDs are not independent)


def block_err(x):
    """Standard error of x's mean from the means of consecutive blocks of BLOCK positions (honest where neighbouring
    positions are correlated, as a hard passage makes several positions in a row worse; the plain SE assumes not)."""
    nb = len(x) // BLOCK
    if nb < 2:
        return float("nan")
    m = x[:nb * BLOCK].reshape(nb, BLOCK).mean(axis=1)
    return float(m.std(ddof=1) / np.sqrt(nb))


def summarize(p):
    """The numbers of one candidate from its per-position arrays (p: kl, same, nll_r, nll_c, dp, as numpy arrays)."""
    kl, same, nll_r, nll_c, dp = p["kl"], p["same"], p["nll_r"], p["nll_c"], p["dp"]
    n = len(kl)
    ppl_r, ppl_c = float(np.exp(nll_r.mean())), float(np.exp(nll_c.mean()))
    d = nll_c - nll_r
    q = np.percentile(kl, [50, 90, 95, 99, 99.9])
    qp = np.percentile(dp, [0.1, 1, 99, 99.9])
    return {
        "positions": n,
        "kld_mean": float(kl.mean()), "kld_mean_err": float(kl.std(ddof=1) / np.sqrt(n)), "kld_mean_block_err": block_err(kl),
        "kld_median": float(q[0]), "kld_p90": float(q[1]), "kld_p95": float(q[2]), "kld_p99": float(q[3]),
        "kld_p999": float(q[4]), "kld_max": float(kl.max()),
        "kld_over_0_1": float((kl > 0.1).mean()), "kld_over_1": float((kl > 1.0).mean()),
        "same_top": float(same.mean()), "same_top_err": float(np.sqrt(same.mean() * (1 - same.mean()) / (n - 1))),
        "ppl_ref": ppl_r, "ppl": ppl_c, "ln_ppl_ratio": float(d.mean()), "ln_ppl_ratio_err": float(d.std(ddof=1) / np.sqrt(n)),
        "dp_mean": float(dp.mean()), "dp_rms": float(np.sqrt((dp * dp).mean())),
        "dp_min": float(dp.min()), "dp_p001": float(qp[0]), "dp_p01": float(qp[1]), "dp_p99": float(qp[2]),
        "dp_p999": float(qp[3]), "dp_max": float(dp.max()),
    }


def paired(a, b):
    """Candidate b against candidate a on the same positions (b - a): the difference of the mean KLDs with its paired
    standard errors (per position and per block), how many positions got worse or better by more than 0.01, the change
    of every tail number, and how often the two pick the same top token. Two formats on one text are compared this way,
    not by their two means and their separate errors: the positions' own difficulty cancels in the difference."""
    d = b["kl"] - a["kl"]
    n = len(d)
    sa, sb = summarize(a), summarize(b)
    out = {"d_kld_mean": float(d.mean()), "d_kld_mean_err": float(d.std(ddof=1) / np.sqrt(n)),
           "d_kld_mean_block_err": block_err(d), "worse": float((d > 0.01).mean()), "better": float((d < -0.01).mean()),
           "same_top_as_first": float((a["top"] == b["top"]).mean())}
    for k in ("kld_median", "kld_p90", "kld_p95", "kld_p99", "kld_p999", "kld_max"):
        out["d_" + k] = sb[k] - sa[k]
    return out


def stats(base_path, cand_paths, worst=0):
    """Every candidate against the base in one pass over the base file (8 GB per text). Returns per candidate the
    summary, its per-position arrays (kl, same, nll_r, nll_c, dp, top) and, with worst > 0, its worst positions."""
    b = Base(base_path)
    cands = []
    for cp in cand_paths:
        c = {"file": cp, "full": cp.endswith(".kld"), "acc": {k: [] for k in ("kl", "same", "nll_r", "nll_c", "dp", "top")},
             "kl_b": []}   # kl_b: the gate's partition estimate on a full-vocabulary candidate (what the partition misses)
        if c["full"]:
            cb = Base(cp)
            if cb.n_ctx != b.n_ctx or cb.n_chunk != b.n_chunk or not np.array_equal(cb.tokens, b.tokens):
                raise SystemExit(f"{cp}: another text than {base_path}")
            c["base"], c["form"] = cb, "llama.cpp, full vocabulary"
        else:
            meta, flags, docs = read_gate(cp)
            if not flags & 1 or len(docs) != b.n_chunk:
                raise SystemExit(f"{cp}: not run with --ref on this reference")
            c["docs"], c["form"] = docs, meta.get("form", "?")
        cands.append(c)
    ref_top, ref_ptop, nxt_all, where = [], [], [], []
    for ch, r0, r1 in b.blocks():
        lr = b.logp(ch, r0, r1)
        nxt = b.next_ids(ch, r0, r1)
        idx, v = top_k(lr)
        v = v.astype(np.float64)
        ptop = np.exp(v)
        rr = np.maximum(0.0, 1 - ptop.sum(axis=1))
        tail_r = np.where(rr > 0, rr * np.log(np.maximum(rr, 1e-300)), 0.0)
        r_next = np.take_along_axis(lr, nxt[:, None], axis=1)[:, 0].astype(np.float64)
        r_arg = lr.argmax(axis=1)
        ref_top.append(r_arg)
        ref_ptop.append(np.exp(lr.max(axis=1).astype(np.float64)))
        nxt_all.append(nxt)
        where.append(np.stack([np.full(r1 - r0, ch), np.arange(b.first + r0, b.first + r1)], axis=1))
        for c in cands:
            a = c["acc"]
            if c["full"]:
                lc = c["base"].logp(ch, r0, r1)
                d = np.where(lr > -16, np.exp(lr.astype(np.float64)) * (lr.astype(np.float64) - lc), 0.0)   # llama.cpp: log p > -16
                a["kl"].append(d.sum(axis=1))
                top = lc.argmax(axis=1)
                c_next = np.take_along_axis(lc, nxt[:, None], axis=1)[:, 0].astype(np.float64)
                g = np.take_along_axis(lc, idx, axis=1).astype(np.float64)
                gr = np.maximum(1e-300, 1 - np.exp(g).sum(axis=1))
            else:
                dd = c["docs"][ch]
                s = slice(b.first + r0, b.first + r1)
                g, gr = dd["g_lp"][s], np.maximum(1e-300, dd["g_rest"][s])
                top = dd["top_id"][s][:, 0]
                c_next = dd["next_lp"][s].astype(np.float64)
            part = np.where(v > -16, ptop * (v - g), 0.0).sum(axis=1) + tail_r - np.where(rr > 0, rr * np.log(gr), 0.0)
            (c["kl_b"] if c["full"] else a["kl"]).append(part)
            a["same"].append(r_arg == top)
            a["top"].append(top)
            a["nll_r"].append(-r_next)
            a["nll_c"].append(-c_next)
            a["dp"].append(np.exp(c_next) - np.exp(r_next))
    ref_top, ref_ptop = np.concatenate(ref_top), np.concatenate(ref_ptop)
    nxt_all, where = np.concatenate(nxt_all), np.concatenate(where)
    res = []
    for c in cands:
        p = {k: np.concatenate(v) for k, v in c["acc"].items()}
        out = summarize(p)
        out["form"] = c["form"]
        out["file"] = c["file"]
        if c["kl_b"]:
            out["kld_mean_partition"] = float(np.concatenate(c["kl_b"]).mean())
        if worst > 0:
            o = np.argsort(-p["kl"], kind="stable")[:worst]
            out["worst"] = [{"chunk": int(where[i, 0]), "pos": int(where[i, 1]), "kld": float(p["kl"][i]),
                             "next": int(nxt_all[i]), "ref_top": int(ref_top[i]), "ref_p": float(ref_ptop[i]),
                             "top": int(p["top"][i]), "dp": float(p["dp"][i])} for i in o]
        res.append((out, p))
    return res


def main(argv):
    if len(argv) >= 4 and argv[0] == "ref":
        bos = int(argv[argv.index("--bos") + 1]) if "--bos" in argv else None
        write_ref(argv[1], argv[2], argv[3], bos)
        return 0
    if len(argv) >= 3 and argv[0] == "stats":
        opts = {"--json": None, "--worst": "0"}
        cands, i = [], 2
        while i < len(argv):
            if argv[i] in opts and i + 1 < len(argv):
                opts[argv[i]] = argv[i + 1]
                i += 2
            else:
                cands.append(argv[i])
                i += 1
        worst = int(opts["--worst"])
        res = stats(argv[1], cands, worst)
        first = res[0][1]
        for j, (r, p) in enumerate(res):
            name = os.path.basename(os.path.dirname(r["file"])) or r["file"]
            print(f"{r['form']}  ({name})")
            print(f"  positions {r['positions']}   mean KLD {r['kld_mean']:.5f} +- {r['kld_mean_err']:.5f} (blocks of "
                  f"{BLOCK}: +- {r['kld_mean_block_err']:.5f})   median {r['kld_median']:.5f}")
            print(f"  KLD tail: 90 % {r['kld_p90']:.4f}   95 % {r['kld_p95']:.4f}   99 % {r['kld_p99']:.4f}   99.9 % "
                  f"{r['kld_p999']:.4f}   max {r['kld_max']:.3f}   positions above 0.1: {100 * r['kld_over_0_1']:.2f} %, "
                  f"above 1: {100 * r['kld_over_1']:.3f} %")
            print(f"  same top token {100 * r['same_top']:.2f} +- {100 * r['same_top_err']:.2f} %   PPL {r['ppl']:.4f} "
                  f"(reference {r['ppl_ref']:.4f}, ln ratio {r['ln_ppl_ratio']:+.5f} +- {r['ln_ppl_ratio_err']:.5f})"
                  + (f"   (256-id partition: {r['kld_mean_partition']:.5f})" if "kld_mean_partition" in r else ""))
            print(f"  delta p {100 * r['dp_mean']:+.3f} %, RMS {100 * r['dp_rms']:.3f} %   min {100 * r['dp_min']:+.2f} %   "
                  f"0.1 % {100 * r['dp_p001']:+.2f} %   1 % {100 * r['dp_p01']:+.2f} %   99 % {100 * r['dp_p99']:+.2f} %   "
                  f"99.9 % {100 * r['dp_p999']:+.2f} %   max {100 * r['dp_max']:+.2f} %")
            if j > 0:
                pr = paired(first, p)
                r["vs_first"] = pr
                print(f"  against the first (paired, this - first): mean KLD {pr['d_kld_mean']:+.5f} +- "
                      f"{pr['d_kld_mean_err']:.5f} (blocks: +- {pr['d_kld_mean_block_err']:.5f})   positions worse by "
                      f"> 0.01: {100 * pr['worse']:.2f} %, better: {100 * pr['better']:.2f} %   same top token as the "
                      f"first: {100 * pr['same_top_as_first']:.2f} %")
                print(f"    tail change: median {pr['d_kld_median']:+.5f}   90 % {pr['d_kld_p90']:+.4f}   95 % "
                      f"{pr['d_kld_p95']:+.4f}   99 % {pr['d_kld_p99']:+.4f}   99.9 % {pr['d_kld_p999']:+.4f}   max "
                      f"{pr['d_kld_max']:+.3f}")
            for w in r.get("worst", []):
                print(f"    worst: chunk {w['chunk']} position {w['pos']}   KLD {w['kld']:.3f}   next id {w['next']}   "
                      f"reference top {w['ref_top']} (p {w['ref_p']:.3f})   top {w['top']}   delta p {100 * w['dp']:+.1f} %")
        if opts["--json"]:
            with open(opts["--json"], "w") as f:
                json.dump([r for r, _ in res], f, indent=1)
        return 0
    print(__doc__ if __doc__ else open(__file__).read().split("import json")[0])
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
