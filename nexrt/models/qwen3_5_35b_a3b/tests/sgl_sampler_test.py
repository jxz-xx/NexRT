# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The SGLang-pool sampler kernel alone (TP=2, no model): its extended path against host_draw.

Synthetic bf16-valued logits (peaked, flat, heavy ties, equal top values, all equal), the same on
both ranks, vocabulary-parallel shards. One sampler launch per draw on a fresh step record. Checks:
  1. the plain path: tokens == host_draw's Gumbel-max (no filter); the extended path with nothing
     but one top log-probability gives the plain path's token and log-probabilities bitwise;
  2. top-k / top-p / min-p combinations at T = 0.6 / 1 / 1.5, many seeds: the token == host_draw's
     (its kept set and keys), the log-probabilities == log softmax(z) (before the filters); a step
     the kernel declines (front past capacity) emits nothing and sets need-host;
  3. top-N ids == the first N of the z order, their log-probabilities and the token-id ones;
  4. the decline path forced (front capacity 1): need-host, no emission, status 0, and the next
     launches still agree (round-2 counters reset);
  5. frequencies of a filtered draw over many seeds vs the exact filtered distribution;
  6. sampler time per launch by mode (a graph of launches, hot; the step-time cost is measured in
     the full step graph by sgl_bench_step);
  7. SGLang's min_new_tokens: while tokens are owed the masked stop ids are -inf for the draw, both
     log-probabilities and the top list (== host_draw on the masked logits; greedy, T = 1 plain and
     filtered); the owed count goes down per emission and the mask lifts at 0 (a masked stop id then
     stops); the fallback logits copy of a declined step is the masked logits;
  8. the M-row sampler (sgl_bm, M = 2, 3, 4: the bs=2 / 3 / 4 step graphs') with one row under the
     min_new_tokens mask: each row's token, log-probabilities and record == the 1-row sampler's on
     the same logits and record, bitwise.
  torchrun --standalone --nproc_per_node=2 -m nexrt.models.qwen3_5_35b_a3b.tests.sgl_sampler_test
"""

import sys

import numpy as np
import torch
import torch.distributed as dist

from nexrt.models.qwen3_5_35b_a3b.bf16_blocks import CI, CLL, VP, LlInbox, _check, _lib, _p, _sp
from nexrt.models.qwen3_5_35b_a3b.config import VOCAB
from nexrt.models.qwen3_5_35b_a3b.sgl_engine import (
    O_TID_LP,
    O_TID_OLP,
    O_TOP_ID,
    O_TOP_LP,
    O_TOP_OLP,
    S_FRONT_CAP,
    S_MIN_P,
    S_NUM_TID,
    S_TIDS,
    S_TOP_K,
    S_TOP_N,
    S_TOP_P,
    STEP_WORDS,
    W_BUDGET,
    W_DONE,
    W_EMITTED,
    W_LAST_LOGPROB,
    W_LAST_ORIG_LOGPROB,
    W_MIN_NEW,
    W_NEED_HOST,
    W_NUM_STOP,
    W_POS,
    W_SEED_HI,
    W_SEED_LO,
    W_STATUS,
    W_STOP_IDS,
    W_TEMPERATURE,
    W_TOKEN,
    _f32_bits,
    _i32,
    _min_new_word,
    _splitmix64,
    host_draw,
)
from nexrt.models.qwen3_5_35b_a3b.tests import rig

ROWS = VOCAB // 2


def bf16(x):
    return torch.as_tensor(x, dtype=torch.float32).bfloat16().float()


def make_logits(kind, gen):
    v = VOCAB
    if kind == "peaked":
        lg = torch.randn(v, generator=gen) * 2.5 - 5.0
        hot = torch.randint(0, v, (24,), generator=gen)
        lg[hot] = 6.0 + 8.0 * torch.rand(24, generator=gen)
    elif kind == "flat":
        lg = torch.randn(v, generator=gen) * 0.6
    elif kind == "ties":
        lg = torch.round(torch.randn(v, generator=gen) * 4.0) / 2.0
        hot = torch.randint(0, v, (40,), generator=gen)
        lg[hot] = 7.0 + torch.round(torch.rand(40, generator=gen) * 4.0) / 2.0
    elif kind == "equal_top":
        lg = torch.randn(v, generator=gen) * 2.0 - 6.0
        hot = torch.randint(0, v, (12,), generator=gen)
        lg[hot] = 9.0
    elif kind == "uniform":
        lg = torch.zeros(v)
    else:
        raise ValueError(kind)
    return bf16(lg)


class Sampler:
    """The sampler kernel and its buffers on one rank."""

    def __init__(self, rank, dev, cap=64):
        self.rank, self.dev, self.cap = rank, dev, cap
        sl = _lib("head", "qwen3_5_35b_a3b_sgl_sampler_ctypes")
        self.sl = sl
        sl.Qwen35A3bSglSampleLaunch.argtypes = [VP] * 4 + [CI] + [VP] * 4 + [CI] + [VP] * 4
        sl.Qwen35A3bSglSampleLaunch.restype = CI
        sl.Qwen35A3bSglSampleInboxBytes.restype = CLL
        for f in ("PartWords", "SampWords", "ExtWords", "ExtLogitsOffset", "OutExtWords"):
            getattr(sl, "Qwen35A3bSglSample" + f).restype = CI
        i32, f32 = torch.int32, torch.float32
        self.logits = torch.zeros(ROWS, dtype=f32, device=dev)
        self.step = torch.zeros(STEP_WORDS, dtype=i32, device=dev)
        self.out_token = torch.zeros(cap, dtype=i32, device=dev)
        self.out_logprob = torch.zeros(cap, dtype=f32, device=dev)
        self.part = torch.zeros(sl.Qwen35A3bSglSamplePartWords(), dtype=f32, device=dev)
        self.arrive = torch.zeros(1, dtype=i32, device=dev)
        self.ll = LlInbox(sl.Qwen35A3bSglSampleInboxBytes(), dev)
        self.samp = torch.zeros(sl.Qwen35A3bSglSampleSampWords(), dtype=i32, device=dev)
        self.ext = torch.zeros(sl.Qwen35A3bSglSampleExtWords(), dtype=i32, device=dev)
        self.ext_logits = self.ext[sl.Qwen35A3bSglSampleExtLogitsOffset() :].view(f32)
        self.out_ext = torch.zeros(cap, sl.Qwen35A3bSglSampleOutExtWords(), dtype=i32, device=dev)

    def set_samp(self, top_k=0, top_p=1.0, min_p=0.0, top_n=0, token_ids=(), front_cap=0):
        w = [0] * self.samp.numel()
        w[S_TOP_K] = top_k
        w[S_TOP_P] = _f32_bits(top_p)
        w[S_MIN_P] = _f32_bits(min_p)
        w[S_TOP_N], w[S_NUM_TID], w[S_FRONT_CAP] = top_n, len(token_ids), front_cap
        for q, t in enumerate(token_ids):
            w[S_TIDS + q] = t
        self.samp.copy_(torch.tensor(w, dtype=torch.int32))

    def set_record(self, temperature, seed, pos, **kw):
        self.step.copy_(torch.tensor(record(temperature, seed, pos, **kw), dtype=torch.int32))

    def launch(self):
        _check(
            self.sl.Qwen35A3bSglSampleLaunch(
                _p(self.logits),
                _p(self.step),
                _p(self.out_token),
                _p(self.out_logprob),
                self.cap,
                _p(self.part),
                _p(self.arrive),
                _p(self.ll.peers),
                _p(self.ll.ctr),
                self.rank,
                _p(self.samp),
                _p(self.ext),
                _p(self.out_ext),
                _sp(),
            ),
            "sampler",
        )

    def draw(self, temperature, seed, pos):
        self.set_record(temperature, seed, pos)
        self.launch()
        torch.cuda.synchronize()
        w = self.step.tolist()
        return w, self.out_ext[0].cpu().numpy()


def record(
    temperature, seed, pos, budget=1 << 20, stop_ids=(), min_new=0, min_new_ids=(), emitted=0
):
    w = [0] * STEP_WORDS
    w[W_POS], w[W_BUDGET], w[W_EMITTED] = pos, budget, emitted
    w[W_TEMPERATURE] = _f32_bits(temperature)
    w[W_SEED_LO], w[W_SEED_HI] = _i32(seed), _i32(seed >> 32)
    w[W_NUM_STOP] = len(stop_ids)
    for j, t in enumerate(stop_ids):
        w[W_STOP_IDS + j] = int(t)
    w[W_MIN_NEW] = _min_new_word(min_new, min_new_ids, stop_ids)
    return w


class BmSampler:
    """The M-row sampler kernel (sgl_bm) and its buffers on one rank: rows 0..m-1 of 4."""

    def __init__(self, rank, dev, m, cap=64):
        sl = _lib("head", "qwen3_5_35b_a3b_sgl_bm_sampler_ctypes")
        sl.Qwen35A3bSglBmSampleLaunch.argtypes = [CI] + [VP] * 4 + [CI] + [VP] * 4 + [CI, CI, VP]
        sl.Qwen35A3bSglBmSampleLaunch.restype = CI
        sl.Qwen35A3bSglBmSampleInboxBytes.argtypes = [CI]
        sl.Qwen35A3bSglBmSampleInboxBytes.restype = CLL
        sl.Qwen35A3bSglBmSamplePartWords.argtypes = [CI]
        sl.Qwen35A3bSglBmSamplePartWords.restype = CI
        self.sl, self.rank, self.m, self.cap = sl, rank, m, cap
        i32, f32 = torch.int32, torch.float32
        self.logits = torch.zeros(4, ROWS, dtype=f32, device=dev)
        self.rec = torch.zeros(4, STEP_WORDS, dtype=i32, device=dev)
        self.out_token = torch.zeros(cap, dtype=i32, device=dev)
        self.out_logprob = torch.zeros(cap, dtype=f32, device=dev)
        self.part = torch.zeros(sl.Qwen35A3bSglBmSamplePartWords(m), dtype=f32, device=dev)
        self.arrive = torch.zeros(m, dtype=i32, device=dev)
        self.ll = LlInbox(sl.Qwen35A3bSglBmSampleInboxBytes(m), dev)

    def launch(self):
        _check(
            self.sl.Qwen35A3bSglBmSampleLaunch(
                self.m,
                _p(self.logits),
                _p(self.rec),
                _p(self.out_token),
                _p(self.out_logprob),
                self.cap,
                _p(self.part),
                _p(self.arrive),
                _p(self.ll.peers),
                _p(self.ll.ctr),
                self.rank,
                0,
                _sp(),
            ),
            f"M = {self.m} sampler",
        )


def lp_bits(v):
    return float(np.array([v], dtype=np.int32).view(np.float32)[0])


class Ref:
    """host_draw's rule with the z order and masses cached per (logits, T)."""

    def __init__(self, logits, temperature):
        self.l = logits.numpy().astype(np.float32)
        self.t = temperature
        self.z = self.l / np.float32(temperature)
        self.ids = np.arange(self.l.size)
        self.order = np.lexsort((self.ids, -self.z))
        zd = self.z.astype(np.float64)
        self.pr = np.exp(zd - zd.max())
        self.total = self.pr.sum()
        ps = self.pr[self.order]
        self.excl = np.cumsum(ps) - ps

    def kept(self, top_k, top_p, min_p):
        k = np.ones(self.l.size, dtype=bool)
        if 0 < top_k < self.l.size:
            k[top_k:] = False
        if 0.0 < top_p < 1.0:
            k &= self.excl <= top_p * self.total
        if min_p > 0.0:
            k &= self.pr[self.order] >= min_p
        return self.order[k]

    def keys(self, seed, pos, ids):
        with np.errstate(over="ignore"):
            base = _splitmix64(np.uint64(seed) ^ _splitmix64(np.uint64(pos + 1)))
            h = _splitmix64(base + ids.astype(np.uint64))
            u = ((h >> np.uint64(41)).astype(np.float32) + np.float32(0.5)) * np.float32(
                1.0 / 8388608.0
            )
        return self.z[ids] - np.log(-np.log(u))

    def winner(self, cand, seed, pos):
        k = self.keys(seed, pos, cand)
        return int(cand[np.lexsort((cand, -k))[0]])


def main():
    rank, world, dev = rig.init()
    assert world == 2
    s = Sampler(rank, dev)
    bms = [BmSampler(rank, dev, m) for m in (2, 3, 4)]
    torch.cuda.synchronize()  # every rank zeroed its inboxes before a peer stores into them
    dist.barrier()
    gen = torch.Generator().manual_seed(4321)
    kinds = ["peaked", "flat", "ties", "equal_top", "uniform"]
    logits = {k: make_logits(k, gen) for k in kinds}
    fails = []

    def check(name, ok):
        if rank == 0:
            print(f"[sampler] {name}: {'ok' if ok else 'FAIL'}", flush=True)
        if not ok:
            fails.append(name)

    def load(kind):
        s.logits.copy_(logits[kind][rank * ROWS : (rank + 1) * ROWS].to(dev))

    # 1. plain path vs host_draw; extended path (one top log-probability) == plain path bitwise.
    load("peaked")
    ref = Ref(logits["peaked"], 1.0)
    same = bitwise = 0
    n1 = 64
    for seed in range(n1):
        s.set_samp()
        w, _ = s.draw(1.0, seed, 100)
        same += w[W_TOKEN] == ref.winner(ref.order, seed, 100)
        s.set_samp(top_n=1)
        w2, _ = s.draw(1.0, seed, 100)
        bitwise += all(w[i] == w2[i] for i in (W_TOKEN, W_LAST_LOGPROB, W_LAST_ORIG_LOGPROB))
    check(
        f"plain path == host Gumbel-max ({same}/{n1}); extended (top 1) == plain bitwise ({bitwise}/{n1})",
        same >= n1 - 1 and bitwise == n1,
    )
    hd = host_draw(logits["peaked"], temperature=1.0, seed=7, pos=100)
    check("host_draw == cached reference", hd["token"] == ref.winner(ref.order, 7, 100))

    # 2. filters.
    combos = [
        (20, 1.0, 0.0),
        (0, 0.95, 0.0),
        (0, 0.8, 0.0),
        (0, 1.0, 0.05),
        (50, 0.9, 0.02),
        (5, 0.5, 0.0),
        (1000, 0.99, 0.0),
        (2, 1.0, 0.0),
        (0, 0.1, 0.0),
        (0, 1.0, 0.3),
    ]
    seeds = 24
    stats = {}
    lp_err = 0.0
    hd_ok = hd_n = 0
    for kind in kinds:
        load(kind)
        for temp in (0.6, 1.0, 1.5):
            ref = Ref(logits[kind], temp)
            zd = ref.z.astype(np.float64)
            lse = zd.max() + np.log(ref.total)
            for top_k, top_p, min_p in combos:
                cand = ref.kept(top_k, top_p, min_p)
                s.set_samp(top_k=top_k, top_p=top_p, min_p=min_p)
                for seed in range(seeds):
                    w, _ = s.draw(temp, seed * 7919 + 3, 50 + seed)
                    st = stats.setdefault(kind, [0, 0, 0, 0])  # draws, agree, declined, bad
                    st[0] += 1
                    if w[W_STATUS]:
                        st[3] += 1
                        continue
                    if w[W_NEED_HOST]:
                        st[2] += 1
                        st[3] += w[W_EMITTED] != 0
                        continue
                    want = ref.winner(cand, seed * 7919 + 3, 50 + seed)
                    st[1] += w[W_TOKEN] == want
                    lp_err = max(lp_err, abs(lp_bits(w[W_LAST_LOGPROB]) - (zd[w[W_TOKEN]] - lse)))
                    if seed == 0 and kind in ("peaked", "ties"):
                        d = host_draw(
                            logits[kind],
                            temperature=temp,
                            seed=3,
                            pos=50,
                            top_k=top_k,
                            top_p=top_p,
                            min_p=min_p,
                        )
                        hd_n += 1
                        hd_ok += d["token"] == w[W_TOKEN]
    for kind, (n, agree, dec, bad) in stats.items():
        settled = n - dec - bad
        check(
            f"{kind}: {n} filtered draws, {dec} declined, token == host rule {agree}/{settled}, "
            f"errors {bad}",
            bad == 0
            and agree >= settled - max(1, settled // 1000)
            and (kind == "uniform" or dec == 0),
        )
    check(f"filtered log-probabilities == log softmax(z) (max |err| {lp_err:.2e})", lp_err < 1e-4)
    check(f"host_draw == kernel on {hd_n} filtered draws ({hd_ok})", hd_ok == hd_n)

    # 3. top-N and token-id log-probabilities.
    load("ties")
    tid_list = [0, 5, ROWS - 1, ROWS, ROWS + 17, VOCAB - 1, 123456]
    top_ok = tid_ok = True
    for temp, n_top in ((0.0, 5), (1.0, 20), (0.7, 32)):
        ref = Ref(logits["ties"], temp if temp > 0 else 1.0)
        s.set_samp(top_n=n_top, token_ids=tid_list)
        w, e = s.draw(temp, 99, 10)
        d = host_draw(
            logits["ties"], temperature=temp, seed=99, pos=10, top_n=n_top, token_ids=tid_list
        )
        ids = e[O_TOP_ID : O_TOP_ID + n_top].tolist()
        lps = e[O_TOP_LP : O_TOP_LP + n_top].view(np.float32)
        olps = e[O_TOP_OLP : O_TOP_OLP + n_top].view(np.float32)
        top_ok &= ids == [t[0] for t in d["top"]]
        top_ok &= max(abs(lps[i] - d["top"][i][1]) for i in range(n_top)) < 1e-4
        top_ok &= max(abs(olps[i] - d["top"][i][2]) for i in range(n_top)) < 1e-4
        ql = e[O_TID_LP : O_TID_LP + len(tid_list)].view(np.float32)
        qo = e[O_TID_OLP : O_TID_OLP + len(tid_list)].view(np.float32)
        tid_ok &= max(abs(ql[q] - d["tid"][q][0]) for q in range(len(tid_list))) < 1e-4
        tid_ok &= max(abs(qo[q] - d["tid"][q][1]) for q in range(len(tid_list))) < 1e-4
        if temp == 0.0:
            top_ok &= w[W_TOKEN] == ids[0]
    check("top-N ids == z order, log-probabilities == log softmax (greedy, T=1, T=0.7)", top_ok)
    check("token-id log-probabilities (both ranks' ids)", tid_ok)

    # 4. the decline path forced: front capacity 1.
    load("flat")
    ref = Ref(logits["flat"], 1.0)
    dec = emitted = bad = 0
    for seed in range(16):
        s.set_samp(top_k=40, top_p=0.9, front_cap=1)
        w, _ = s.draw(1.0, seed, 7)
        dec += w[W_NEED_HOST]
        emitted += w[W_EMITTED]
        bad += w[W_STATUS] != 0
        fl = s.ext_logits.clone()
        full = [torch.empty_like(fl) for _ in range(world)]
        dist.all_gather(full, fl)
        same_logits = torch.equal(torch.cat(full).cpu(), logits["flat"])
        bad += not same_logits
    after_ok = True
    for seed in range(8):  # the regular path afterwards
        s.set_samp(top_k=40, top_p=0.9)
        w, _ = s.draw(1.0, seed, 7)
        after_ok &= not w[W_NEED_HOST] and w[W_TOKEN] == ref.winner(ref.kept(40, 0.9, 0.0), seed, 7)
    check(
        f"forced declines: {dec}/16 declined, {emitted} emitted, the fallback logits copy == the "
        f"logits, errors {bad}; regular draws afterwards agree",
        dec >= 8 and emitted == 0 and bad == 0 and after_ok,
    )

    # 5. frequencies of a filtered draw vs the exact filtered distribution.
    load("peaked")
    temp, top_k, top_p, min_p = 1.5, 8, 0.9, 0.0
    ref = Ref(logits["peaked"], temp)
    cand = ref.kept(top_k, top_p, min_p)
    pk = ref.pr[cand] / ref.pr[cand].sum()
    n_draw = 3000
    counts = {}
    s.set_samp(top_k=top_k, top_p=top_p, min_p=min_p)
    for i in range(n_draw):
        w, _ = s.draw(temp, 100000 + i, 3)
        counts[w[W_TOKEN]] = counts.get(w[W_TOKEN], 0) + 1
    worst = max(
        abs(counts.get(int(t), 0) / n_draw - p) / ((p * (1 - p) / n_draw) ** 0.5 + 1 / n_draw)
        for t, p in zip(cand, pk)
    )
    outside = sum(c for t, c in counts.items() if t not in set(cand.tolist()))
    check(
        f"filtered frequencies vs exact ({len(cand)} kept, {n_draw} draws): worst {worst:.1f} sigma, "
        f"{outside} outside the kept set",
        worst < 4.5 and outside == 0,
    )

    # 7. SGLang's min_new_tokens. The kernel writes -inf into its logits buffer (the step graph's
    #    lm_head rewrites it every step), so every launch here reloads the logits.
    l0 = logits["peaked"]
    top1 = int(torch.argmax(l0))
    masked = [top1, (top1 + ROWS) % VOCAB, 17]  # the argmax, an id on the other shard, a low one
    lm = l0.clone()
    lm[masked] = float("-inf")
    mn_ok, mn_err, mn_n = 0, 0.0, 0

    def mn_draw(temperature, seed, pos, count, kind="peaked", **samp):
        load(kind)
        s.set_samp(**samp)
        s.set_record(temperature, seed, pos, stop_ids=masked, min_new=count, min_new_ids=masked)
        s.launch()
        torch.cuda.synchronize()
        return s.step.tolist(), s.out_ext[0].cpu().numpy()

    for temperature, samp in ((0.0, {}), (1.0, {}), (1.0, dict(top_k=20, top_p=0.9, top_n=5))):
        for seed in range(16 if temperature else 1):
            w, e = mn_draw(temperature, 1000 + seed, 40 + seed, 2, **samp)
            d = host_draw(
                lm,
                temperature=temperature,
                seed=1000 + seed,
                pos=40 + seed,
                top_k=samp.get("top_k", 0),
                top_p=samp.get("top_p", 1.0),
                top_n=samp.get("top_n", 0),
            )
            ok = (
                w[W_TOKEN] == d["token"]
                and w[W_TOKEN] not in masked
                and not w[W_DONE]
                and w[W_STATUS] == 0
                and w[W_MIN_NEW] & 0xFFFF == 1
                and w[W_MIN_NEW] >> 16 == _min_new_word(2, masked, masked) >> 16
            )
            if samp.get("top_n"):
                ok &= [int(i) for i in e[O_TOP_ID : O_TOP_ID + 5]] == [t[0] for t in d["top"]]
            mn_err = max(
                mn_err,
                abs(lp_bits(w[W_LAST_LOGPROB]) - d["logprob"]),
                abs(lp_bits(w[W_LAST_ORIG_LOGPROB]) - d["orig_logprob"]),
            )
            mn_ok += ok
            mn_n += 1
    check(
        f"min_new_tokens mask == host_draw on the masked logits ({mn_ok}/{mn_n}; greedy, T=1, "
        f"top_k 20 + top_p 0.9 + top 5; log-probability max |err| {mn_err:.2e})",
        mn_ok == mn_n and mn_err < 1e-5,
    )
    # owed count 1: the first draw is masked, the next one (record carried) is not -- greedy then
    # takes the argmax, a masked stop id, and stops.
    w1, _ = mn_draw(0.0, 0, 60, 1)
    load("peaked")
    s.launch()
    torch.cuda.synchronize()
    w2 = s.step.tolist()
    toks = s.out_token[:2].tolist()
    check(
        f"min_new count 1: {toks} (argmax {top1}), count {w1[W_MIN_NEW] & 0xFFFF} then "
        f"{w2[W_MIN_NEW] & 0xFFFF}, done {w2[W_DONE]}",
        toks == [host_draw(lm, temperature=0.0, seed=0, pos=60)["token"], top1]
        and w1[W_MIN_NEW] & 0xFFFF == 0
        and not w1[W_DONE]
        and w2[W_DONE] == 1
        and w2[W_EMITTED] == 2,
    )
    # a declined filtered draw under the mask: its fallback logits copy is the masked logits
    fl_masked = logits["flat"].clone()
    fl_masked[masked] = float("-inf")
    wd, _ = mn_draw(1.0, 5, 7, 3, kind="flat", top_k=40, top_p=0.9, front_cap=1)
    fl = s.ext_logits.clone()
    full = [torch.empty_like(fl) for _ in range(world)]
    dist.all_gather(full, fl)
    check(
        f"min_new, filtered draw (front capacity 1, need-host {wd[W_NEED_HOST]}): the fallback "
        f"logits copy == the masked logits",
        torch.equal(torch.cat(full).cpu(), fl_masked),
    )

    # 8. the M-row sampler, one row under the mask, == the 1-row sampler on each row, bitwise.
    words = (W_TOKEN, W_LAST_LOGPROB, W_LAST_ORIG_LOGPROB, W_MIN_NEW, W_DONE, W_EMITTED, W_STATUS)
    for bm in bms:
        m = bm.m
        bm_ok = bm_n = 0
        for masked_row in (0, m - 1):
            for temperature in (0.0, 1.0):
                for seed in range(8 if temperature else 1):
                    others = iter(("flat", "ties", "uniform"))
                    kinds_m = ["peaked" if n == masked_row else next(others) for n in range(m)]
                    recs = [
                        record(
                            temperature,
                            77 + seed + n,
                            30 + n,
                            stop_ids=masked,
                            emitted=32 * n,
                            min_new=3 if n == masked_row else 0,
                            min_new_ids=masked,
                        )
                        for n in range(m)
                    ]
                    for n in range(m):
                        lg = logits[kinds_m[n]][rank * ROWS : (rank + 1) * ROWS]
                        bm.logits[n].copy_(lg.to(dev))
                    bm.rec[:m].copy_(torch.tensor(recs, dtype=torch.int32))
                    bm.launch()
                    torch.cuda.synchronize()
                    got = bm.rec[:m].tolist()
                    for n in range(m):
                        load(kinds_m[n])
                        s.step.copy_(torch.tensor(recs[n], dtype=torch.int32))
                        s.set_samp()
                        s.launch()
                        torch.cuda.synchronize()
                        want = s.step.tolist()
                        bm_ok += all(got[n][i] == want[i] for i in words) and (
                            n != masked_row or got[n][W_TOKEN] not in masked
                        )
                        bm_n += 1
        check(
            f"M = {m} sampler (one row under the min_new mask) == the 1-row sampler per row, "
            f"bitwise ({bm_ok}/{bm_n})",
            bm_ok == bm_n,
        )

    # 6. time per launch, by mode (a graph of 20 launches on the peaked logits, T = 1).
    load("peaked")
    modes = [
        ("plain", {}),
        ("top 20 logprobs", dict(top_n=20)),
        ("8 token ids", dict(token_ids=tid_list[:7] + [1])),
        ("min_p 0.05", dict(min_p=0.05)),
        ("top_p 0.95", dict(top_p=0.95)),
        ("top_k 20 + top_p 0.8", dict(top_k=20, top_p=0.8)),
        ("top_k 20 + top_p 0.8 + top 20", dict(top_k=20, top_p=0.8, top_n=20)),
        ("plain, min_new mask", dict(min_new=0xFFFF)),
    ]  # last: the mask rewrites the logits
    times = {}
    for name, kw in modes:
        kw = dict(kw)
        rec = (
            dict(stop_ids=masked, min_new=kw.pop("min_new"), min_new_ids=masked)
            if "min_new" in kw
            else {}
        )
        s.set_samp(**kw)
        s.set_record(1.0, 5, 3, **rec)
        g = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            s.launch()  # warm
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(20):
                    s.launch()
        ts = []
        for _ in range(30):
            s.set_record(1.0, 5, 3, **rec)
            torch.cuda.synchronize()
            dist.barrier()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3 / 20)
        t = torch.tensor([float(np.median(ts))], device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        times[name] = t.item()
        st = s.step.tolist()
        if st[W_STATUS] or st[W_DONE]:
            fails.append(f"timing {name}: status {st[W_STATUS]} done {st[W_DONE]}")
    if rank == 0:
        print(
            "[sampler] us per launch (graph of 20, hot, rank max): "
            + ", ".join(f"{k} {v:.2f}" for k, v in times.items()),
            flush=True,
        )
        print(f"[sampler] {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)}", flush=True)
    rig.finish()
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
