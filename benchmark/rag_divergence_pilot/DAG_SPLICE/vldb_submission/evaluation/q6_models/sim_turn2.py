"""CPU simulation of the Q6 two-turn workload on the real C++ DAG tree.

Groups of 6 questions share passages; 1 donor per group computes everything
(wave 1), 5 reusers (wave 2) share every passage some stored node already
holds in place (its slots), compute the rest. Inserts mirror the server:
after prefill cache_unfinished_req (insert_stop_at_owned), at finish
cache_finished_req (full insert, hang-borrowed). Wave 2 runs in batches of C.
Turn 2 = turn-1 prompt + answer + next question; we check how far
match_prefix follows the request's own turn-1 slots.

usage: python sim_turn2.py <src dir> <build dir> [seed]
"""
import os, sys, random
os.environ.setdefault("SGLANG_DAG_SAFE_INSERT", "1")
os.environ.setdefault("SGLANG_DAG_HANG_BORROWED", "1")
os.environ.setdefault("SGLANG_DAG_INPLACE_SHARE", "1")
os.environ.setdefault("SGLANG_DAG_SAME_POS_HOPS", "1")
os.environ.setdefault("SGLANG_DAG_HOP_AFTER_SPLIT", "1")
os.environ.setdefault("SGLANG_DAG_SPLIT_FIX", "1")
os.environ.setdefault("SGLANG_DAG_SPLIT_REINDEX", "1")
import torch
from torch.utils.cpp_extension import load

src, bd = sys.argv[1], sys.argv[2]
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
m = load(name="radix_tree_cpp", sources=[f"{src}/tree_v2_binding.cpp", f"{src}/tree_v2_debug.cpp",
         f"{src}/tree_v2.cpp"], extra_cflags=["-O3", "-std=c++20"], build_directory=bd, verbose=False)
rng = random.Random(seed)
t = m.RadixTree(False, None, 1, 1, 0)
sl = lambda xs: torch.tensor(xs, dtype=torch.int64)

TITLE, SEP, HDR = 1, 2, list(range(10, 40))   # every passage starts with TITLE
next_tok = [100000]
def fresh_tokens(n):
    a = next_tok[0]; next_tok[0] += n; return list(range(a, a + n))
next_slot = [1]
def fresh_slots(n):
    a = next_slot[0]; next_slot[0] += n; return list(range(a, a + n))

POOL = [[TITLE] + fresh_tokens(rng.randint(80, 600)) for _ in range(400)]  # passages recur across groups
G, NG, C = 6, 22, 16
groups = []
for g in range(NG):
    shared = rng.sample(range(len(POOL)), 3)
    members = []
    for i in range(G):
        own = rng.sample(range(len(POOL)), 2)
        q = fresh_tokens(rng.randint(15, 30))
        docs = own + shared
        rng.shuffle(docs) if False else None  # stable order
        members.append((docs, q))
    groups.append(members)

def prompt_of(docs, q):
    toks, spans = list(HDR), []
    for d in docs:
        toks += [SEP]; spans.append((len(toks), d)); toks += POOL[d]
    toks += [SEP] + q
    return toks, spans

unadopted_log = []
copies = {}   # passage -> (slots, position) of the newest stored copy (content index stand-in)
def turn1_slots(toks, spans):
    got = t.match_prefix(toks)[0]
    pre = torch.cat(got).tolist() if got else []
    slots = pre + fresh_slots(len(toks) - len(pre))
    for pos, d in spans:
        if pos < len(pre) or d not in copies:
            continue
        cs, cpos = copies[d]
        L = len(POOL[d])
        if cpos != pos and L < 16:
            continue
        if os.environ.get("SIM_TRIM_DUP") == "1":
            seen = set(slots[:pos])
            h = 0
            while h < L and cs[h] in seen:
                h += 1          # the request computes these itself
            slots[pos + h:pos + L] = cs[h:]
        else:
            slots[pos:pos + L] = cs   # shared in place
    return slots

def finish(toks, spans, slots):
    ans = fresh_tokens(8)
    t.writing_through(toks + ans, sl(slots + fresh_slots(len(ans))))
    un = t.last_insert_unadopted()
    big = [(a, b) for a, b in un if b - a > 4]
    if big:
        unadopted_log.append((len(toks), big))
    for pos, d in spans:
        copies[d] = (slots[pos:pos + len(POOL[d])], pos)
    return ans

# wave 1: donors
for members in groups:
    toks, spans = prompt_of(*members[0])
    s = turn1_slots(toks, spans)
    t.set_insert_stop_at_owned(True); t.writing_through(toks, sl(s)); t.set_insert_stop_at_owned(False)
    finish(toks, spans, s)

# wave 2: reusers in batches of C
reqs = [(g, i) for g in range(NG) for i in range(1, G)]
next_slot_turn1_own = {}
done = []
for b in range(0, len(reqs), C):
    batch = []
    for g, i in reqs[b:b + C]:
        toks, spans = prompt_of(*groups[g][i])
        next_slot_turn1_own[(g, i)] = next_slot[0]   # slots below this existed before: shared
        s = turn1_slots(toks, spans)
        t.set_insert_stop_at_owned(True); t.writing_through(toks, sl(s)); t.set_insert_stop_at_owned(False)
        batch.append((g, i, toks, spans, s))
    for g, i, toks, spans, s in batch:
        ans = finish(toks, spans, s)
        done.append((g, i, toks, s, ans))

# SIM_BG=1: background re-prefill of every finished turn 1 (section 32d): the
# row keeps the tree's slots up to the first borrowed position and has fresh
# (exactly recomputed) slots after it; inserted with plain insert
borrowed_of = {}
for g, i, toks, s, ans in done:
    own0 = next_slot_turn1_own[(g, i)]
    borrowed_of[(g, i)] = {x for x in s if x < own0}
if os.environ.get("SIM_BG") == "1":
    for g, i, toks, s, ans in done:
        b = borrowed_of[(g, i)]
        k = next((p for p, x in enumerate(s) if x in b and p >= 31), len(s))
        row = s[:k] + fresh_slots(len(s) - k)
        t.set_plain_insert(True); t.writing_through(toks, sl(row)); t.set_plain_insert(False)

# turn 2 walks (after all of wave 2, as in the run's wave 3)
exact_frac = []
full = stop = 0
own_lost = []
reasons = {}
walked, mism = [], []
for g, i, toks, s, ans in done:
    q2 = groups[g][(i + 1) % G][1]
    key = toks + ans + [SEP] + q2
    print(f"@@CASE g{g} r{i} T={len(toks)}", file=sys.stderr, flush=True)
    got = t.match_prefix(key)[0]
    got = torch.cat(got).tolist() if got else []
    n = 0
    while n < min(len(got), len(s)) and got[n] == s[n]:
        n += 1
    if n >= len(toks):
        full += 1
    else:
        stop += 1
        own_lost.append(len(toks) - n)
        _, spans = prompt_of(*groups[g][i])
        where = "header/question"
        for pos, d in spans:
            if pos - 1 <= n < pos + len(POOL[d]):
                kind = "shared-in-place" if s[pos] < next_slot_turn1_own.get((g, i), 0) else "own"
                where = f"{kind} passage, offset {n - pos} of {len(POOL[d])}"
        why = "walk ended" if len(got) <= n else "walk went to other slots"
        reasons[(where.split(',')[0], why)] = reasons.get((where.split(',')[0], why), 0) + 1
        if stop <= 5:
            print(f"  g{g} r{i}: stops at {n} of {len(toks)} ({where}); {why}")
    T = len(toks)
    walked.append(min(len(got), T) / T)
    exact_frac.append(sum(1 for p in range(min(len(got), T)) if got[p] not in borrowed_of[(g, i)] or p < 31) / T)
    if len(got) < T:
        print(f"ENDED g{g} r{i} walk {len(got)} of {T}")
    mism.append(sum(1 for p in range(min(len(got), T)) if got[p] != s[p]))
for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
    print("  ", v, k)
print("finish inserts with a large unadopted tail:", len(unadopted_log), unadopted_log[:4])
print(f"walk covers {100*sum(walked)/len(walked):.1f}% of the turn-1 prompt on average "
      f"({sum(w >= 1 for w in walked)}/{len(walked)} reach its end); "
      f"slots differing from turn 1 within the walk: mean {sum(mism)/len(mism):.1f}, max {max(mism)}")
print(f"turn-2 walk positions with exact (not borrowed) KV: {100*sum(exact_frac)/len(exact_frac):.1f}% of the turn-1 prompt")
print(f"seed {seed}: turn 2 follows own turn-1 path to the end: {full}/{len(done)}; "
      f"stops early: {stop} (mean {sum(own_lost)/max(1,len(own_lost)):.0f} tokens lost)")
