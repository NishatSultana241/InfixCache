"""M4 (real dataset): 9 QA datasets, N questions, 6 arms.

Each question's supporting-fact paragraphs (or its single source paragraph)
are pre-cached via a prefill-only request (the "retrieval" step is skipped --
we use the question's own gold supporting docs directly, since retrieval
quality isn't what we're testing). Prints one JSON line per arm.

Datasets: hotpotqa | musique | squad | 2wikimultihopqa           (original 4)
          nq | triviaqa | msmarco | qasper | narrativeqa         (new 5)
          samsum | multinews                    (summarization, next_gameplan.md item 1)

Notes on the new datasets:
- nq          : Natural Questions (google-research-datasets/natural_questions,
                streamed -- the full download is huge). Doc = the annotated
                long-answer passage (HTML tokens stripped); gold = short
                answer(s). Questions without a short answer are skipped.
- triviaqa    : rc.wikipedia config. Doc = first wiki evidence page (char-
                capped -- full pages are very long). Golds = answer value +
                aliases (scored as max over golds).
- msmarco     : v2.1. Doc = the is_selected passage(s); skips "No Answer
                Present." items. Answers are short free-form sentences, so
                max_new_tokens is raised (see DATASET_MAX_NEW_TOKENS).
- qasper      : Doc = title + abstract + leading full-text paragraphs
                (char-capped). Golds = extractive spans / free-form answers
                across annotators; unanswerable & yes/no questions skipped.
                Abstractive -> larger decode budget.
- narrativeqa : Doc = the provided story SUMMARY (not the full book -- full
                stories blow past any reasonable pinned-corpus HBM budget).
                Golds = the two reference answers. Abstractive -> larger
                decode budget.

- samsum      : dialogue summarization (`knkarthick/samsum` -- bare "samsum"
                needs the now-unsupported trust_remote_code script loader).
                Doc = the dialogue transcript, gold = the human summary.
                Shortest of the two summarization datasets (1-2 sentence
                golds), decode budget raised to 128 (see
                DATASET_MAX_NEW_TOKENS) -- still 2x any QA dataset's budget.
- multinews   : multi-document news summarization
                (`alexfabbri/multi_news`, parquet auto-convert, same trick
                qasper's loader uses -- the dataset's own loading script is
                no longer supported by recent `datasets` versions). Doc =
                the concatenated source articles (char-capped, like
                triviaqa/qasper/nq), gold = the reference summary. Decode
                budget raised to 512 -- the upper end of CacheBlend's
                headline 100-512 token range and the largest scale this
                harness has tested the KV-reuse decode-sensitivity issue at
                (see module CAVEAT and next_gameplan.md item 1).

CAVEAT on scoring: qasper/narrativeqa (and to a degree msmarco) have long
free-form gold answers; bag-of-words F1 + gold-length truncation are much
noisier there than on the entity-answer datasets. Treat cross-arm F1 deltas
on those three as directional only; TTFT/latency remain fully comparable.
samsum/multinews are pure abstractive summarization -- expect the same or
worse noise, and watch specifically for whether `truncate_for_scoring`'s
gold-length-scaled cap (originally tuned on ~2-word entity golds) still
usefully bounds rambling once gold summaries run to 20-100+ words.

Arms: (a) full recompute, (b) fold-only splicing, (c) fixed-15% recompute,
(d) divergence-guided (BoundaryBandSelector), (e) stock SGLang RadixAttention
baseline (no DAG extension, no splicing -- prefix-only cache, expected to get
~0 reuse on the document since it's mid-prompt, not a leading prefix),
(f) CacheTune-style divergence-guided (FrequencySelector, content-based
selection instead of (d)'s positional one).
SGLANG_SPLICE_WSTRUCT=0.0 python3 hotpotqa_eval.py d 32 musique

"""
"""
for arm in a b c d e f; do     python3 benchmark_eval.py "$arm" 32 triviaqa; done &> triviaqa/mistral_triviaqa_n32.log
"""
import os, sys, json, time, re, string, collections

ARM = sys.argv[1]  # a=full_recompute b=fold_only c=fixed15 d=divergence e=radix_baseline f=cachetune_style g=scatter_recompute n=DAG_NEW best=jaccard+front repair+in-place
# n (DAG_NEW, also "dag_new"): arm D's DAG reuse with no partial repair, plus
# confidence-gated full recompute -- a request whose first answer token's
# top-2 probability gap under reuse is among the least confident
# SGLANG_EVAL_GATE_FRAC (default 15%) of traffic is aborted and recomputed with
# no reuse (concurrent_eval.py). It is configured as arm D below (ARM = "d");
# ARM_TAG keeps its own rid prefix "n-".
ARM_TAG = ARM
if ARM in ("n", "dag_new", "DAG_NEW"):
    ARM_TAG, ARM = "n", "d"
    os.environ.setdefault("SGLANG_SPLICE_RMIN", "0")
    os.environ.setdefault("SGLANG_SPLICE_RMAX", "0")
    os.environ.setdefault("SGLANG_EVAL_GATE_FRAC", "0.15")
    if __name__ == "__main__":
        print("[DAG_NEW] the confidence gate runs in concurrent_eval.py only; "
              "benchmark_eval.py serves arm n as arm D with no repair", flush=True)
# best: arm D with the Jaccard score (d = 1 - Jaccard(donor ancestors, request
# prefix)) setting the budget, every scored splice repaired, the budget placed
# on question-chosen blocks (front / middle / tail / mix), and the reused rest
# borrowing the donor's slots in place -- copying it filled the KV pool and
# evicted later requests' documents on qasper/triviaqa. Every segment of a
# chained match is repaired (SGLANG_SPLICE_REPAIR_CHAIN). rid prefix "best-".
elif ARM == "best":
    ARM_TAG, ARM = "best", "d"
    os.environ.setdefault("SGLANG_SPLICE_CTX_JACCARD", "1")
    os.environ.setdefault("SGLANG_SPLICE_REPAIR_EVERY_SPLICE", "1")
    # no ProfileSplit (SGLANG_SPLICE_PROFILE_SELECT): with no saved drift
    # profiles it only ever put the whole budget at the front, and every reuse
    # path now places repair with the question-chosen blocks below. Off since
    # 2026-10-13; the q32_2wiki_supporting prof_* runs used it.
    os.environ.setdefault("SGLANG_SPLICE_PROFILE_SELECT", "0")
    os.environ.setdefault("SGLANG_SPLICE_FRONT_REPAIR", "1")
    os.environ.setdefault("SGLANG_SPLICE_GAP_INPLACE", "1")
    # every chained segment of a Phase A match is repaired, not just the last
    os.environ.setdefault("SGLANG_SPLICE_REPAIR_CHAIN", "1")
    # 2026-10-22 (adaptive_repair.md section 30): a finished request's path
    # linked through the pieces it shared in place (HANG_BORROWED), and the
    # trie stretches after a DAG hop kept by the chain planner (CHAIN_TRIE): a
    # request's next turn is then a cached prefix. =0 from outside reproduces
    # earlier arm-best runs. SGLANG_DAG_MULTI_COPY stays off: with it, turn-2
    # F1 was 0.02 lower on all 3 seeds (0.281 vs 0.301, full 0.304).
    os.environ.setdefault("SGLANG_DAG_HANG_BORROWED", "1")
    os.environ.setdefault("SGLANG_SPLICE_CHAIN_TRIE", "1")
    # middle repair (SGLANG_SPLICE_INTERIOR_REPAIR=1) keeps 64-token blocks:
    # 16-token blocks cut its recompute on 2wiki (44% -> 32%) but lost q15/q2
    # (F1 0.633 -> 0.55)
    os.environ.setdefault("SGLANG_SPLICE_REPAIR_BLOCK", "64")
    # with SGLANG_SPLICE_QUESTION_BLOCKS: blocks choose where, the Jaccard
    # budget is recomputed exactly (dag_splice._exact_units)
    os.environ.setdefault("SGLANG_SPLICE_EXACT_BUDGET", "1")
    # adaptive repair position (default since 2026-10-09): the question-chosen
    # blocks decide front / middle / tail / a mix per segment; the 16-token
    # front floor only when no block shares a question token (fallback).
    # Pass SGLANG_SPLICE_INTERIOR_REPAIR=0 SGLANG_SPLICE_QUESTION_BLOCKS=0 for
    # plain front repair.
    os.environ.setdefault("SGLANG_SPLICE_INTERIOR_REPAIR", "1")
    os.environ.setdefault("SGLANG_SPLICE_QUESTION_BLOCKS", "1")
    os.environ.setdefault("SGLANG_SPLICE_FRONT_FLOOR_MODE", "fallback")
    os.environ.setdefault("SGLANG_DAG_VERSIONS", "0")
    # no scheduling caps: take every reused piece in one round instead of one
    # per round (adaptive_repair.md section 8, scheduling limits)
    os.environ.setdefault("SGLANG_SPLICE_NO_REUSE_CAP", "1")
    os.environ.setdefault("SGLANG_SPLICE_MAX_GAPS_PER_ROUND", "64")
    # budget by question position (default since 2026-10-13, adaptive_repair.md
    # section 14): the tree's gram index finds whether the request's question
    # sits before or after its reused paragraphs (dag_splice.qpos_register),
    # and the request gets RMIN=RMAX=1.0 when it is first, no repair (RMAX 0)
    # when after: on the mixed workloads 93-101% of arm E's F1 at 12-43% lower
    # TTFT (RMAX 0.5 after: 97-98% at 9-26%; adaptive_repair.md section 16). An explicit
    # SGLANG_SPLICE_RMAX (the fixed-cap sweeps) turns it off, so those runs
    # keep one global cap; SGLANG_SPLICE_QPOS=0 does too.
    if "SGLANG_SPLICE_RMAX" not in os.environ:
        os.environ.setdefault("SGLANG_SPLICE_QPOS", "1")
    if os.environ.get("SGLANG_SPLICE_QPOS") == "1":
        os.environ.setdefault("SGLANG_DAG_GRAM_INDEX", "1")
        os.environ.setdefault("SGLANG_SPLICE_QPOS_RMIN_FIRST", "1.0")
        os.environ.setdefault("SGLANG_SPLICE_QPOS_RMAX_FIRST", "1.0")
        os.environ.setdefault("SGLANG_SPLICE_QPOS_RMAX_AFTER", "0")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
DATASET = sys.argv[3] if len(sys.argv) > 3 else "hotpotqa"
# hotpotqa|musique|squad|2wikimultihopqa|nq|triviaqa|msmarco|qasper|narrativeqa

# "rotate" (default): each document is pre-ingested BEHIND one of 4 real
# preambles (0/2/3/5-shot, donor_preamble_idx) and each question's prompt uses
# a DIFFERENT one (recipient_preamble_idx), so the recipient DAG-hops onto a
# donor node whose parent is a real preamble node -- tree.ancestor_tokens()
# returns it instead of [] and d_struct varies per splice instead of being
# pinned at 1.0. "none": the old standalone ingestion + zero-shot prompt +
# arm-D WSTRUCT=0.0, for reproducing earlier numbers. Also used by
# concurrent_eval.py.
DONOR_CONTEXT = os.environ.get("SGLANG_EVAL_DONOR_CONTEXT", "rotate")
assert DONOR_CONTEXT in ("rotate", "none"), DONOR_CONTEXT


# SGLANG_EVAL_ISOLATE=1: flush the KV cache before every request, so the only
# KV a request can reuse is what it set up for itself (the four preambles --
# exact reuse -- and its own document behind its donor preamble -- the one
# splice). Without it, later questions on the same paper reuse earlier
# questions' document KV through ordinary prefix / DAG matches that are never
# scored or dumped, and arm A (C++ tree on, SGLANG_DAG_SPLICE=0 only gates
# Phase B) can itself DAG-hop onto that KV -- so arm A was not a clean
# full-recompute reference. Isolated arm A caches nothing, so every one of
# its requests is computed from scratch.
ISOLATE = os.environ.get("SGLANG_EVAL_ISOLATE", "0") == "1"
# SGLANG_EVAL_ONLY_QI="2,26": run only these request indices (of the first N),
# keeping their own qi -- so rid, preamble rotation and dataset example are
# the same as in the full run. Meant for single-request sweeps with ISOLATE=1
# (without it, skipped requests would change what's in the cache).
_only = os.environ.get("SGLANG_EVAL_ONLY_QI")
ONLY_QI = {int(x) for x in _only.split(",") if x.strip()} if _only else None
# SGLANG_EVAL_DUMP_PROMPTS=<path>: append each request's prompt token ids and
# its document's [doc_start, doc_end) to this JSONL, then exit -- no engine is
# started and nothing is generated (offline analysis of the exact prompts).
DUMP_PROMPTS = os.environ.get("SGLANG_EVAL_DUMP_PROMPTS")


def donor_preamble_idx(qi):
    return qi % 4


def recipient_preamble_idx(qi):
    # Always a different variant than the donor's (the same one would be a
    # plain trie extension, no splice), cycling through all three others so
    # every donor/recipient pairing -- hence a spread of lca_len -- occurs.
    return (qi % 4 + 1 + (qi // 4) % 3) % 4

os.environ.setdefault("HF_HOME", "/workspace/hf_cache")  # local disk; NFS home is quota-limited
if ARM == "e":
    # Baseline: SGLang's stock (non-DAG-extended) RadixAttention prefix
    # cache -- no experimental tree, no splicing at all. Phase A's DAG merge
    # (radix_cache_cpp.py's tree_walk_dag) runs unconditionally whenever the
    # experimental C++ tree is in use, regardless of SGLANG_DAG_SPLICE (that
    # var only gates Phase B) -- so disabling splicing for a true baseline
    # means not using the DAG-extended tree at all, not just flipping
    # SGLANG_DAG_SPLICE=0. The document still gets pre-warmed (below), but
    # since it sits mid-prompt (after sys_text), a plain prefix cache can
    # only ever match a LEADING prefix -- it should get ~0 reuse on the
    # document itself, unlike arms b/c/d's infix matching.
    os.environ["SGLANG_EXPERIMENTAL_CPP_RADIX_TREE"] =  "0"
else:
    
    os.environ["SGLANG_EXPERIMENTAL_CPP_RADIX_TREE"] = "1"
if ARM == "a" or ARM == "e":
    os.environ["SGLANG_DAG_SPLICE"] = "0"
else:
    os.environ["SGLANG_DAG_SPLICE"] = "1"
    os.environ["SGLANG_SPLICE_FOLD_ENABLE"] = "1"
    os.environ["SGLANG_SPLICE_GAP_FOLD_ENABLE"] = "1"
    # setdefault so a diagnostic run can export SGLANG_SPLICE_VALIDATE=1
    # from outside without editing this file.
    os.environ.setdefault("SGLANG_SPLICE_VALIDATE", "0")
    os.environ["SGLANG_SPLICE_MIN_REUSE"] = "16"
    # Insert-path fix in the C++ DAG tree (tree_v2.cpp writing_through): stop
    # fragmenting documents into ~1,400 tiny nodes, merge only whole nodes,
    # and descend into an existing child instead of re-anchoring. On by
    # default for arm D (validated: qasper TTFT 0.519->0.211s, no hang --
    # see vldb_submission/experiment4_split_fix/). Left off for the two
    # ablation controls (measured without it, defined by their own insert
    # path) AND for arm C: its fixed 15% budget over the fix's much-larger
    # merged nodes did not finish in 600s on 6 multinews requests (13,090
    # splice-dump records vs 5 without the fix; fix-off finished in 143s,
    # same n) -- cause not root-caused, so arm C keeps the original tree
    # until it is. SGLANG_DAG_SPLIT_FIX=1 from outside re-enables it for a
    # one-off test.
    if (ARM != "c"
            and os.environ.get("SGLANG_SPLICE_CONTENT_INDEX_ONLY") != "1"
            and os.environ.get("SGLANG_SPLICE_PLAIN_INSERT") != "1"):
        os.environ.setdefault("SGLANG_DAG_SPLIT_FIX", "1")
    # KV-ownership correctness fixes (2026-09-28), on for every splicing arm.
    # setdefault: pass =0 from outside to reproduce pre-fix runs.
    #   FOLD_ACCOUNTING_FIX: splice_fold_len was never reset after
    #     cache_unfinished_req adopted the fold copies, so cache_finished_req
    #     freed ~a document of tree-owned slots per folded request.
    #   SAFE_INSERT (plain-insert trees only): never store a KV slot in a
    #     second tree node.
    #   SPLIT_REINDEX: split_node left the suffix half's content-index offsets
    #     measured from the old node start, so the content-hash scan could no
    #     longer find content that did not begin right at the prefix match.
    os.environ.setdefault("SGLANG_SPLICE_FOLD_ACCOUNTING_FIX", "1")
    os.environ.setdefault("SGLANG_DAG_SAFE_INSERT", "1")
    os.environ.setdefault("SGLANG_DAG_SPLIT_REINDEX", "1")
    # DAG read-path fixes, for the arms that compare DAG against DAG (C, D):
    #   HOP_AFTER_SPLIT: try the DAG hop right after a split; without it the
    #     first lookup missed the document and Phase B then skipped it too.
    #   SAME_POS_HOPS: share a donor in place only at the same position; a
    #     shifted document is copied and rotated (fold path) instead of
    #     rotating the donor's shared K in place.
    # Harmless for the content-index control (it never takes DAG hops).
    if ARM in ("c", "d"):
        os.environ.setdefault("SGLANG_DAG_HOP_AFTER_SPLIT", "1")
        os.environ.setdefault("SGLANG_DAG_SAME_POS_HOPS", "1")
if ARM == "c":
    os.environ["SGLANG_SPLICE_DIVERGENCE_ENABLE"] = "1"
    os.environ["SGLANG_SPLICE_RMIN"] = "0.15"
    os.environ["SGLANG_SPLICE_RMAX"] = "0.15"
    # Same tree as arm D (hybrid: plain inserts + DAG hops), so Experiment 1a
    # compares repair policies only. =0 from outside restores the old,
    # fragmented arm-C tree.
    os.environ.setdefault("SGLANG_SPLICE_PLAIN_INSERT", "1")
elif ARM == "d":
    # d_struct averaged over the spliced chunk instead of taken at its first
    # token (divergence.py compute_d_struct). =boundary restores the original.
    os.environ.setdefault("SGLANG_SPLICE_DSTRUCT_MODE", "chunk")
    os.environ["SGLANG_RAG_CORPUS_EVICTION_ENABLE"] = "0"
    os.environ["SGLANG_SPLICE_DIVERGENCE_ENABLE"] = "1"
    os.environ.setdefault("SGLANG_SPLICE_RMIN", "0.0")
    # setdefault (not direct assignment) so a sweep can pass
    # SGLANG_SPLICE_RMAX from outside without editing this file.
    os.environ.setdefault("SGLANG_SPLICE_RMAX", "0.30")
    # 0.0 only for DONOR_CONTEXT=none: standalone-ingested documents have no
    # ancestor, so d_struct is a constant 1.0 there (see DONOR_CONTEXT above).
    os.environ.setdefault("SGLANG_SPLICE_WSTRUCT", "0.5" if DONOR_CONTEXT == "rotate" else "0.0")
    # Arm best uses the DAG's merging insert (one node per shared chunk, with
    # an edge per parent) since 2026-10-21, after the insert was made to
    # merge only where the lookup hops (tree_v2.cpp writing_through). Runs
    # before that used plain inserts; pass =1 from outside to reproduce them.
    # The content-hash control (SGLANG_SPLICE_CONTENT_INDEX_ONLY) always
    # inserts plainly.
    os.environ.setdefault("SGLANG_SPLICE_PLAIN_INSERT", "0" if ARM_TAG == "best" else "1")
    # Document versions (dag_splice.py SGLANG_DAG_VERSIONS): share the cached
    # version closest to the request's context, build a better one in the
    # background when idle. Divergence-guided repair still applies to the
    # chosen version. Measured equal to plain arm D on single-batch runs
    # (vldb_submission/experiment5/versions_ce/). =0 restores plain arm D.
    os.environ.setdefault("SGLANG_DAG_VERSIONS", "1")

# Real per-splice recompute ratio (n_front_applied+n_back_applied)/n_chunk,
# vs. the coarse (prompt_tokens-cached_tokens)/prompt_tokens proxy elsewhere --
# that proxy conflates genuinely novel/uncacheable document content with the
# divergence-guided trim's own deliberate recompute choice. setdefault so a
# caller can point this at a persistent path instead of our per-run temp one.
_SPLICE_DUMP_PRESET = "SGLANG_SPLICE_DUMP_JSONL" in os.environ
os.environ.setdefault(
    "SGLANG_SPLICE_DUMP_JSONL",
    f"/tmp/sglang_splice_dump_{ARM}_{DATASET}_{N}_{os.getpid()}.jsonl",
)
SPLICE_DUMP_PATH = os.environ["SGLANG_SPLICE_DUMP_JSONL"]


def ancestor_diagnostic(dump_path, rids):
    """Of the scored splice records for these rids, how many got a real donor
    ancestor (lca_len>0: tree.ancestor_tokens() returned something sharing a
    prefix with the recipient's context), and the mean d_struct. Spans that
    were spliced but never scored carry d_struct=null and count only toward
    n_unscored. Must run BEFORE cleanup_splice_dump() deletes the file."""
    n_total = n_real_ancestor = n_unscored = 0
    d_structs = []
    if not dump_path or not os.path.exists(dump_path):
        return {"n_total": 0, "n_real_ancestor": 0, "mean_d_struct": None, "n_unscored": 0}
    with open(dump_path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("rid") not in rids:
                continue
            if rec.get("d_struct") is None:
                n_unscored += 1
                continue
            n_total += 1
            d_structs.append(rec.get("d_struct", 1.0))
            if rec.get("lca_len", 0) > 0:
                n_real_ancestor += 1
    return {
        "n_total": n_total,
        "n_real_ancestor": n_real_ancestor,
        "mean_d_struct": round(sum(d_structs) / len(d_structs), 4) if d_structs else None,
        "n_unscored": n_unscored,
    }


# dag_splice.py dump records that describe no reused span: version choices
# and stores (SGLANG_DAG_VERSIONS), the version study's measurements and
# tree-size samples (SGLANG_SPLICE_TREE_SIZE_DUMP)
_NON_SPLICE_PATHS = ("version_pick", "version_store", "xver_measure", "tree_size")


def _load_splice_records(dump_path, rids):
    """This run's own splice-dump records, one per distinct (rid, donor_id,
    q_off) span, in file order. The scheduler re-runs match_prefix on a
    request every scheduling round it is queued or chunked, and every run
    appends a record, so the same span can appear several times. Counting
    each copy inflated n_splice_events past n and prefill_saved_frac past
    100%. The last record per span is kept: it comes from the round that
    actually admitted the request."""
    latest = {}
    try:
        with open(dump_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("rid") not in rids:
                    continue
                if rec.get("path") in _NON_SPLICE_PATHS:
                    continue
                latest[(rec["rid"], rec.get("donor_id"), rec.get("q_off"))] = rec
    except FileNotFoundError:
        pass
    return list(latest.values())


def compute_real_recompute_pct(dump_path, rids):
    """Aggregate real applied recompute / n_chunk over this run's own rids
    only (the dump file may be shared/stale from another run). Each record
    comes from exactly one of two producers, never both: _score_and_trim's
    n_front_applied/n_back_applied (arms c/d/f, contiguous trim), or
    _score_and_partition's n_recompute_applied (arm g, scatter) -- summing
    whichever is present (the other is None/absent) is safe. Repeated
    records for one span are collapsed first; see _load_splice_records."""
    total_applied = total_chunk = 0
    records = _load_splice_records(dump_path, rids)
    for rec in records:
        total_applied += (
            (rec.get("n_front_applied") or 0)
            + (rec.get("n_back_applied") or 0)
            + (rec.get("n_recompute_applied") or 0)
        )
        total_chunk += rec.get("n_chunk", 0)
    pct = round(100 * total_applied / total_chunk, 1) if total_chunk else None
    return pct, len(records)


def compute_kept_span_tokens_by_rid(dump_path, rids):
    """Per-rid total kept-span tokens (the matched span minus whatever was
    actually recomputed within it), for prefill_saved_frac -- see
    UNIFY_REUSE_METRIC.md. Unlike compute_real_recompute_pct's run-wide
    ratio, this is per-request: forwarded_tokens = prompt_tokens - kept, so
    a request with no splice event at all naturally gets kept=0 (nothing was
    reused, the whole prompt was forwarded), and a request the DAG never
    touched needs no special-casing here. Distinct spans of one request add
    up; repeated records for the same span count once (_load_splice_records).
    Callers clamp the result to the request's prompt_tokens."""
    kept = {}
    for rec in _load_splice_records(dump_path, rids):
        applied = ((rec.get("n_front_applied") or 0)
                   + (rec.get("n_back_applied") or 0)
                   + (rec.get("n_recompute_applied") or 0))
        n_chunk = rec.get("n_chunk", 0)
        kept[rec["rid"]] = kept.get(rec["rid"], 0) + max(0, n_chunk - applied)
    return kept


def cleanup_splice_dump():
    if not _SPLICE_DUMP_PRESET:
        try:
            os.remove(SPLICE_DUMP_PATH)
        except OSError:
            pass


if ARM == "f":
    # CacheTune-style: same divergence-guided budget as arm (d), but the
    # BoundaryBandSelector's purely positional front/back-edge choice is
    # swapped for FrequencySelector's content-based (FFT high-pass residual)
    # choice of which chunk positions to recompute. See divergence.py's
    # FrequencySelector docstring for the approximation this makes and its
    # known limitation (only the trailing contiguous run of its selection
    # ever gets applied, same constraint BoundaryBandSelector has).
    os.environ["SGLANG_SPLICE_DIVERGENCE_ENABLE"] = "1"
    os.environ.setdefault("SGLANG_SPLICE_RMIN", "0.0")
    os.environ.setdefault("SGLANG_SPLICE_RMAX", "0.30")
    os.environ["SGLANG_SPLICE_SELECTOR"] = "frequency"
elif ARM == "g":
    # Scatter-recompute (next_gameplan.md item #2, Phase-B micro-chunk
    # decomposition MVP): same FrequencySelector content-based selection as
    # arm (f), but SGLANG_SPLICE_SCATTER_ENABLE=1 makes dag_splice.py
    # actually apply the selector's real (possibly non-contiguous) chosen
    # positions -- decomposed into alternating KEEP/RECOMPUTE islands folded
    # across scheduling rounds -- instead of collapsing to a single trailing
    # contiguous run the way (f) still does. Phase A (radix_cache_cpp.py)
    # is unchanged; see dag_splice.py's _score_and_partition/
    # _splice_fold_scatter docstrings for the mechanism.
    os.environ["SGLANG_SPLICE_DIVERGENCE_ENABLE"] = "1"
    os.environ.setdefault("SGLANG_SPLICE_RMIN", "0.0")
    os.environ.setdefault("SGLANG_SPLICE_RMAX", "0.30")
    os.environ["SGLANG_SPLICE_SELECTOR"] = "frequency"
    #os.environ["SGLANG_SPLICE_SCATTER_ENABLE"] = "1"

from datasets import load_dataset
from sglang.srt.entrypoints.engine import Engine
from transformers import AutoTokenizer

"""
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL = "meta-llama/Llama-3.1-70B-Instruct"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
MODEL = "Qwen/Qwen2.5-14B-Instruct"
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL = "mistralai/Mixtral-8x7B-Instruct-v0.1" 
MODEL = "google/gemma-2-9b-it"
MODEL = "google/gemma-2-27b-it"
MODEL = "microsoft/Phi-3.5-mini-instruct"
MODEL = "microsoft/phi-4"
MODEL = "ai21labs/AI21-Jamba-1.5-Mini"
MODEL = "THUDM/glm-4-9b-chat"
"""
#MODEL = "google/gemma-2-9b-it"
#MODEL = "ai21labs/AI21-Jamba-1.5-Mini"
#MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#MODEL = "Qwen/Qwen3-8B"
MODEL = "Qwen/Qwen2.5-32B-Instruct"

#MODEL= "Qwen/Qwen3-0.6B"
MODEL = os.environ.get("SGLANG_EVAL_MODEL", MODEL)

# In-place DAG sharing (2026-09-30), for the DAG arms C/D: K is cached
# without RoPE and FlashInfer applies it in-kernel by position, so a DAG hop
# shares the donor's KV in place at any offset instead of copying and
# rotating it (see inplace_share_2026-09-30/ under experiment1). Only models
# with plain RoPE on Qwen2/Qwen3/Llama/Mistral code (the flag asserts
# otherwise): Llama 3.1+ uses "llama3" scaled RoPE, which FlashInfer's fused
# RoPE lacks, so it stays off there. Not for the content-index control, which
# takes no DAG hops and stays the copying baseline. setdefault: pass =0 from
# outside to reproduce copy-based arm C/D runs.
# (Mistral-7B v0.1 uses sliding-window attention, which the flag rejects.)
# On by default since the in-place progress fix (cache_unfinished_req's
# inplace_progress_len): `d 12 multinews` used to run the pool dry.
# Validated on Qwen2.5-14B qasper/multinews
# (experiment1-DAG+ContentHash/inplace_share_rerun_2026-09-30/).
_INPLACE_MODELS = ("Qwen2", "Qwen3", "Mistral-7B-Instruct-v0.3", "Llama-2",
                   "Meta-Llama-3-", "TinyLlama")
if (ARM in ("c", "d")
        and os.environ.get("SGLANG_SPLICE_CONTENT_INDEX_ONLY") != "1"
        and any(m in MODEL for m in _INPLACE_MODELS)):
    os.environ.setdefault("SGLANG_DAG_INPLACE_SHARE", "1")
#MODEL = "moonshotai/Moonlight-16B-A3B"
#MODEL = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
#MODEL = "Qwen/Qwen2.5-14B-Instruct"
#MODEL="mistralai/Mistral-7B-Instruct-v0.3"
#MODEL="TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ"
#MODEL = "meta-llama/Llama-3.1-70B-Instruct"
#MODEL = "01-ai/Yi-34B"

# Decode budget per dataset. Entity-answer datasets keep the original 24;
# free-form/abstractive ones need room to finish a sentence, otherwise the
# answer gets cut mid-preamble (same failure mode as the max_new_tokens=12
# bug in M4 round 3, just at a different length scale).
DATASET_MAX_NEW_TOKENS = {
    "msmarco": 48,
    "qasper": 64,
    "narrativeqa": 64,
    "samsum": 128,
    "multinews": 512,
}
MAX_NEW_TOKENS = DATASET_MAX_NEW_TOKENS.get(DATASET, 48)

# Char cap on doc_text for datasets whose evidence docs are very long
# (TriviaQA wiki pages, QASPER full papers, MultiNews' concatenated source
# articles). Keeps the permanently-pinned corpus inside the GPU-HBM token
# budget (rag_corpus.py has no host-tier offload) and keeps per-question
# prefill comparable across datasets.
DATASET_MAX_DOC_CHARS = {
    "triviaqa": 6000,
    "qasper": 8000,
    "nq": 8000,
    "multinews": 8000,
}
MAX_DOC_CHARS = DATASET_MAX_DOC_CHARS.get(DATASET)

# Datasets whose aggregate pre-warmed corpus is large enough that ordinary
# LRU caching evicts documents before their own query arrives -- confirmed
# live for multinews (32 docs x ~2000 tokens post-cap = ~64K tokens): 5925
# [EVICT] log lines and zero successful splices across every arm at N=32.
# These use RagCorpus's real permanent pinning (Engine.rag_corpus_ingest,
# a new scheduler RPC -- see io_struct.py/scheduler.py/rag_corpus.py)
# instead of relying on ordinary caching to keep the pre-warmed doc alive.
RAG_CORPUS_PIN_DATASETS = {"multinews"}
# Was a hardcoded absolute token count (30_000, ~75% of the measured
# max_total_num_tokens=40216 for Qwen2.5-32B on this box) -- confirmed live
# (see PROJECT_STATUS_NEW.md) this starves the pool's elastic headroom under
# concurrency: with 75% permanently pinned, only ~10K tokens are left for
# ALL concurrent request traffic combined, so as concurrency rises past the
# ~c8 level this was tuned for, requests queue behind admission control and
# TTFT balloons -- worse than any recompute savings the pinning buys.
# Now expressed as a fraction of the live KV pool
# (token_to_kv_pool_allocator.size, resolved at RagCorpus-construction time
# in scheduler.py::rag_corpus_ingest) instead of an absolute count, so the
# same value is portable across models/GPUs without re-measuring per box.
# An earlier 300_000-token absolute value (7.5x the whole pool) never
# tripped RagCorpusBudgetError at all -- pinning just kept succeeding past
# the real ceiling until the scheduler could no longer admit ANY further
# prefill and retried it forever (a livelock, not a clean failure -- had to
# be killed manually), so a too-large fraction here can reproduce that same
# failure mode. Override via SGLANG_RAG_CORPUS_MAX_PINNED_FRACTION for
# sweeping; this still does NOT auto-scale with N or MAX_DOC_CHARS.
RAG_CORPUS_MAX_PINNED_FRACTION = float(
    os.environ.get("SGLANG_RAG_CORPUS_MAX_PINNED_FRACTION", "0.3")
)

# Prompt wording per answer style. The "only the entity" instruction that
# tripled F1 on musique (M4 round 3) is wrong for free-form datasets.
# samsum/multinews carry their own full instruction in the `q` field itself
# (see their loaders) -- ANSWER_INSTRUCTION stays empty for them so the
# prompt doesn't read "Question: Summarize ... Answer with only the entity".
if DATASET in ("samsum", "multinews"):
    ANSWER_INSTRUCTION = ""
elif DATASET in ("msmarco", "qasper", "narrativeqa"):
    ANSWER_INSTRUCTION = "\nAnswer briefly in one short sentence, no explanation:"
else:
    ANSWER_INSTRUCTION = "\nAnswer with only the entity, no explanation:"

# Summarization prompts go through the model's chat template. As a raw
# completion prompt, instruction-tuned models often don't summarize at all:
# Qwen3-8B on multinews mostly continued the instruction ("Make sure to
# include the key points...", or just "Answer:"), low-confidence text whose
# wording flips on bf16-level noise, so arm D at r=1.0 disagreed with arm A
# on 13/32 requests with the splice fully recomputed. QA datasets keep the
# raw prompt their existing results were measured with.
# SGLANG_EVAL_CHAT_TEMPLATE=1/0 overrides either way.
_chat_env = os.environ.get("SGLANG_EVAL_CHAT_TEMPLATE")
USE_CHAT_TEMPLATE = (DATASET in ("samsum", "multinews")) if _chat_env is None else _chat_env == "1"


def chat_wrap(tok):
    """(head, tail) text the chat template puts around one user turn, with the
    assistant turn opened -- thinking off for templates that take
    enable_thinking (Qwen3), ignored by the rest. Wrapped around sys_text and
    q_text only, so doc_ids stay exactly the pre-warmed document tokens."""
    marker = "\x00USER_CONTENT\x00"
    text = tok.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    head, tail = text.split(marker)
    return head, tail


def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


TRUNCATE_BUFFER_WORDS = 1
TRUNCATE_MIN_WORDS = 3


def truncate_for_scoring(pred, gold):
    """Score only the leading answer, not any rambling continuation.

    KV-cache reuse (even working correctly) can nudge greedy decoding at the
    stop-vs-continue boundary right after a correct short answer -- e.g.
    "Fletcher Webster Daniel Fletcher Webster, commonly known as..." instead
    of stopping at "Fletcher Webster". Bag-of-words F1/ROUGE-L punish that
    extra text as if it were wrong, drowning out an otherwise-correct
    answer. Cap length relative to the gold answer's own word count (plus a
    small buffer for minor phrasing differences) rather than a flat cap --
    a fixed 8-word window still let enough rambling through to leave F1 at
    0.4 for a 2-word gold; scaling to gold length gets that same case to
    0.8, and doesn't clip legitimately longer gold answers.
    """
    pred = pred.split("\n", 1)[0]
    max_words = max(len(gold.split()) + TRUNCATE_BUFFER_WORDS, TRUNCATE_MIN_WORDS)
    return " ".join(pred.split()[:max_words])


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p)
    rec = num_same / len(g)
    return 2 * prec * rec / (prec + rec)


def _lcs_len(a, b):
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    lcs = _lcs_len(p, g)
    if lcs == 0:
        return 0.0
    prec = lcs / len(p)
    rec = lcs / len(g)
    return 2 * prec * rec / (prec + rec)


def score_against_golds(pred_text, golds):
    """Max F1/ROUGE-L over all acceptable gold answers.

    TriviaQA (aliases), NarrativeQA (2 reference answers), MS MARCO and
    QASPER (multiple annotators) all have several equally-correct golds --
    scoring against only golds[0] would systematically understate every arm
    equally on those datasets, and unequally whenever KV reuse nudges the
    model toward a different-but-valid alias. Truncation is applied per-gold
    (each gold implies its own length cap). Single-gold datasets pass a
    1-element list and behave exactly as before.
    """
    best = {"f1": -1.0, "rouge_l": 0.0, "scored_pred": "", "gold": golds[0]}
    for gold in golds:
        sp = truncate_for_scoring(pred_text, gold)
        f = f1(sp, gold)
        if f > best["f1"]:
            best = {"f1": f, "rouge_l": rouge_l(sp, gold), "scored_pred": sp, "gold": gold}
    return best


# SGLANG_EVAL_CAP_MODE: where the MAX_DOC_CHARS window sits in a too-long
# document. "answer" (default since 2026-10-09): centered on the first
# occurrence of the caller's anchors (gold answer / evidence text) -- oracle
# selection, like SGLANG_EVAL_HOTPOT_DOCS=supporting; falls back to the head
# when no anchor occurs in the document. "head" (what earlier runs used): the
# first MAX_DOC_CHARS chars, which drops the answer for 4/16 triviaqa and 2/16
# qasper questions -- pass it to reproduce pre-2026-10-09 numbers.
CAP_MODE = os.environ.get("SGLANG_EVAL_CAP_MODE", "answer")
assert CAP_MODE in ("head", "answer"), CAP_MODE


def _cap(doc_text, anchors=()):
    if not (MAX_DOC_CHARS and len(doc_text) > MAX_DOC_CHARS):
        return doc_text
    start = 0
    if CAP_MODE == "answer":
        low = doc_text.lower()
        hits = [p for p in (low.find(a.lower()) for a in anchors if a and a.strip()) if p >= 0]
        if hits:
            start = max(0, min(min(hits) - MAX_DOC_CHARS // 2, len(doc_text) - MAX_DOC_CHARS))
    window = doc_text[start:start + MAX_DOC_CHARS]
    if start > 0:
        window = window.split(" ", 1)[-1]  # don't start mid-word
    if start + MAX_DOC_CHARS < len(doc_text):
        window = window.rsplit(" ", 1)[0]
    return window


# ---------------------------------------------------------------------------
# Loaders. Each returns [(question, [gold, ...], doc_text), ...].
# ---------------------------------------------------------------------------

# Which of a HotpotQA / 2WikiMultihopQA question's 10 context paragraphs go in
# its document. "supporting" (default since 2026-10-09): the supporting
# paragraphs plus the earliest others, up to three, in their original order
# (2wiki's 4-hop questions keep all 4 supporting paragraphs). "first3" (what
# earlier runs used): the first three, which hold all of the answer's
# supporting paragraphs for only ~1 in 16 questions (2/16 on 2wiki), so gold
# F1 is mostly 0 -- pass it to reproduce pre-2026-10-09 numbers.
HOTPOT_DOCS = os.environ.get("SGLANG_EVAL_HOTPOT_DOCS", "supporting")
assert HOTPOT_DOCS in ("first3", "supporting"), HOTPOT_DOCS


def load_examples_hotpotqa(n):
    #ds = load_dataset("hotpot_qa", "distractor", split="validation")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    out = []
    for ex in ds:
        if ex["answer"].strip().lower() in ("yes", "no"):
            continue
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        if HOTPOT_DOCS == "supporting":
            # the answer-bearing paragraphs plus the earliest others, up to 3,
            # in their original order
            sup = set(ex["supporting_facts"]["title"])
            keep = [i for i, t in enumerate(titles) if t in sup]
            keep += [i for i in range(len(titles)) if i not in keep][:max(0, 3 - len(keep))]
            idx = sorted(keep)
        else:
            idx = range(min(3, len(titles)))  # first 3 docs only
        doc_text = " ".join(" ".join(sents[i]) for i in idx)
        if len(doc_text) < 200:
            continue
        out.append((ex["question"], [ex["answer"]], doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_musique(n):
    ds = load_dataset("dgslibisey/MuSiQue", split="validation")
    out = []
    for ex in ds:
        supporting = [p["paragraph_text"] for p in ex["paragraphs"] if p["is_supporting"]]
        doc_text = " ".join(supporting)
        if len(doc_text) < 200:
            continue
        out.append((ex["question"], [ex["answer"]], doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_musique_shuffled(n):
    """MuSiQue with ALL retrieved paragraphs (supporting + distractors, ~20
    per question) as separate doc_parts, in a per-question shuffled order.
    Each part is cached on its own (behind the donor preamble), but in the
    prompt it follows OTHER paragraphs, so the reused KV is missing the
    cross-paragraph attention it would have had -- the setting where
    reuse without repair is expected to hurt (multi-hop answers need
    information from several paragraphs)."""
    import random
    ds = load_dataset("dgslibisey/MuSiQue", split="validation")
    out = []
    for ex in ds:
        parts = [p["paragraph_text"] for p in ex["paragraphs"]]
        if sum(len(p) for p in parts) < 200:
            continue
        random.Random(len(out)).shuffle(parts)  # deterministic per question
        # parts are concatenated without a separator in the prompt; keep a
        # paragraph break inside each part instead
        parts = [p.rstrip() + "\n\n" for p in parts]
        out.append((ex["question"], [ex["answer"]], "".join(parts), parts))
        if len(out) >= n:
            break
    return out


def load_examples_squad(n):
    # Single-hop: one clean paragraph per question, already the right shape
    # (no multi-doc joining needed like hotpotqa/musique/2wikimultihopqa).
    ds = load_dataset("rajpurkar/squad", split="validation")
    out = []
    for ex in ds:
        answers = ex["answers"]["text"]
        if not answers:
            continue
        doc_text = ex["context"]
        if len(doc_text) < 200:
            continue
        # SQuAD dev has up to 3 annotator answers -- use all as golds.
        out.append((ex["question"], list(dict.fromkeys(answers)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_2wikimultihopqa(n):
    # Same shape as hotpotqa's supporting-facts setup, but context arrives as
    # a list of [title, [sentences]] pairs instead of a dict of parallel
    # title/sentences lists.
    #
    # doc_parts (4th tuple element): the up-to-3 supporting docs kept SEPARATE
    # instead of pre-joined into one doc_text. Ingesting each as its own
    # pre-warmed node means Phase A splices them in one at a time, so the
    # 2nd/3rd splice's recipient-side reference (first_dag) covers the real,
    # per-question-varying content of the earlier doc(s) instead of always
    # being capped at the fixed sys_text boundary -- see next_gameplan.md
    # item 3 (q_off=7 saturation was structural: single-doc-per-question
    # harnesses never give Phase A more than the template prefix to compare
    # against).
    ds = load_dataset("voidful/2WikiMultihopQA", split="validation")
    out = []
    for ex in ds:
        if ex["answer"].strip().lower() in ("yes", "no"):
            continue
        context = ex["context"]
        if HOTPOT_DOCS == "supporting":
            sup = {t for t, _ in ex["supporting_facts"]}
            keep = [i for i, (t, _) in enumerate(context) if t in sup]
            keep += [i for i in range(len(context)) if i not in keep][:max(0, 3 - len(keep))]
            doc_parts = [" ".join(context[i][1]) for i in sorted(keep)]
        else:
            doc_parts = [" ".join(sents) for _, sents in context[:3]]  # first 3 docs only
        doc_text = " ".join(doc_parts)
        if len(doc_text) < 200:
            continue
        out.append((ex["question"], [ex["answer"]], doc_text, doc_parts))
        if len(out) >= n:
            break
    return out


def load_examples_nq(n):
    """Natural Questions. Streamed -- the full dataset is tens of GB and the
    non-streaming path would download all of it just for N examples.

    Doc = the annotator's long-answer passage with HTML tokens stripped;
    golds = every annotator's short-answer strings. Skips questions with no
    long answer (start_token == -1) or no short answer (~half of dev, by
    design of the dataset).
    """
    ds = load_dataset("google-research-datasets/natural_questions",
                      split="validation", streaming=True)
    out = []
    for ex in ds:
        anns = ex["annotations"]
        la_list = anns["long_answer"]
        sa_list = anns["short_answers"]
        golds, span = [], None
        for i in range(len(la_list)):
            texts = [t for t in sa_list[i]["text"] if t and t.strip()]
            if texts and la_list[i]["start_token"] >= 0:
                golds.extend(texts)
                if span is None:
                    span = (la_list[i]["start_token"], la_list[i]["end_token"])
        if not golds or span is None:
            continue
        toks = ex["document"]["tokens"]
        words = [
            toks["token"][j]
            for j in range(span[0], span[1])
            if not toks["is_html"][j]
        ]
        doc_text = _cap(" ".join(words))
        if len(doc_text) < 200:
            continue
        q = ex["question"]["text"]
        if not q.endswith("?"):
            q = q + "?"
        out.append((q, list(dict.fromkeys(golds)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_triviaqa(n):
    """TriviaQA rc.wikipedia: question + wiki evidence page(s).

    Doc = first wiki page, char-capped (pages run to tens of KB). Golds =
    canonical value + all aliases; scored as max over golds since any alias
    is a correct answer.
    """
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.wikipedia", split="validation")
    out = []
    for ex in ds:
        contexts = ex["entity_pages"]["wiki_context"]
        if not contexts:
            continue
        ans = ex["answer"]
        golds = [ans["value"]] + [a for a in ans.get("aliases", []) if a]
        doc_text = _cap(contexts[0], golds)
        if len(doc_text) < 200:
            continue
        out.append((ex["question"], list(dict.fromkeys(golds)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_msmarco(n):
    """MS MARCO QA v2.1: question + the human-selected passage(s).

    Doc = concatenation of is_selected passages (falls back to nothing ->
    skip if the annotator selected none). Skips unanswerable items
    ("No Answer Present."). Answers are short free-form sentences, not
    entities -- MAX_NEW_TOKENS and the prompt instruction are adjusted for
    this dataset (see top of file).
    """
    ds = load_dataset("microsoft/ms_marco", "v2.1", split="validation")
    out = []
    for ex in ds:
        answers = [a for a in ex["answers"]
                   if a and a.strip() and a.strip() != "No Answer Present."]
        if not answers:
            continue
        p = ex["passages"]
        selected = [p["passage_text"][i] for i in range(len(p["is_selected"]))
                    if p["is_selected"][i] == 1]
        doc_text = " ".join(selected)
        if len(doc_text) < 200:
            continue
        out.append((ex["query"], list(dict.fromkeys(answers)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_qasper(n):
    """QASPER: questions over full NLP papers.

    Doc = title + abstract + leading full-text paragraphs, char-capped (full
    papers would dominate the pinned-corpus HBM budget). Golds = each
    annotator's extractive spans (joined) or free_form_answer; unanswerable
    and yes/no questions skipped, same policy as hotpotqa's yes/no skip.
    Scoring caveat: abstractive golds make F1 noisy here -- see module
    docstring.
    """
    ds = load_dataset(
    "parquet",
    data_files="hf://datasets/allenai/qasper@refs/convert/parquet/qasper/validation/*.parquet",
    split="train",
)
    out = []
    for ex in ds:
        paras = []
        for sec in ex["full_text"]["paragraphs"]:
            paras.extend(sec)
        full_doc = " ".join([ex["title"], ex["abstract"]] + paras)
        doc_text = _cap(full_doc)
        if len(doc_text) < 200:
            continue
        qas = ex["qas"]
        for qi in range(len(qas["question"])):
            golds, anchors = [], []
            for ann in qas["answers"][qi]["answer"]:
                if ann.get("unanswerable"):
                    continue
                if ann.get("yes_no") is not None:
                    continue
                spans = [s for s in ann.get("extractive_spans", []) if s.strip()]
                if spans:
                    golds.append(" ".join(spans))
                elif ann.get("free_form_answer", "").strip():
                    golds.append(ann["free_form_answer"].strip())
                # annotators' evidence paragraphs first, then the spans
                anchors += [e for e in ann.get("evidence", []) if e.strip()] + spans
            if not golds:
                continue
            # CAP_MODE=answer: a per-question window, so two questions on the
            # same paper can get different documents
            q_doc = _cap(full_doc, anchors) if CAP_MODE == "answer" else doc_text
            out.append((qas["question"][qi], list(dict.fromkeys(golds)), q_doc))
            if len(out) >= n:
                break
        if len(out) >= n:
            break
    return out


def load_examples_narrativeqa(n):
    """NarrativeQA: questions over books/movie scripts.

    Doc = the provided human-written SUMMARY, not the full story -- full
    stories are 50-100K+ tokens each and there is no host-tier offload for
    the pinned corpus (rag_corpus.py), so they simply don't fit. The summary
    setting is a recognized configuration of this benchmark. Golds = the two
    reference answers. Abstractive -> larger decode budget (see top).
    """
    # Streaming: a non-streaming load materializes Arrow for all three splits
    # (each row embeds the full story text -> many GB) just to read n rows.
    ds = load_dataset("deepmind/narrativeqa", split="validation", streaming=True)
    out = []
    for ex in ds:
        doc_text = _cap(ex["document"]["summary"]["text"])
        if len(doc_text) < 200:
            continue
        golds = [a["text"] for a in ex["answers"] if a["text"].strip()]
        if not golds:
            continue
        out.append((ex["question"]["text"], list(dict.fromkeys(golds)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_samsum(n):
    """SAMSum: dialogue summarization. Doc = the dialogue transcript, gold =
    the human-written summary. `q` carries the full instruction itself
    (see ANSWER_INSTRUCTION above) since "Question: Summarize..." doesn't
    need a separate answer-style suffix the way entity/short-answer
    datasets do.
    """
    ds = load_dataset("knkarthick/samsum", split="validation")
    out = []
    for ex in ds:
        doc_text = _cap(ex["dialogue"])
        gold = ex["summary"].strip()
        if len(doc_text) < 200 or not gold:
            continue
        out.append(("Summarize the conversation above in 1-2 sentences.",
                     [gold], doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_multinews(n):
    """MultiNews: multi-document news summarization
    (`alexfabbri/multi_news`, parquet auto-convert -- the dataset's own
    loading script is no longer supported by recent `datasets` versions,
    same fix qasper's loader already uses). Doc = the concatenated source
    articles (char-capped, see DATASET_MAX_DOC_CHARS), gold = the reference
    summary. Gold summaries average ~211 words (measured directly, N=60,
    range 102-333) -- a short "2-3 sentences" instruction would both score
    poorly against a much longer gold AND undercut the whole point of
    raising MAX_NEW_TOKENS to 512 (the model would just stop early well
    short of the decode length we're actually trying to stress-test), so
    the instruction asks for a detailed, gold-length-matched summary.
    """
    ds = load_dataset(
        "parquet",
        data_files="hf://datasets/alexfabbri/multi_news@refs/convert/parquet/default/validation/*.parquet",
        split="train",
    )
    out = []
    for ex in ds:
        doc_text = _cap(ex["document"])
        gold = ex["summary"].strip()
        if len(doc_text) < 200 or not gold:
            continue
        out.append(("Write a detailed summary of the articles above, "
                     "about 200 words.", [gold], doc_text))
        if len(out) >= n:
            break
    return out


def _conv_history(turns):
    """'Q: ..\\nA: ..' lines of the (question, answer) pairs before a turn."""
    if not turns:
        return ""
    return ("Previous conversation:\n"
            + "".join(f"Q: {q}\nA: {a}\n" for q, a in turns) + "\nPassage:\n")


def load_examples_topiocqa(n):
    """TopiOCQA (validation): conversational QA where a turn's gold passage
    often already served an earlier turn of the same conversation. One
    example per conversation: its last turn whose passage appeared before.
    ex[4] = {"history": that turn's conversation so far, "cached": {"turn<k>":
    the history at up to three earlier turns that used the same passage}} --
    experiment5's EXP5_CONTEXTS=conv caches the passage behind each of them."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("McGill-NLP/TopiOCQA", "data/topiocqa_valid.jsonl",
                           repo_type="dataset")
    convs = collections.OrderedDict()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            convs.setdefault(r["Conversation_no"], []).append(r)
    out = []
    for turns in convs.values():
        turns.sort(key=lambda r: int(r["Turn_no"]))
        best = None
        for t, r in enumerate(turns):
            gp = r.get("Gold_passage") or {}
            if not gp.get("text") or r["Answer"] == "UNANSWERABLE":
                continue
            earlier = [k for k in range(t) if (turns[k].get("Gold_passage") or {}).get("id") == gp.get("id")]
            if earlier:
                best = (t, earlier[-3:])
        if best is None:
            continue
        t, earlier = best
        r = turns[t]
        hist = lambda k: _conv_history([(x["Question"], x["Answer"]) for x in turns[:k]])
        golds = [r["Answer"]] + [a["Answer"] for a in r.get("Additional_answers") or []
                                 if a.get("Answer") and a["Answer"] != "UNANSWERABLE"]
        doc_text = r["Gold_passage"]["title"].replace(" [SEP] ", ": ") + ". " + r["Gold_passage"]["text"]
        out.append((r["Question"], list(dict.fromkeys(golds)), doc_text, [doc_text],
                    {"history": hist(t), "cached": {f"turn{k}": hist(k) for k in earlier}}))
        if len(out) >= n:
            break
    return out


def load_examples_coqa(n):
    """CoQA (validation): every turn of a conversation asks about the same
    story. One example per story: turn 7, with the story cached behind the
    conversation so far at turns 1, 3 and 5 (ex[4], as load_examples_topiocqa)."""
    ds = load_dataset("stanfordnlp/coqa", split="validation")
    t, out = 6, []
    for ex in ds:
        qs, ans = ex["questions"], ex["answers"]["input_text"]
        if len(qs) <= t:
            continue
        hist = lambda k: _conv_history(list(zip(qs[:k], ans[:k])))
        out.append((qs[t], [ans[t]], ex["story"], [ex["story"]],
                    {"history": hist(t), "cached": {f"turn{k}": hist(k) for k in (0, 2, 4)}}))
        if len(out) >= n:
            break
    return out


def load_examples(n):
    loaders = {
        "hotpotqa": load_examples_hotpotqa,
        "topiocqa": load_examples_topiocqa,
        "coqa": load_examples_coqa,
        "musique": load_examples_musique,
        "musique_shuffled": load_examples_musique_shuffled,
        "squad": load_examples_squad,
        "2wikimultihopqa": load_examples_2wikimultihopqa,
        "nq": load_examples_nq,
        "triviaqa": load_examples_triviaqa,
        "msmarco": load_examples_msmarco,
        "qasper": load_examples_qasper,
        "narrativeqa": load_examples_narrativeqa,
        "samsum": load_examples_samsum,
        "multinews": load_examples_multinews,
    }
    # an unknown name used to run hotpotqa silently (same bug M11 fixed in
    # hotpotqa_eval.py)
    if DATASET not in loaders:
        sys.exit(f"unsupported dataset {DATASET!r} -- must be one of {sorted(loaders)}")
    return loaders[DATASET](n)


# The four preambles (0/2/3/5-shot) of DONOR_CONTEXT=rotate, module-level so
# other drivers (vldb_submission/experiment5) build the same prompts.
##Zero-Shot
sys_text = "Answer using the context.\n\nContext:\n"

##2-shot
sys_text_2Shot = (
    "Answer using the context provided.\n\n"
    "Example 1:\n"
    "Context: The paper introduces Transformer-XL for long sequences.\n"
    "Question: What model is introduced?\n"
    "Answer: Transformer-XL\n\n"
    "Example 2:\n"
    "Context: MNMT models were compared against baseline phrase-based MT.\n"
    "Question: which multilingual approaches do they compare with?\n"
    "Answer: multilingual NMT (MNMT)\n\n"
    "Context:\n"
)
##3-shot
sys_text_3shot = (
"Answer using the context provided.\n\n"
"Example 1:\n"
"Context: The paper introduces Transformer-XL, an architecture that enables learning dependency beyond a fixed length without disrupting temporal coherence.\n"
"Question: What architecture is introduced?\n"
"Answer: Transformer-XL\n\n"
"Example 2:\n"
"Context: The authors present experiments on the QASPER dataset, comparing their method against multilingual NMT (MNMT) baselines.\n"
"Question: which multilingual approaches do they compare with?\n"
"Answer: multilingual NMT (MNMT)\n\n"
"Example 3:\n"
"Context: We train our models using AdamW optimizer with a learning rate of 3e-4 and a batch size of 32 on 8 A100 GPUs.\n"
"Question: What optimizer was used for training?\n"
"Answer: AdamW\n\n"
"Context:\n"
)
##5-shot
sys_text_5shot = (
"Answer using the context provided.\n\n"
"Example 1:\n"
"Context: The paper introduces Transformer-XL, an architecture that enables learning dependency beyond a fixed length without disrupting temporal coherence.\n"
"Question: What architecture is introduced?\n"
"Answer: Transformer-XL\n\n"
"Example 2:\n"
"Context: The authors present experiments on the QASPER dataset, comparing their method against multilingual NMT (MNMT) baselines.\n"
"Question: which multilingual approaches do they compare with?\n"
"Answer: multilingual NMT (MNMT)\n\n"
"Example 3:\n"
"Context: We train our models using AdamW optimizer with a learning rate of 3e-4 and a batch size of 32 on 8 A100 GPUs.\n"
"Question: What optimizer was used for training?\n"
"Answer: AdamW\n\n"
"Example 4:\n"
"Context: The dataset consists of 5,049 questions over 1,585 NLP papers, annotated by domain experts.\n"
"Question: How many total questions are in the dataset?\n"
"Answer: 5,049\n\n"
"Example 5:\n"
"Context: For evaluation, we compute bag-of-words F1 score and ROUGE-L against the annotated reference answers.\n"
"Question: Which metrics are used for evaluation?\n"
"Answer: bag-of-words F1 score and ROUGE-L\n\n"
"Context:\n"
)
PREAMBLE_TEXTS = (sys_text, sys_text_2Shot, sys_text_3shot, sys_text_5shot)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    chat_head, chat_tail = chat_wrap(tok) if USE_CHAT_TEMPLATE else ("", "")
    examples = load_examples(N)
    if DUMP_PROMPTS:
        engine, n_layers = None, 0  # prompts only, nothing is generated
    else:
        engine = Engine(model_path=MODEL, disable_cuda_graph=False,
                        disable_piecewise_cuda_graph=False,
                        mem_fraction_static=0.9, #tp_size=2,
                        #trust_remote_code=True,
                        log_level=os.environ.get("SGLANG_EVAL_LOG_LEVEL", "warning")) #, quantization="awq")
        n_layers = engine.tokenizer_manager.model_config.hf_config.num_hidden_layers

    # chat_head goes in front of whichever preamble a prompt uses, so the
    # donor and recipient preamble token runs are exactly the cached ones.
    preamble_ids = [tok(chat_head + t, add_special_tokens=False)["input_ids"]
                    for t in PREAMBLE_TEXTS]
    # Cache each preamble ALONE first so a document ingested behind it
    # becomes its own child node: tree.ancestor_tokens() starts at the donor
    # node's parent, so a preamble fused into the same node as the document
    # would still read as [] (d_struct=1.0).
    def cache_preambles():
        if ARM != "a" and DONOR_CONTEXT == "rotate":
            for p in preamble_ids:
                engine.generate(input_ids=p, sampling_params={"max_new_tokens": 0})

    if not ISOLATE:
        cache_preambles()

    results = []
    for qi, ex in enumerate(examples):
        if ONLY_QI is not None and qi not in ONLY_QI:
            continue
        q, golds, doc_text = ex[0], ex[1], ex[2]
        doc_parts = ex[3] if len(ex) > 3 else [doc_text]
        rid = f"{ARM_TAG}-{qi}"
        if DUMP_PROMPTS:
            # same token ids as the prompt built below, without the engine
            doc_ids = [t for part in doc_parts
                       for t in tok(part, add_special_tokens=False)["input_ids"]]
            pre = (preamble_ids[recipient_preamble_idx(qi)] if DONOR_CONTEXT == "rotate"
                   else tok(chat_head + sys_text, add_special_tokens=False)["input_ids"])
            q_ids = tok(f"\n\nQuestion: {q}" + ANSWER_INSTRUCTION + chat_tail,
                        add_special_tokens=False)["input_ids"]
            with open(DUMP_PROMPTS, "a") as f:
                f.write(json.dumps({"qi": qi, "prompt_ids": pre + doc_ids + q_ids,
                                    "doc_start": len(pre),
                                    "doc_end": len(pre) + len(doc_ids)}) + "\n")
            continue
        if ISOLATE:
            flushed = engine.flush_cache()
            assert flushed.success, f"flush_cache failed before {rid}: {flushed.message}"
            cache_preambles()
        # Ingest each part as its OWN pre-warmed node (separate max_new_tokens=0
        # prefill), not one combined request -- see load_examples_2wikimultihopqa's
        # doc_parts comment for why this matters for d_repr's recipient reference.
        # No separator between parts: tree_walk_dag naturally chains doc1's
        # donor node straight into doc2's/doc3's within one walk, and
        # radix_cache_cpp.py's match_prefix now scores/trims against the LAST
        # chained segment (see its comment), so the chain is wanted here, not
        # broken -- that's what makes first_dag/d_repr vary per question.
        # With DONOR_CONTEXT=rotate each part is ingested behind this
        # question's donor preamble, giving its node a real ancestor chain.
        donor_pre = preamble_ids[donor_preamble_idx(qi)] if DONOR_CONTEXT == "rotate" else []
        doc_ids = []
        for i, part in enumerate(doc_parts):
            part_ids = tok(part, add_special_tokens=False)["input_ids"]
            if ARM != "a":
                engine.generate(input_ids=donor_pre + part_ids, sampling_params={"max_new_tokens": 0})
                # (not under ISOLATE: the per-request flush drops the tree
                # nodes a pin refers to, and there's nothing to evict anyway)
                if DATASET in RAG_CORPUS_PIN_DATASETS and not ISOLATE:
                    # Resolved from root, so it must include the preamble
                    # the part was inserted behind.
                    result = engine.rag_corpus_ingest(
                        doc_id=f"{rid}-{i}", token_ids=donor_pre + part_ids,
                        max_pinned_fraction=RAG_CORPUS_MAX_PINNED_FRACTION,
                    )
                    if not result.success:
                        print(f"[RAG-CORPUS-PIN-FAIL] rid={rid}-{i}: {result.message}", flush=True)
            doc_ids.extend(part_ids)
        q_text = f"\n\nQuestion: {q}" + ANSWER_INSTRUCTION
        recipient_pre = (preamble_ids[recipient_preamble_idx(qi)] if DONOR_CONTEXT == "rotate"
                         else tok(chat_head + sys_text, add_special_tokens=False)["input_ids"])
        prompt_ids = (recipient_pre
                      + doc_ids
                      + tok(q_text + chat_tail, add_special_tokens=False)["input_ids"])
        t0 = time.time()
        first_chunk_time = None
        out = None
        for chunk in engine.generate(input_ids=prompt_ids,
                                      sampling_params={"max_new_tokens": MAX_NEW_TOKENS,
                                                       "temperature": 0},
                                      stream=True, rid=rid):
            if first_chunk_time is None:
                first_chunk_time = time.time()  # prefill + first decode step
            out = chunk
        dt = time.time() - t0
        ttft = first_chunk_time - t0
        text = (out.get("text", "") or "").strip()
        mi = out.get("meta_info", {})
        best = score_against_golds(text, golds)
        print(
            f"[SAMPLE {rid}] q={q!r}\n"
            f"  gold={best['gold']!r} pred={text.strip()!r}\n"
            f"  f1={best['f1']:.3f} rouge_l={best['rouge_l']:.3f} "
            f"cached={mi.get('cached_tokens')}/{mi.get('prompt_tokens')} "
            f"latency={dt:.3f}s ttft={ttft:.3f}s",
            flush=True,
        )
        results.append({
            "rid": rid, "q": q, "gold": best["gold"], "golds": golds,
            "pred": text.strip(),
            "scored_pred": best["scored_pred"],
            "f1": round(best["f1"], 3),
            "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": mi.get("prompt_tokens"),
            "cached_tokens": mi.get("cached_tokens"),
            "latency_s": round(dt, 3),
            "ttft_s": round(ttft, 3),
        })

    if DUMP_PROMPTS:
        return

    avg_f1 = sum(r["f1"] for r in results) / len(results)
    avg_rouge_l = sum(r["rouge_l"] for r in results) / len(results)
    avg_cached = sum(r["cached_tokens"] or 0 for r in results) / len(results)
    avg_prompt = sum(r["prompt_tokens"] or 0 for r in results) / len(results)
    recompute_pct = round(100 * (1 - avg_cached / avg_prompt), 1) if avg_prompt else None
    real_recompute_pct, n_splice_events = compute_real_recompute_pct(
        SPLICE_DUMP_PATH, {r["rid"] for r in results})
    kept_by_rid = compute_kept_span_tokens_by_rid(
        SPLICE_DUMP_PATH, {r["rid"] for r in results})
    ancestor_diag = ancestor_diagnostic(SPLICE_DUMP_PATH, {r["rid"] for r in results})
    print("ANCESTOR_DIAG " + json.dumps(ancestor_diag), flush=True)
    cleanup_splice_dump()

    # Deliberately NOT meta_info["cached_tokens"]: that field is a clamped
    # per-scheduling-round snapshot for DAG-touched requests (frozen across
    # chunked-prefill rounds), so it understates/misstates reuse here. Use the
    # splice path's own accounting of what was actually kept vs. recomputed
    # instead -- see UNIFY_REUSE_METRIC.md.
    for r in results:
        pt = r["prompt_tokens"] or 0
        kept = min(kept_by_rid.get(r["rid"], 0), pt)
        forwarded_tokens = pt - kept
        r["forwarded_token_layers"] = forwarded_tokens * n_layers
        r["total_token_layers"] = pt * n_layers
        r["prefill_saved_frac"] = (round(1 - r["forwarded_token_layers"] / r["total_token_layers"], 4)
                                   if r["total_token_layers"] else None)
        if ARM in ("a", "e"):   # no-splice arms: nothing should ever be "kept"
            assert r["forwarded_token_layers"] == r["total_token_layers"], (
                f"{r['rid']}: arm {ARM} matched nothing but forwarded "
                f"{r['forwarded_token_layers']} != total {r['total_token_layers']} "
                f"token-layers -- compute_kept_span_tokens_by_rid found a "
                f"spurious splice-dump record for a no-splice arm")
    saved_fracs = [r["prefill_saved_frac"] for r in results if r["prefill_saved_frac"] is not None]

    # First call pays a one-time engine warm-up cost (kernel compile/autotune)
    # unrelated to splicing; excluding it from avg_latency_s keeps the metric
    # a steady-state measure instead of an artifact that shrinks as N grows.
    warmup_latency_s = results[0]["latency_s"]
    warmup_ttft_s = results[0]["ttft_s"]
    steady = results[1:] if len(results) > 1 else results
    avg_lat = sum(r["latency_s"] for r in steady) / len(steady)
    avg_ttft = sum(r["ttft_s"] for r in steady) / len(steady)

    print("PILOT_RESULT " + json.dumps({
        "arm": ARM_TAG, "n": len(results),
        "dataset": DATASET,
        "max_new_tokens": MAX_NEW_TOKENS,
        "chat_template": USE_CHAT_TEMPLATE,
        "donor_context": DONOR_CONTEXT,
        "isolated": ISOLATE,
        "w_struct": os.environ.get("SGLANG_SPLICE_WSTRUCT"),
        "ancestor_diag": ancestor_diag,
        "avg_f1": round(avg_f1, 3), "avg_rouge_l": round(avg_rouge_l, 3),
        "cached_tokens_legacy_do_not_plot": round(avg_cached, 1),
        "recompute_pct": recompute_pct,
        "real_recompute_pct": real_recompute_pct,
        "n_splice_events": n_splice_events,
        "avg_prefill_saved_frac": (round(sum(saved_fracs) / len(saved_fracs), 4)
                                   if saved_fracs else None),
        "avg_latency_s": round(avg_lat, 3),
        "avg_ttft_s": round(avg_ttft, 3),
        "warmup_latency_s": warmup_latency_s,
        "warmup_ttft_s": warmup_ttft_s,
        "results": results,
    }))
    engine.shutdown()


if __name__ == "__main__":
    main()
