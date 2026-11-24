"""proper_concurrent_eval.py -- infix reuse between genuinely DIFFERENT requests.

concurrent_eval.py pre-caches each question's own documents with a synthetic
max_new_tokens=0 prefill and then sends the same documents, in the same order,
behind a different preamble. concurrent_eval_NEW.py drops the pre-caching but
still sends the same document right after one of 4 preambles. In both, the
only context a reused document loses is a preamble, so reuse barely hurts and
repair has nothing to fix.

Here a document is shared by several different questions, and each question
puts it next to different documents, at a different position:

- Questions are grouped (PROPER_GROUP, default 4). Every question's context is
  its own gold paragraphs + the gold paragraphs of the other questions in its
  group + PROPER_OWN_DISTRACTORS of its own dataset distractors, shuffled with
  a per-question seed. A shared paragraph therefore appears in PROPER_GROUP
  prompts, each time with different neighbors, at a different offset, under a
  different question.
- No pre-caching. In each group, one real question (wave 1) runs first; its
  prefill caches every shared paragraph under that question's own context.
  Then the rest of the group (wave 2) runs, live and concurrent; these are
  the requests that reuse another request's paragraphs as infixes -- the
  case the DAG splice and its repair are for. Groups run back to back,
  CONCURRENCY // (PROPER_GROUP - 1) at a time (PROPER_GROUP_CONCURRENCY), so
  a group's paragraphs are still cached when its wave-2 requests arrive.
- PROPER_QUESTION_FIRST=1 puts the question before the paragraphs, so the
  question itself is part of the context a reused paragraph was cached under
  (default 0: question after the paragraphs, as in the other scripts).
  PROPER_QUESTION_FIRST=mixed: even groups question first, odd groups after.
  PROPER_QUESTION_FIRST=middle: the question between the first and second
  half of the paragraphs (a closing "Answer the question above." line as in
  question-first); mixed3: groups cycle first / after / middle.
  PROPER_QUESTION_FIRST=donor_mix: every wave-2 request has its question
  first; the wave-1 request that caches the group's paragraphs has it after
  in even groups (paragraph KV with no question in its context) and first in
  odd groups (paragraph KV computed after another question). Results carry
  "donor_layout" (the group's wave-1 layout).
- PROPER_SEND_QPOS (default 1 since 2026-10-15): send each request's question
  position as custom_params {"question_end": token offset right after the
  question}; with arm best (SGLANG_SPLICE_QPOS=1) every reused chunk after that
  offset gets the question-first budget and every chunk before it the
  question-after budget, instead of the engine guessing the layout from the
  cache (dag_splice.qpos_register's 48/18 thresholds, which fail when every
  request shares one instruction, e.g. multinews). PROPER_SEND_QPOS=0: the
  engine guesses (runs before 2026-10-15). Ignored when SGLANG_SPLICE_QPOS is off.
- PROPER_RMAX_QFIRST / PROPER_RMAX_QAFTER (with PROPER_RMIN_* likewise):
  each request's splice budget bounds by its question position, sent as
  custom_params splice_rmax / splice_rmin (divergence.register_request_budget);
  unset = the engine's SGLANG_SPLICE_RMAX / RMIN.
- Paragraphs are tokenized one at a time and concatenated, so a shared
  paragraph has identical token ids in every prompt.

Datasets: hotpotqa, 2wikimultihopqa, musique (they carry gold/distractor
paragraphs with titles); qasper, triviaqa, multinews (each question's whole
char-capped document, ~2k tokens, is the shared unit -- use a smaller
PROPER_GROUP and concurrency so the prompts fit the KV pool).

Usage (same CLI as concurrent_eval.py):
    python3 proper_concurrent_eval.py <arm> <n> <dataset> [concurrency]

Output: PILOT_RESULT (all requests) with per-result "wave" and "group", plus
"wave1" / "wave2" summaries; wave 2 is the infix-reuse measurement. Compare
each arm's wave-2 answers against arm a's (full recompute).
"""
import asyncio, collections, json, os, random, re, statistics, sys, time

# Importing benchmark_eval reads sys.argv[1..3] and sets the arm's env vars;
# argv[4] (concurrency) is ours.
import benchmark_eval as base

os.environ["SGLANG_SPLICE_WSTRUCT"] = os.environ.get("SGLANG_SPLICE_WSTRUCT_NEW", "0.5")

from datasets import load_dataset
from sglang.srt.entrypoints.engine import Engine
from transformers import AutoTokenizer

from concurrent_eval_NEW import GpuMemSampler, pctl, run_one

ARM = base.ARM
N = base.N
DATASET = base.DATASET
CONCURRENCY = int(sys.argv[4]) if len(sys.argv) > 4 else N
GROUP = int(os.environ.get("PROPER_GROUP", "4"))
OWN_DISTRACTORS = int(os.environ.get("PROPER_OWN_DISTRACTORS", "2"))
_QF = os.environ.get("PROPER_QUESTION_FIRST", "0")
assert _QF in ("0", "1", "mixed", "middle", "mixed3", "donor_mix", "donor_ctx",
               "sandwich", "instr"), _QF
QUESTION_FIRST = _QF == "1"
# Request-specific text in two places (2026-10-28, rebuttal Q3):
#   sandwich  the question before the paragraphs and again after them
#   instr     a request-specific instruction unrelated to the content (persona +
#             length, picked per request) before the paragraphs, question after
# PROPER_QEND_AT=first (default) sends the end of the first request-specific
# text as question_end, so every reused chunk after it is recomputed; =last
# sends the end of the trailing question, so every chunk is kept.
QEND_AT = os.environ.get("PROPER_QEND_AT", "first")
assert QEND_AT in ("first", "last"), QEND_AT
SPREAD_ROLES = ["a history student", "a journalist", "a high-school teacher", "a travel writer",
                "a lawyer", "a museum guide", "a software engineer", "a librarian"]


def layout(group, wave=2, qi=None):
    """Where the question goes in this group's prompts (for donor_mix, in this
    wave's; for donor_ctx, in this request's): first / after / middle."""
    if _QF == "donor_ctx":
        # with PROPER_DONORS=2: one donor caches the paragraphs with its question
        # first, the other with it after (which one alternates by group); every
        # reusing request is question after, so two cached copies of each
        # paragraph differ only in the context they were computed under
        if wave == 1 and qi is not None:
            return "first" if qi - group * GROUP == group % 2 else "after"
        return "after"
    if _QF == "donor_mix":
        return "after" if wave == 1 and group % 2 == 0 else "first"
    if _QF == "mixed":
        return "first" if group % 2 == 0 else "after"
    if _QF == "mixed3":
        return ("first", "after", "middle")[group % 3]
    return {"1": "first", "0": "after", "middle": "middle",
            "sandwich": "sandwich", "instr": "instr"}[_QF]


def question_first(group):
    return layout(group) == "first"


# PROPER_TASK_BUDGET (task-aware repair, mixtask): "<task>.<layout>=r,...",
# e.g. "qa.first=1,wmt16.first=0": each listed (task, layout) gets the fixed
# share r for every reused chunk (custom_params splice_rmin = splice_rmax = r,
# which the engine prefers over its question-position budget); others keep
# the default.
TASK_BUDGET = {k: float(v) for k, v in (kv.split("=") for kv in
               os.environ.get("PROPER_TASK_BUDGET", "").split(",") if kv)}

# PROPER_REQ_SELECT (question-position ablation, Ablation2_questionPosition):
# full recompute for a PROPER_REQ_FRAC share (default 0.5 = the question-first
# share of the mixed layout) of the wave-2 requests, none for the rest, chosen
# without the question position:
#   random  each request independently, seeded by PROPER_SEED and its index
#   score   the requests whose prompt differs most from their group's wave-1
#           (donor) prompt: d = 1 - Jaccard(token sets), top PROPER_REQ_FRAC
# Sent as custom_params splice_rmin = splice_rmax = 1 or 0.
REQ_SELECT = os.environ.get("PROPER_REQ_SELECT")
assert REQ_SELECT in (None, "random", "score"), REQ_SELECT
REQ_FRAC = float(os.environ.get("PROPER_REQ_FRAC", "0.5"))


def select_requests(prompts):
    """qi of the wave-2 requests PROPER_REQ_SELECT sends to full recompute."""
    w2 = [p for p in prompts if p[2] == 2]
    if REQ_SELECT == "random":
        return {p[0] for p in w2 if random.Random(SEED * 1_000_003 + p[0] + 7).random() < REQ_FRAC}
    donor = {p[1]: set(p[5]) for p in prompts if p[2] == 1}
    d = {p[0]: 1 - len(set(p[5]) & donor[p[1]]) / len(set(p[5]) | donor[p[1]]) for p in w2}
    ranked = sorted(d, key=lambda q: -d[q])
    return set(ranked[:round(REQ_FRAC * len(ranked))])


def budget_params(qfirst):
    """custom_params for this request's question position, or None."""
    tag = "QFIRST" if qfirst else "QAFTER"
    out = {k: float(os.environ[f"PROPER_{e}_{tag}"])
           for k, e in (("splice_rmax", "RMAX"), ("splice_rmin", "RMIN"))
           if os.environ.get(f"PROPER_{e}_{tag}")}
    return out or None
SEED = int(os.environ.get("PROPER_SEED", "0"))
# PROPER_ORDER: "shuffle" (default) shuffles every prompt's paragraphs;
# "stable" keeps the shared paragraphs in one group order (as a retriever
# ranking them consistently would) and inserts each question's own
# distractors at random positions; "rotate" gives group member k the shared
# units starting from the k-th (no shared prefix, every unit cached by wave 1)
ORDER = os.environ.get("PROPER_ORDER", "shuffle")
assert ORDER in ("shuffle", "stable", "rotate"), ORDER
# PROPER_DONORS=k (> 1: the neighbour-context workload, 2026-10-20): the first
# k members of each group are wave-1 donors, each caching the group's shared
# paragraphs in its own order (donor 0 the group order, the others shuffled);
# each wave-2 member copies donor (index % k)'s order, its own distractors
# dropped in at random spots. So every reused paragraph has a cached copy whose
# neighbours match the request's, among k copies with different neighbours:
# an index that follows cached paths (the DAG) can find it, one that matches
# each paragraph alone (content hash) cannot tell the copies apart. All
# donors of a group run together before its wave 2. Overrides PROPER_ORDER.
DONORS = int(os.environ.get("PROPER_DONORS", "1"))
# PROPER_DONOR_SAME_ORDER=1: every donor caches the shared paragraphs in the
# group order (copies differ only by what else is in the donor prompt, e.g.
# PROPER_QUESTION_FIRST=donor_ctx)
DONOR_SAME_ORDER = os.environ.get("PROPER_DONOR_SAME_ORDER", "0") == "1"

PREAMBLE = "Answer the question using the context paragraphs.\n\nContext:\n"
# Prompt pieces (task_cfg): question-after = intro + ctx + units + qlabel: q +
# instr; question-first = intro + qlabel: q + ctx + units + closing + instr
# (the QA strings give the same prompts as before)

# Task workloads other than QA (2026-10-19), same shared-unit design: each
# request's own top-2 units plus its group's, plus 2 of its own next-ranked
# units, a shared unit sitting in every prompt of its group.
#   qmsum  query-based meeting summarization (LongBench qmsum, data/longbench):
#          units = ~200-word transcript chunks ranked by word overlap with the
#          query; a group's queries are on one meeting. Score ROUGE-L.
#   trec   question-type classification (TREC, 50 fine labels) with
#          retrieved in-context examples (kNN few-shot); units = labelled
#          training questions ranked by word overlap. Score accuracy.
#   wmt16  German -> English translation (newstest2016) with retrieved
#          example pairs from newstest2015. Score sentence chrF.
# "Question" = the request's own text (query, question to classify, source
# sentence); PROPER_QUESTION_FIRST places it as for QA. qmsum and wmt16 go
# through the chat template; trec is a raw few-shot completion (as LongBench
# runs it: under the chat template Llama-3 chats instead of naming the type;
# raw wmt16 with the source first degenerates into "____" lines).
TASK = DATASET if DATASET in ("qmsum", "trec", "wmt16") else None
# DATASET=mixtask (build_mixtask): all four tasks in one run, QA = musique;
# every round of 16 requests is one group of each task (4 QA, 4 summarization,
# 4 classification, 4 translation): the round's 4 wave-1 requests run
# together, then its 12 wave-2 requests together, then the next round.
MIXTASK = DATASET == "mixtask"
MIX_TASKS = ("qa", "qmsum", "trec", "wmt16")
# PROPER_FORMAT=react (with PROPER_QUESTION_FIRST=1): agent / tool-calling
# layout -- the question comes first and every paragraph arrives as a search
# tool's observation ("Action: Search[<title>]\nObservation: <paragraph>"),
# as in ReAct traces and function-calling chats, where retrieved text always
# follows the question. Paragraph tokens are unchanged (still shared across
# requests); the action lines are per-request text.
# PROPER_FOLLOWUP=1 (2026-10-22): each wave-2 request, once answered, sends a
# second chat turn (wave 3): its own prompt + its answer + the next group
# member's question. The first turn's prompt is then a cached prefix only if
# the tree kept the whole first turn walkable (SGLANG_DAG_HANG_BORROWED);
# otherwise the insert stopped at the first slot borrowed mid-node and the
# rest is spliced or recomputed again. Report wave 3 (TTFT, cached_tokens).
FOLLOWUP = os.environ.get("PROPER_FOLLOWUP", "0") == "1"
FOLLOWUP_QI = 1_000_000  # wave-3 qi = wave-2 qi + this
# turn-1 prompts longer than this get no turn 2 (Llama-3's 8k context)
FOLLOWUP_MAX_TURN1 = int(os.environ.get("PROPER_FOLLOWUP_MAX_TURN1", "7500"))
# "own" (default): turn 2 carries the system's own turn-1 answer; "gold": the
# gold answer (identical prompts across systems, needed for dumps)
FOLLOWUP_ANSWER = os.environ.get("PROPER_FOLLOWUP_ANSWER", "own")
# PROPER_TURN2_BUDGET=r (2026-10-24, adaptive_repair.md section 32c): turn 2
# gets the fixed share r for every reused chunk (splice_rmin = splice_rmax =
# r), turn 1 keeps its own budget: repair the borrowed passages only once a
# follow-up asks about them
TURN2_BUDGET = os.environ.get("PROPER_TURN2_BUDGET")
# PROPER_THINK_S=t (section 32d): turn 2 is sent t seconds after turn 1's
# answer (the user reading and typing); applies to every arm alike.
# PROPER_BG_REPAIR=1: right after turn 1's answer, re-prefill its prompt in
# the background with every reused chunk recomputed (budget 1, one output
# token, custom_params exact_insert), so turn 2 finds exact KV on the
# request's own path. Not scored; turn 2 does not wait for it.
THINK_S = float(os.environ.get("PROPER_THINK_S", "0"))
BG_REPAIR = os.environ.get("PROPER_BG_REPAIR", "0") == "1"
BG_REPAIR_QI = 2_000_000  # re-prefill qi = wave-2 qi + this

FORMAT = os.environ.get("PROPER_FORMAT", "plain")
assert FORMAT in ("plain", "react"), FORMAT
REACT_HEAD = ("Answer the question. You can search Wikipedia; the search results "
              "are shown as observations.\n\nQuestion: ")

# SGLANG_EVAL_LOGPROBS=1: also record the first answer token's top-2 logprobs
# (output tokens only, so the request's gap splices still apply)
LOGPROBS = os.environ.get("SGLANG_EVAL_LOGPROBS", "0") == "1"
# EVAL_IGNORE_EOS=1: every answer decodes exactly max_new_tokens (latency
# comparison at equal output length; the vLLM and EPIC replayers read the same
# variable). Quality numbers from such a run are not meaningful.
IGNORE_EOS = os.environ.get("EVAL_IGNORE_EOS", "0") == "1"


async def run_one_lp(engine, sem, qi, q, golds, prompt_ids, custom=None, max_new=None,
                     score=None):
    """concurrent_eval_NEW.run_one, plus "first_top" when LOGPROBS, the
    per-request budget (custom_params) when given, and the request's own
    decode budget and scorer (mixtask)."""
    if not LOGPROBS and not IGNORE_EOS and custom is None and max_new is None and score is None:
        return await run_one(engine, sem, qi, q, golds, prompt_ids)
    async with sem:
        rid = f"{ARM}-{qi}"
        t0 = time.time()
        first_chunk_time, out, first_top = None, None, None
        gen = await engine.async_generate(
            input_ids=prompt_ids,
            sampling_params={"max_new_tokens": max_new or base.MAX_NEW_TOKENS, "temperature": 0,
                             **({"ignore_eos": True} if IGNORE_EOS else {}),
                             **({"custom_params": custom} if custom else {})},
            stream=True, rid=rid,
            **({"return_logprob": True, "top_logprobs_num": 2, "logprob_start_len": -1}
               if LOGPROBS else {}))
        async for chunk in gen:
            if first_chunk_time is None:
                first_chunk_time = time.time()
            if first_top is None:
                tops = (chunk.get("meta_info") or {}).get("output_top_logprobs")
                if tops:
                    first_top = tops[0]
            out = chunk
        dt = time.time() - t0
        text = (out.get("text", "") or "").strip()
        mi = out.get("meta_info", {})
        best = (score or base.score_against_golds)(text, golds)
        return {
            "rid": rid, "q": q, "gold": best["gold"], "golds": golds,
            "pred": text, "scored_pred": best["scored_pred"],
            "completion_tokens": mi.get("completion_tokens"),
            "f1": round(best["f1"], 3), "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": mi.get("prompt_tokens"), "cached_tokens": mi.get("cached_tokens"),
            "latency_s": round(dt, 3), "ttft_s": round(first_chunk_time - t0, 3),
            "first_top": first_top,
        }


# ---------------------------------------------------------------------------
# Loaders: [(question, [golds], [gold paragraph texts], [distractor texts])].
# A paragraph's text is "Title: <title>\n<body>\n\n" so the same paragraph is
# the same string wherever it appears.
# ---------------------------------------------------------------------------
def _para(title, body):
    return f"{title}: {body.strip()}\n\n"


def load_hotpotqa(n):
    out = []
    for ex in load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"):
        if ex["answer"].strip().lower() in ("yes", "no"):
            continue
        sup = set(ex["supporting_facts"]["title"])
        paras = [(t, _para(t, " ".join(s)))
                 for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])]
        gold = [p for t, p in paras if t in sup]
        dis = [p for t, p in paras if t not in sup]
        if gold:
            out.append((ex["question"], [ex["answer"]], gold, dis))
        if len(out) >= n:
            break
    return out


def load_2wikimultihopqa(n):
    out = []
    for ex in load_dataset("voidful/2WikiMultihopQA", split="validation"):
        if ex["answer"].strip().lower() in ("yes", "no"):
            continue
        sup = {t for t, _ in ex["supporting_facts"]}
        paras = [(t, _para(t, " ".join(s))) for t, s in ex["context"]]
        gold = [p for t, p in paras if t in sup]
        dis = [p for t, p in paras if t not in sup]
        if gold:
            out.append((ex["question"], [ex["answer"]], gold, dis))
        if len(out) >= n:
            break
    return out


def load_musique(n):
    out = []
    for ex in load_dataset("dgslibisey/MuSiQue", split="validation"):
        gold = [_para(p["title"], p["paragraph_text"]) for p in ex["paragraphs"] if p["is_supporting"]]
        dis = [_para(p["title"], p["paragraph_text"]) for p in ex["paragraphs"] if not p["is_supporting"]]
        golds = [ex["answer"]] + list(ex.get("answer_aliases") or [])
        if gold:
            out.append((ex["question"], golds, gold, dis))
        if len(out) >= n:
            break
    return out


def load_long_documents(n):
    """qasper / triviaqa / multinews: no gold/distractor paragraphs, so each
    question's whole (char-capped) document is its one shareable unit and the
    group's members carry each other's documents. Qasper's questions on the
    same paper collapse to one copy of it (build_requests dedups by text)."""
    return [(q, golds, [doc.strip() + "\n\n"], []) for q, golds, doc, *_ in base.load_examples(n)]


# DATASET=mtrag: IBM's MT-RAG multi-turn RAG benchmark (TACL 2025), released
# generation tasks (default data/mtrag/RAG.jsonl from
# github.com/IBM/mt-rag-benchmark mtrag-human/generation_tasks: top-5 retrieved
# passages per turn). Prompt = MT-RAG's own template (paper appendix D.2):
# instruction, passages, the conversation so far, the current question last --
# question after. Each conversation is a group whose turns run in order (a
# chat); turn 1 is wave 1, later turns wave 2. Passages recur across turns of a
# conversation (22.9% of turns) and across conversations, so reuse is real.
MTRAG = DATASET == "mtrag"
MTRAG_FILE = os.environ.get("PROPER_MTRAG_FILE",
                            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "mtrag", "RAG.jsonl"))
MTRAG_INSTRUCTION = ("Given one or more documents and a user query, generate a response to "
                     "the query using less than 150 words that is grounded in the provided "
                     "documents. If no answer can be found in the documents, say, 'I do not "
                     "have specific information'.\n\n")
if MTRAG:
    base.MAX_NEW_TOKENS = int(os.environ.get("PROPER_MTRAG_MAX_NEW", "200"))


def build_mtrag(enc, chat_head, chat_tail, n):
    """(prompts, segments, para_ids) for the first n MT-RAG tasks, conversation by
    conversation, turns in order; same tuple layout as the other datasets."""
    tasks = [json.loads(l) for l in open(MTRAG_FILE)]
    convs = {}
    for t in tasks:
        convs.setdefault(t["conversation_id"], []).append(t)
    ordered = [t for ts in convs.values() for t in sorted(ts, key=lambda t: int(t["turn"]))][:n]
    gid = {c: i for i, c in enumerate(convs)}
    para_ids, prompts, segments = {}, [], {}
    for qi, t in enumerate(ordered):
        head = enc(chat_head + MTRAG_INSTRUCTION)
        ids, seg = list(head), [["text", len(head)]]
        for i, c in enumerate(t["contexts"], 1):
            p = c["text"].strip() + "\n\n"
            if p not in para_ids:
                para_ids[p] = enc(p)
            num = enc(f"PASSAGE {i}\n")
            ids += num + para_ids[p]
            seg += [["text", len(num)], ["para", len(para_ids[p])]]
        conv = "".join(("User: " if x["speaker"] == "user" else "Agent: ") + x["text"].strip() + "\n"
                       for x in t["input"]) + "Agent:" + chat_tail
        tail = enc(conv)
        ids += tail
        seg.append(["text", len(tail)])
        q = t["input"][-1]["text"].strip()
        golds = [x["text"] for x in t["targets"]] or [""]
        segments[qi] = seg
        prompts.append((qi, gid[t["conversation_id"]], 1 if int(t["turn"]) == 1 else 2, q, golds,
                        ids, len(t["contexts"]), "after", len(ids)))
    return prompts, segments, para_ids


def _words(s):
    return {w for w in "".join(c if c.isalnum() else " " for c in s.lower()).split() if len(w) > 2}


def _ranked(query, units, unit_words):
    """units by word-set Jaccard with the query, best first."""
    qw = _words(query)
    score = lambda i: len(qw & unit_words[i]) / (len(qw | unit_words[i]) or 1)
    return [units[i] for i in sorted(range(len(units)), key=lambda i: -score(i))]


LONGBENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "longbench", "data")


def load_qmsum(n):
    """Meetings in file order; each contributes its queries in whole groups
    (len // GROUP * GROUP of them), so a group never spans two meetings."""
    rows = [json.loads(l) for l in open(os.path.join(LONGBENCH, "qmsum.jsonl"))]
    meetings = {}
    for r in rows:
        meetings.setdefault(r["context"], []).append(r)
    out = []
    for ctx, rs in meetings.items():
        chunks, cur = [], []
        for line in ctx.split("\n"):
            if line.strip():
                cur.append(line.strip())
            if sum(len(l.split()) for l in cur) >= 200:
                chunks.append("\n".join(cur) + "\n\n"); cur = []
        if cur:
            chunks.append("\n".join(cur) + "\n\n")
        cw = [_words(c) for c in chunks]
        for r in rs[:len(rs) // GROUP * GROUP]:
            ranked = _ranked(r["input"], chunks, cw)
            out.append((r["input"], r["answers"], ranked[:2], ranked[2:8]))
        if len(out) >= n:
            break
    return out[:n]


def load_lb_2wikimqa(n):
    """LongBench 2wikimqa (~10 passages, ~7k Llama-3 tokens per question).
    A question's 3 passages closest to it are its shared units, the rest its
    distractors; with PROPER_GROUP=2 PROPER_OWN_DISTRACTORS=10 a prompt holds
    its whole context plus the groupmate's 3. Only contexts of
    PROPER_LB_MIN_CHARS-PROPER_LB_MAX_CHARS characters (18k-24k, ~4.5-6k
    Llama-3 tokens) are used, so prompts are long but fit an 8k context."""
    min_chars = int(os.environ.get("PROPER_LB_MIN_CHARS", "18000"))
    max_chars = int(os.environ.get("PROPER_LB_MAX_CHARS", "24000"))
    out = []
    for l in open(os.path.join(LONGBENCH, "2wikimqa.jsonl")):
        r = json.loads(l)
        if not min_chars <= len(r["context"]) <= max_chars:
            continue
        units = [p.strip() + "\n\n" for p in re.split(r"Passage \d+:\n", r["context"]) if p.strip()]
        ranked = _ranked(r["input"], units, [_words(u) for u in units])
        out.append((r["input"], r["answers"], ranked[:3], ranked[3:]))
        if len(out) >= n:
            break
    return out


def load_lb_2wikimqa_doc(n):
    """LongBench 2wikimqa, a question's whole context as one shared unit (like
    load_long_documents): with PROPER_GROUP=2 PROPER_ORDER=rotate each prompt
    holds both members' contexts, the wave-2 one in the other order, so its
    whole context is cached by the wave-1 request but never as a prefix.
    Contexts of 6k-14k characters (~1.5-3.5k Llama-3 tokens; 13 of the 200)
    keep two under 8k."""
    min_chars = int(os.environ.get("PROPER_LB_MIN_CHARS", "6000"))
    max_chars = int(os.environ.get("PROPER_LB_MAX_CHARS", "14000"))
    out = []
    for l in open(os.path.join(LONGBENCH, "2wikimqa.jsonl")):
        r = json.loads(l)
        if min_chars <= len(r["context"]) <= max_chars:
            out.append((r["input"], r["answers"], [r["context"].strip() + "\n\n"], []))
        if len(out) >= n:
            break
    return out


# DATASET=lb_long_{2wikimqa,hotpotqa,musique} (2026-11-16, cross-NTK-bucket
# reuse, agentic/results/rope/cross_bucket.md Part C): LongBench questions with
# whole contexts, prompts of 9k-32k tokens for a dynamic-NTK model. A
# question's passages ("Passage N:" units) are split into its 3 closest to the
# question (shared with its group, as load_lb_2wikimqa) and the rest (its own).
# Passages longer than PROPER_LONG_UNIT_CHARS (default 2000; hotpotqa and
# musique hold whole articles) are split into chunks at sentence ends, as a
# retriever's chunks; a unit is one chunk.
# build_long_requests gives each member of a group a target length in a
# DIFFERENT bucket of PROPER_LONG_EDGES (default the 4 dynamic-NTK x4 buckets
# of Llama-3 over (8192, 32768]; member k gets bucket perm_g[k], perm_g a
# per-group seeded permutation, so the wave-1 donor's bucket varies and wave-2
# readers sit above and below it), fills it with the group's shared passages,
# then its own, then filler passages of questions outside the first n
# (PROPER_LONG_FILLER_SEED), and shuffles. Question after the context.
# (2026-11-23, results/rope/ntk_e2e.md) PROPER_LONG_SHARE=group: the group reads
# one shared document set -- after its shared top-3 chunks a member fills its
# budget from the union of the whole group's chunks (own chunks first, then the
# other members'), filler only when that pool runs out. PROPER_LONG_TARGET=uniform:
# target length uniform over (edges[0] + 1024, edges[-1] - max_new - 256) instead
# of one bucket per member, so members land in buckets by chance.
LONG_SHARE = os.environ.get("PROPER_LONG_SHARE", "top3")
LONG_TARGET = os.environ.get("PROPER_LONG_TARGET", "perm")
LONG = DATASET.startswith("lb_long_")
LONG_EDGES = [int(x) for x in os.environ.get("PROPER_LONG_EDGES", "8192,11585,16384,23170,32768").split(",")]


LONG_UNIT_CHARS = int(os.environ.get("PROPER_LONG_UNIT_CHARS", "2000"))


def _chunks(text, max_chars):
    """text split at sentence ends into pieces of at most ~max_chars."""
    title, _, body = text.partition("\n")
    sents = re.split(r"(?<=[.!?])\s+", body.strip())
    out, cur = [], ""
    for s_ in sents:
        if cur and len(cur) + len(s_) + 1 > max_chars:
            out.append(cur)
            cur = ""
        cur = (cur + " " + s_).strip()
    if cur:
        out.append(cur)
    # every chunk keeps the passage title, as the other loaders' "Title: body"
    return [f"{title.strip()}: {c}\n\n" for c in out] if body.strip() else [text.strip() + "\n\n"]


def _lb_units(r):
    return [c for p in re.split(r"Passage \d+:\n", r["context"]) if p.strip()
            for c in _chunks(p.strip(), LONG_UNIT_CHARS)]


def load_lb_long(n):
    name = DATASET[len("lb_long_"):]
    rows = [json.loads(l) for l in open(os.path.join(LONGBENCH, f"{name}.jsonl"))]
    out = []
    for r in rows:
        units = _lb_units(r)
        ranked = _ranked(r["input"], units, [_words(u) for u in units])
        out.append((r["input"], r["answers"], ranked[:3], ranked[3:]))
    # filler pool (never asked): this dataset's questions past n and every
    # question of the other two; drawn without replacement, so a filler chunk
    # appears in one prompt only and all cross-request reuse is the groups'
    global LONG_FILLER
    pool = [u for q in out[n:] for u in q[2] + q[3]]
    for other in ("2wikimqa", "hotpotqa", "musique"):
        if other != name:
            pool += [u for l in open(os.path.join(LONGBENCH, f"{other}.jsonl"))
                     for u in _lb_units(json.loads(l))]
    asked = {u for q in out[:n] for u in q[2] + q[3]}
    LONG_FILLER = [u for u in dict.fromkeys(pool) if u not in asked]
    random.Random(SEED * 31 + 7).shuffle(LONG_FILLER)
    return out[:n]


LONG_FILLER = []


def build_long_requests(examples, enc, overhead):
    """[(qi, group, wave, q, golds, paragraphs)] with each member's prompt
    sized into its own bucket. overhead(q) = prompt tokens outside the
    passages for question q."""
    reqs, realized = [], collections.Counter()
    max_new = base.MAX_NEW_TOKENS
    _n = {}
    ntok = lambda p: _n[p] if p in _n else _n.setdefault(p, len(enc(p)))
    filler_at = [0]
    for g in range(len(examples) // GROUP):
        members = list(range(g * GROUP, (g + 1) * GROUP))
        shared = list(dict.fromkeys(p for qi in members for p in examples[qi][2]))
        nb = len(LONG_EDGES) - 1
        perm = random.Random(SEED * 7_919 + g).sample(range(1, nb + 1), nb)
        for k, qi in enumerate(members):
            q, golds, _, own = examples[qi]
            rng = random.Random(SEED * 1_000_003 + qi)
            b = perm[k % nb]
            lo, hi = LONG_EDGES[b - 1], LONG_EDGES[b]
            if LONG_TARGET == "uniform":
                lo, hi = LONG_EDGES[0], LONG_EDGES[-1]
                target = rng.randint(lo + 1024, hi - max_new - 256)
                b = next(i for i, e in enumerate(LONG_EDGES) if target + max_new <= e)
            else:
                target = rng.randint(lo + 1024, hi - max_new - 256)
            budget = target - overhead(q)
            paras, used = list(shared), sum(ntok(p) for p in shared)
            assert used <= budget, (qi, used, budget)
            pool = list(own)
            if LONG_SHARE == "group":  # then the other members' chunks, fixed group order
                pool += [p for m in members if m != qi for p in examples[m][3]]
            for p in pool:  # own (and group) chunks first, then fresh filler chunks
                if p not in paras and used + ntok(p) <= budget:
                    paras.append(p)
                    used += ntok(p)
            while budget - used >= 64 and filler_at[0] < len(LONG_FILLER):
                p = LONG_FILLER[filler_at[0]]
                filler_at[0] += 1
                if p not in paras and used + ntok(p) <= budget:
                    paras.append(p)
                    used += ntok(p)
            rng.shuffle(paras)
            total = used + overhead(q)
            got = next(i for i, e in enumerate(LONG_EDGES) if total + max_new <= e)
            realized[(b, got)] += 1
            reqs.append((qi, g, 1 if k == 0 else 2, q, golds, paras))
    print(f"[LONG] (target bucket, realized bucket): {dict(sorted(realized.items()))} "
          f"filler chunks used {filler_at[0]} of {len(LONG_FILLER)}", flush=True)
    return reqs


def load_trec(n):
    pool = load_dataset("SetFit/TREC-QC", split="train")
    units = [f"Question: {t}\nType: {l}\n\n" for t, l in zip(pool["text"], pool["label_text"])]
    uw = [_words(t) for t in pool["text"]]
    out = []
    for ex in load_dataset("SetFit/TREC-QC", split="test").select(range(n)):
        ranked = _ranked(ex["text"], units, uw)
        out.append((ex["text"], [ex["label_text"]], ranked[:2], ranked[2:8]))
    return out


def load_wmt16(n):
    pool = load_dataset("wmt/wmt16", "de-en", split="validation")["translation"]
    units = [f"German: {p['de']}\nEnglish: {p['en']}\n\n" for p in pool]
    uw = [_words(p["de"]) for p in pool]
    out = []
    for ex in load_dataset("wmt/wmt16", "de-en", split="test")["translation"]:
        if not 8 <= len(ex["de"].split()) <= 40:
            continue
        ranked = _ranked(ex["de"], units, uw)
        out.append((ex["de"], [ex["en"]], ranked[:2], ranked[2:8]))
        if len(out) >= n:
            break
    return out


def chrf(hyp, ref, order=6, beta=2):
    """Sentence chrF (sacrebleu's defaults: char 1-6-grams, spaces dropped, beta 2), 0-1."""
    hyp, ref = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, order + 1):
        h = collections.Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = collections.Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if h and r:
            m = sum((h & r).values())
            ps.append(m / sum(h.values())); rs.append(m / sum(r.values()))
    if not ps:
        return 0.0
    p, r = statistics.mean(ps), statistics.mean(rs)
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def task_score(pred, golds, task):
    """score_against_golds' result shape; "f1" holds the task's metric."""
    lines = [l.strip() for l in pred.strip().split("\n") if l.strip()]
    if task == "trec":
        # first line, a leading "Type:" dropped; exact label match
        sp = lines[0].split(":", 1)[-1].strip().strip(".").lower() if lines else ""
        f = float(sp == golds[0].lower())
    elif task == "wmt16":
        # first line that is not an intro ("Here is the translation:")
        sp = next((l for l in lines if not l.endswith(":")), "")
        sp = sp.split("English:", 1)[-1].strip()
        f = chrf(sp, golds[0])
    else:
        sp = pred.strip()
        f = max(base.rouge_l(sp, g) for g in golds)
    return {"f1": f, "rouge_l": max(base.rouge_l(sp, g) for g in golds), "scored_pred": sp,
            "gold": golds[0]}


QA_SCORE = base.score_against_golds


def task_cfg(task):
    """Prompt pieces, decode budget, chat template and scorer of one task
    ("qa": the QA datasets, with benchmark_eval's settings for DATASET)."""
    chat = lambda d: (d if os.environ.get("SGLANG_EVAL_CHAT_TEMPLATE") is None
                      else os.environ["SGLANG_EVAL_CHAT_TEMPLATE"] == "1")
    c = {"intro": PREAMBLE.split("Context:\n")[0], "ctx": "Context:\n", "qlabel": "Question",
         "closing": "Answer the question above.", "instr": base.ANSWER_INSTRUCTION,
         "max_new": base.MAX_NEW_TOKENS, "chat": base.USE_CHAT_TEMPLATE, "score": QA_SCORE}
    if task == "trec":
        labels = sorted(set(load_dataset("SetFit/TREC-QC", split="train")["label_text"]))
        c.update(intro=("Classify the question by the type of answer it asks for. Types: "
                        + "; ".join(labels) + ".\n\n"),
                 ctx="Examples:\n", closing="Classify the question above.", instr="\nType:",
                 max_new=12, chat=chat(False))
    elif task == "wmt16":
        c.update(intro=("Translate the German sentence into English. Output only the English "
                        "translation.\n\n"),
                 qlabel="German", ctx="Example translations:\n",
                 closing="Translate the German sentence above.", instr="\nEnglish:",
                 max_new=96, chat=chat(True))
    elif task == "qmsum":
        c.update(intro="Answer the query about the meeting using the transcript excerpts.\n\n",
                 qlabel="Query", ctx="Transcript excerpts:\n", closing="Answer the query above.",
                 instr="\nAnswer in a few sentences:", max_new=160, chat=chat(True))
    if task != "qa":
        c["score"] = lambda pred, golds, t=task: task_score(pred, golds, t)
    return c


CFGS = {t: task_cfg(t) for t in (MIX_TASKS if MIXTASK else (TASK or "qa",))}
if not MIXTASK:  # single-task runs read these globals (run_one, benchmark_eval)
    _c = CFGS[TASK or "qa"]
    base.MAX_NEW_TOKENS, base.USE_CHAT_TEMPLATE = _c["max_new"], _c["chat"]
    base.ANSWER_INSTRUCTION, base.score_against_golds = _c["instr"], _c["score"]


LOADERS = {"hotpotqa": load_hotpotqa, "2wikimultihopqa": load_2wikimultihopqa,
           "musique": load_musique, "qasper": load_long_documents,
           "triviaqa": load_long_documents, "multinews": load_long_documents,
           "qmsum": load_qmsum, "trec": load_trec, "wmt16": load_wmt16,
           "lb_2wikimqa": load_lb_2wikimqa, "lb_2wikimqa_doc": load_lb_2wikimqa_doc}


def build_requests(examples):
    """[(qi, group, wave, q, golds, paragraphs)] -- see module docstring."""
    reqs = []
    n_groups = len(examples) // GROUP
    for g in range(n_groups):
        members = list(range(g * GROUP, (g + 1) * GROUP))
        shared = [p for qi in members for p in examples[qi][2]]
        if DONORS > 1:  # neighbour-context workload (see PROPER_DONORS)
            base_order = list(dict.fromkeys(shared))
            orders = [base_order] + [base_order if DONOR_SAME_ORDER else
                                     random.Random(SEED * 7_919 + g * 31 + i).sample(base_order, len(base_order))
                                     for i in range(1, DONORS)]
        for k, qi in enumerate(members):
            q, golds, _, dis = examples[qi]
            rng = random.Random(SEED * 1_000_003 + qi)
            own = rng.sample(dis, min(OWN_DISTRACTORS, len(dis)))
            if DONORS > 1:
                paras = list(orders[k if k < DONORS else (k - DONORS) % DONORS])
                for p in own:
                    if p not in paras:
                        paras.insert(rng.randint(0, len(paras)), p)
                reqs.append((qi, g, 1 if k < DONORS else 2, q, golds, paras))
                continue
            if ORDER == "stable":
                # shared paragraphs in the group's order, own distractors
                # dropped in at random spots: some shared paragraphs keep
                # their cached neighbor, the ones after a distractor don't
                paras = list(dict.fromkeys(shared))
                for p in own:
                    if p not in paras:
                        paras.insert(rng.randint(0, len(paras)), p)
            elif ORDER == "rotate":
                # member k starts at the group's k-th unit, so no two members
                # share a prefix but every unit is cached by the wave-1 request
                base_order = list(dict.fromkeys(shared))
                paras = base_order[k:] + base_order[:k] + [p for p in own if p not in base_order]
            else:
                paras = list(dict.fromkeys(shared + own))
                rng.shuffle(paras)
            reqs.append((qi, g, 1 if k == 0 else 2, q, golds, paras))
    return reqs


def build_mixtask(n):
    """DATASET=mixtask: n // 4 requests of each MIX_TASKS task, each task's
    groups built as in its own run (same prompts as a single-task run with
    n // 4); request id 100000 * task index + its own index, group id
    4 * group + task index, so group g of every task forms round g.
    PROPER_QUESTION_FIRST=mixed: first when group + task index is even (each
    round has two tasks first and two after; each task alternates)."""
    loaders = {"qa": load_musique, "qmsum": load_qmsum, "trec": load_trec, "wmt16": load_wmt16}
    reqs = []
    for ti, t in enumerate(MIX_TASKS):
        for qi, g, wave, q, golds, paras in build_requests(loaders[t](n // len(MIX_TASKS))):
            lay = (("first" if (g + ti) % 2 == 0 else "after") if _QF == "mixed"
                   else layout(g, wave))
            reqs.append((ti * 100_000 + qi, 4 * g + ti, wave, q, golds, paras, t, lay))
    return reqs


def _summary(rs, wall_s):
    lat = [r["latency_s"] for r in rs]
    ttfts = [r["ttft_s"] for r in rs]
    return {
        "n": len(rs),
        "avg_f1": round(statistics.mean(r["f1"] for r in rs), 3),
        "wall_time_s": round(wall_s, 3),
        "throughput_req_s": round(len(rs) / wall_s, 3),
        "avg_latency_s": round(statistics.mean(lat), 3),
        "p95_latency_s": round(pctl(lat, 95), 3),
        "avg_ttft_s": round(statistics.mean(ttfts), 3),
        "p50_ttft_s": round(pctl(ttfts, 50), 3),
        "p95_ttft_s": round(pctl(ttfts, 95), 3),
        "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] or 0 for r in rs), 1),
    }


async def amain():
    if DATASET not in LOADERS and not MTRAG and not MIXTASK and not LONG:
        sys.exit(f"proper_concurrent_eval.py supports {sorted(LOADERS) + ['mtrag']}, not {DATASET!r}")
    if N < 2 * GROUP and not MTRAG:
        sys.exit(f"n={N} gives fewer than 2 groups of PROPER_GROUP={GROUP}")
    tok = AutoTokenizer.from_pretrained(base.MODEL, trust_remote_code=True)
    if MIXTASK:
        reqs = build_mixtask(N)
    elif not LONG:  # (qi, g, wave, q, golds, paragraphs, task, layout)
        reqs = [] if MTRAG else [r + (TASK or "qa", layout(r[1], r[2], r[0]))
                                 for r in build_requests(LOADERS[DATASET](N))]

    chat_pair = base.chat_wrap(tok)
    chat_head, chat_tail = chat_pair if base.USE_CHAT_TEMPLATE else ("", "")
    if FOLLOWUP:
        # text between an assistant answer and the next user turn's content
        m1, m2, m3 = "\x00U1\x00", "\x00A1\x00", "\x00U2\x00"
        t = tok.apply_chat_template([{"role": "user", "content": m1},
                                     {"role": "assistant", "content": m2},
                                     {"role": "user", "content": m3}],
                                    tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
        turn_sep = t.split(m2)[1].split(m3)[0] if base.USE_CHAT_TEMPLATE else "\n\n"
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    if LONG:  # prompt lengths depend on the tokenizer: built here
        assert _QF == "0", "lb_long_*: question after the context (PROPER_QUESTION_FIRST=0)"
        c = CFGS["qa"]
        ch, ct = chat_pair if c["chat"] else ("", "")
        pre_n = len(enc(ch + c["intro"] + c["ctx"]))
        overhead = lambda q: pre_n + len(enc(f"{c['qlabel']}: {q}" + c["instr"] + ct))
        reqs = [r + ("qa", "after") for r in build_long_requests(load_lb_long(N), enc, overhead)]
    para_ids = {}
    prompts = []
    segments = {}  # qi -> [[kind, n_tokens], ...] tiling ids; kind "para" | "text"
    if MTRAG:
        prompts, segments, para_ids = build_mtrag(enc, chat_head, chat_tail, N)
        prompts = [p + ("qa",) for p in prompts]
    for qi, g, wave, q, golds, paras, task, lay in reqs:
        c = CFGS[task]
        chat_head, chat_tail = chat_pair if c["chat"] else ("", "")
        ctx = []
        for p in paras:
            if p not in para_ids:
                para_ids[p] = enc(p)
            ctx.extend(para_ids[p])
        q_text = f"{c['qlabel']}: {q}\n\n"
        pseg = lambda ps: [["para", len(para_ids[p])] for p in ps]
        if lay == "middle":
            half = len(paras) // 2
            k = sum(len(para_ids[p]) for p in paras[:half])
            pre, qt = enc(chat_head + c["intro"] + c["ctx"]), enc(q_text)
            tail = enc(c["closing"] + c["instr"] + chat_tail)
            head = pre + ctx[:k] + qt
            ids = head + ctx[k:] + tail
            q_end = len(head)
            seg = ([["text", len(pre)]] + pseg(paras[:half]) + [["text", len(qt)]]
                   + pseg(paras[half:]) + [["text", len(tail)]])
        elif lay in ("sandwich", "instr"):
            if lay == "sandwich":
                lead = q_text
            else:
                role = SPREAD_ROLES[random.Random(SEED * 7_877 + qi).randrange(len(SPREAD_ROLES))]
                lead = f"You are helping {role}. Keep the answer brief and factual.\n\n"
            head = enc(chat_head + c["intro"] + lead + c["ctx"])
            tail = enc(q_text.rstrip("\n") + c["instr"] + chat_tail)
            ids = head + ctx + tail
            q_end = len(head) if QEND_AT == "first" else len(ids)
            seg = [["text", len(head)]] + pseg(paras) + [["text", len(tail)]]
        elif lay == "first" and FORMAT == "react":
            head = enc(chat_head + REACT_HEAD + q + "\n\n")
            ids, seg = list(head), [["text", len(head)]]
            for p in paras:
                act = enc("Action: Search[" + p.split(": ", 1)[0] + "]\nObservation: ")
                ids += act + para_ids[p]
                seg += [["text", len(act)], ["para", len(para_ids[p])]]
            tail = enc("Thought: I have enough information to answer the question.\n"
                       + base.ANSWER_INSTRUCTION.lstrip("\n") + chat_tail)
            ids += tail
            seg.append(["text", len(tail)])
            q_end = len(head)
        elif lay == "first":
            head = enc(chat_head + c["intro"] + q_text + c["ctx"])
            tail = enc(c["closing"] + c["instr"] + chat_tail)
            ids = head + ctx + tail
            q_end = len(head)
            seg = [["text", len(head)]] + pseg(paras) + [["text", len(tail)]]
        else:
            pre = enc(chat_head + c["intro"] + c["ctx"])
            tail = enc(q_text.rstrip("\n") + c["instr"] + chat_tail)
            ids = pre + ctx + tail
            q_end = len(ids)
            seg = [["text", len(pre)]] + pseg(paras) + [["text", len(tail)]]
        assert sum(n for _, n in seg) == len(ids)
        segments[qi] = seg
        prompts.append((qi, g, wave, q, golds, ids, len(paras), lay, q_end, task))

    def make_followup(p, answer, nxt):
        """wave 3: p's prompt + answer + the question of group member nxt."""
        qi, g, w, q, golds, ids, n_paras, lay, q_end, task = p
        c = CFGS[task]
        extra = enc(answer + turn_sep) + enc(f"{c['qlabel']}: {nxt[3]}" + c["instr"] + chat_tail)
        ids2 = ids + extra
        segments[qi + FOLLOWUP_QI] = segments[qi] + [["text", len(extra)]]
        return (qi + FOLLOWUP_QI, g, 3, nxt[3], nxt[4], ids2, n_paras, "after", len(ids2), task)

    def next_member(p):
        members = [x for x in prompts if x[1] == p[1]]
        return members[(members.index(p) + 1) % len(members)]

    # PROPER_FOLLOWUP_ANSWER=gold: turn 2 carries the gold answer instead of the
    # system's own turn-1 answer, so every system (vLLM, LMCache, EPIC replay a
    # dump) gets byte-identical turn-2 prompts
    followups = {}
    if FOLLOWUP and FOLLOWUP_ANSWER == "gold":
        for p in prompts:
            if p[2] == 2 and len(p[5]) <= FOLLOWUP_MAX_TURN1:
                followups[p[0]] = make_followup(p, p[4][0], next_member(p))
    n_shared =(sum(1 for p in para_ids if sum(p in r[5] for r in reqs) > 1) if not MTRAG
                else None)
    print(f"[WORKLOAD] dataset={DATASET} requests={len(prompts)} groups={len(prompts) // GROUP} "
          f"group={GROUP} own_distractors={OWN_DISTRACTORS} question_first={_QF} "
          f"paragraphs={len(para_ids)} shared_paragraphs={n_shared}", flush=True)

    # PROPER_DUMP_PROMPTS=<path>: write the exact token-id prompts (and the
    # settings that shape them) and exit without starting an engine, so
    # another framework (vllm_with_lmcache/proper_concurrent_vllm_eval.py)
    # replays the identical workload
    dump = os.environ.get("PROPER_DUMP_PROMPTS")
    if dump:
        with open(dump, "w") as f:
            json.dump({"dataset": DATASET, "n": N, "model": base.MODEL,
                       "max_new_tokens": base.MAX_NEW_TOKENS, "group": GROUP,
                       "own_distractors": OWN_DISTRACTORS, "question_first": _QF,
                       "seed": SEED, "order": ORDER,
                       "paragraphs": len(para_ids), "shared_paragraphs": n_shared,
                       # turns of a group run one after another (MT-RAG chats)
                       "sequential": MTRAG,
                       "prompts": [{**dict(zip(("qi", "group", "wave", "q", "golds", "ids",
                                                "n_paragraphs", "layout", "q_end", "task"), p)),
                                    "segments": segments[p[0]]}
                                   for p in prompts],
                       # wave 3 (PROPER_FOLLOWUP): sent when turn after_qi finishes
                       "followups": [{**dict(zip(("qi", "group", "wave", "q", "golds", "ids",
                                                  "n_paragraphs", "layout", "q_end", "task"), p3)),
                                      "segments": segments[p3[0]], "after_qi": qi}
                                     for qi, p3 in followups.items()]}, f)
        print(f"[DUMP] {len(prompts)} prompts + {len(followups)} follow-ups -> {dump}", flush=True)
        return

    selected = select_requests(prompts) if REQ_SELECT else set()
    if REQ_SELECT:
        print(f"[SELECT] {REQ_SELECT}: {len(selected)} wave-2 requests to full recompute", flush=True)
    sampler = GpuMemSampler()
    sampler.start()
    _cap = os.environ.get("SGLANG_EVAL_MAX_TOTAL_TOKENS")
    # Arm a must be a true full recompute. benchmark_eval.py gives it the
    # experimental DAG tree with only SGLANG_DAG_SPLICE=0, whose lookup still
    # hops into other requests' paragraphs and reuses them unrepaired -- fine
    # for concurrent_eval.py (no cross-request sharing), wrong here.
    # PROPER_DISABLE_CUDA_GRAPH=1: for ncu, which crawls through graph capture
    engine = Engine(model_path=base.MODEL,
                    disable_cuda_graph=os.environ.get("PROPER_DISABLE_CUDA_GRAPH") == "1",
                    disable_radix_cache=(ARM == "a"),
                    disable_piecewise_cuda_graph=os.environ.get("PROPER_DISABLE_CUDA_GRAPH") == "1",
                    mem_fraction_static=float(os.environ.get("SGLANG_EVAL_MEM_FRACTION", "0.9")),
                    max_total_tokens=int(_cap) if _cap else None,
                    quantization=os.environ.get("SGLANG_EVAL_QUANTIZATION"),
                    # SGLANG_EVAL_TP: tensor parallel over the visible GPUs (Mixtral: 2)
                    tp_size=int(os.environ.get("SGLANG_EVAL_TP", "1")),
                    # scheduling knobs (unset = SGLang defaults: fcfs, chunked
                    # prefill 8192 on an 80 GB A100, max_prefill_tokens 16384)
                    **{k: cast(os.environ[e]) for k, e, cast in (
                        ("schedule_policy", "SGLANG_EVAL_SCHEDULE_POLICY", str),
                        ("chunked_prefill_size", "SGLANG_EVAL_CHUNKED_PREFILL", int),
                        ("max_prefill_tokens", "SGLANG_EVAL_MAX_PREFILL_TOKENS", int),
                        ("enable_mixed_chunk", "SGLANG_EVAL_MIXED_CHUNK", lambda v: v == "1"))
                       if os.environ.get(e)},
                    trust_remote_code=True,
                    # SGLANG_EVAL_CONTEXT_LENGTH: e.g. 32768 for Llama-3 + dynamic NTK x4
                    **({"context_length": int(os.environ["SGLANG_EVAL_CONTEXT_LENGTH"])}
                       if os.environ.get("SGLANG_EVAL_CONTEXT_LENGTH") else {}),
                    log_level=os.environ.get("SGLANG_EVAL_LOG_LEVEL", "warning"))
    try:
        pool_tokens = engine._scheduler_init_result.scheduler_infos[0]["max_total_num_tokens"]
    except Exception:
        pool_tokens = None

    # kernel warmup on an unrelated prompt, so no workload text gets cached
    await engine.async_generate(input_ids=enc("Warm up."),
                                sampling_params={"max_new_tokens": 4, "temperature": 0})

    # Groups run back to back, CONCURRENCY // PROPER_GROUP of them at a time:
    # a group's wave-1 request runs first, then its other members together.
    # Running all of wave 1 before wave 2 instead would push every group's
    # paragraphs through the KV pool before any reuse (qasper: 204k tokens
    # into a 40k pool), evicting them before wave 2 could use them.
    sem = asyncio.Semaphore(CONCURRENCY)
    # a group has at most GROUP - 1 requests in flight (its wave 2), so this
    # keeps about CONCURRENCY requests busy without caching more groups than that
    group_sem = asyncio.Semaphore(int(os.environ.get(
        "PROPER_GROUP_CONCURRENCY",
        CONCURRENCY if MTRAG else max(1, CONCURRENCY // max(1, GROUP - 1)))))
    by_group = {}
    for p in prompts:
        by_group.setdefault(p[1], []).append(p)

    async def run_req(p):
        qi, g, w, q, golds, ids, n_paras, lay, q_end, task = p
        # middle / sandwich / instr: per-splice budget from question_end alone
        custom = budget_params(lay == "first") if lay not in ("middle", "sandwich", "instr") else None
        if os.environ.get("PROPER_SEND_QPOS", "1") == "1":
            custom = {**(custom or {}), "question_end": q_end}
        tb = TASK_BUDGET.get(f"{task}.{lay}")
        if REQ_SELECT and w == 2:
            tb = 1.0 if qi in selected else 0.0
        if TURN2_BUDGET and w == 3:
            tb = float(TURN2_BUDGET)
        if tb is not None:
            custom = {**(custom or {}), "splice_rmin": tb, "splice_rmax": tb}
        c = CFGS[task]
        r = await run_one_lp(engine, sem, qi, q, golds, ids, custom,
                             **({"max_new": c["max_new"], "score": c["score"]} if MIXTASK else {}))
        r["wave"], r["group"], r["n_paragraphs"] = w, g, n_paras
        r["question_first"], r["layout"] = lay == "first", lay
        r["donor_layout"] = lay if MIXTASK else layout(g, 1)
        r["task"] = task
        return r

    async def run_bg_repair(p):
        """PROPER_BG_REPAIR: p's turn-1 prompt again, fully repaired, one output
        token, stored as the request's own exact copy (exact_insert)."""
        qi, g, w, q, golds, ids, n_paras, lay, q_end, task = p
        custom = {"splice_rmin": 1.0, "splice_rmax": 1.0, "exact_insert": 1}
        if os.environ.get("PROPER_SEND_QPOS", "1") == "1":
            custom["question_end"] = q_end
        return await run_one_lp(engine, sem, qi + BG_REPAIR_QI, q, golds, ids, custom, max_new=1)

    async def run_followup(p, r1, nxt):
        """wave 3: p's prompt + its answer (or the gold one) + nxt's question."""
        p3 = followups.get(p[0]) or make_followup(p, r1["pred"], nxt)
        r = await run_req(p3)
        r["turn1_prompt_tokens"] = len(p[5])
        return r

    # PROPER_PREWARM=1 (2026-10-27, model_gaps test 2b): every group's wave 1
    # runs to completion before any wave 2, so wave-2 requests never share a
    # batch with a donor prefill (separates donor cost from reuse cost; can
    # evict paragraphs if the donors overflow the KV pool -- check cached_share).
    prewarm = {}
    if os.environ.get("PROPER_PREWARM") == "1" and not MTRAG and not MIXTASK:
        for r, p in zip(await asyncio.gather(*[run_req(p) for p in prompts if p[2] == 1]),
                        [p for p in prompts if p[2] == 1]):
            prewarm.setdefault(p[1], []).append(r)
        print(f"[PREWARM] {sum(map(len, prewarm.values()))} wave-1 requests done", flush=True)

    async def run_group(members):
        async with group_sem:
            if MTRAG:  # a chat: each turn after the previous one's answer
                return [await run_req(p) for p in members]
            # wave 1 (one donor, or PROPER_DONORS of them) together, then wave 2
            firsts = prewarm.get(members[0][1], []) if prewarm else \
                await asyncio.gather(*[run_req(p) for p in members if p[2] == 1])
            if not FOLLOWUP:
                rest = await asyncio.gather(*[run_req(p) for p in members if p[2] != 1])
                return list(firsts) + list(rest)
            w2 = [p for p in members if p[2] != 1]

            async def two_turns(i, p):
                r1 = await run_req(p)
                # skip turn 2 for a turn-1 prompt too long to extend (a fixed
                # rule on the prompt, so every arm skips the same requests)
                if len(p[5]) > FOLLOWUP_MAX_TURN1:
                    return [r1]
                bg = asyncio.ensure_future(run_bg_repair(p)) if BG_REPAIR else None
                if THINK_S:
                    await asyncio.sleep(THINK_S)
                bg_done = bg.done() if bg else None
                r2 = await run_followup(p, r1, members[(members.index(p) + 1) % len(members)])
                r2["bg_repair_done"] = bg_done
                if bg:
                    await bg
                return [r1, r2]
            rest = await asyncio.gather(*[two_turns(i, p) for i, p in enumerate(w2)])
            return list(firsts) + [r for pair in rest for r in pair]

    async def run_round(groups):
        """mixtask: one group of each task; wave 1 together, then wave 2 together."""
        firsts = await asyncio.gather(*[run_req(m[0]) for m in groups])
        rest = await asyncio.gather(*[run_req(p) for m in groups for p in m[1:]])
        return list(firsts) + list(rest)

    t0 = time.time()
    if MIXTASK:
        rounds = {}
        for gid, m in by_group.items():
            rounds.setdefault(gid // len(MIX_TASKS), []).append(m)
        groups = [await run_round(rounds[k]) for k in sorted(rounds)]
    else:
        groups = await asyncio.gather(*[run_group(m) for m in by_group.values()])
    wall = time.time() - t0
    results = [r for rs in groups for r in rs]
    waves = {"wall_time_s": round(wall, 3), "throughput_req_s": round(len(results) / wall, 3)}
    for wave in ((1, 2, 3) if FOLLOWUP else (1, 2)):
        # wall time is shared by both waves (they interleave), so each wave's
        # own throughput is not meaningful; see the top-level numbers
        waves[f"wave{wave}"] = _summary([r for r in results if r["wave"] == wave], wall)
        print(f"[WAVE {wave}] " + json.dumps(waves[f"wave{wave}"]), flush=True)
    for t in (MIX_TASKS if MIXTASK else ()):
        waves[f"wave2_{t}"] = _summary([r for r in results if r["wave"] == 2 and r["task"] == t], wall)
    peak_mem = sampler.stop()

    results.sort(key=lambda r: int(r["rid"].split("-")[-1]))
    rids = {r["rid"] for r in results}
    real_recompute_pct, n_splice_events = base.compute_real_recompute_pct(base.SPLICE_DUMP_PATH, rids)
    wave2_rids = {r["rid"] for r in results if r["wave"] == 2}
    wave2_recompute_pct, wave2_splices = base.compute_real_recompute_pct(base.SPLICE_DUMP_PATH, wave2_rids)
    ancestor_diag = base.ancestor_diagnostic(base.SPLICE_DUMP_PATH, rids)
    print("ANCESTOR_DIAG " + json.dumps(ancestor_diag), flush=True)
    engine.shutdown()
    base.cleanup_splice_dump()

    waves["wave2"]["real_recompute_pct"] = wave2_recompute_pct
    waves["wave2"]["n_splice_events"] = wave2_splices
    print("PILOT_RESULT " + json.dumps({
        "arm": ARM, "n": len(results), "dataset": DATASET, "concurrency": CONCURRENCY,
        "script": "proper_concurrent_eval",
        "workload": {"group": GROUP, "own_distractors": OWN_DISTRACTORS,
                     "question_first": _QF if _QF in ("mixed", "middle", "mixed3", "donor_mix") else QUESTION_FIRST, "seed": SEED, "order": ORDER,
                     "paragraphs": len(para_ids), "shared_paragraphs": n_shared},
        "ancestor_diag": ancestor_diag,
        "max_total_num_tokens": pool_tokens,
        "max_new_tokens": base.MAX_NEW_TOKENS,
        "avg_f1": round(statistics.mean(r["f1"] for r in results), 3),
        "real_recompute_pct": real_recompute_pct,
        "n_splice_events": n_splice_events,
        **waves,
        "peak_gpu_mem_mib": peak_mem,
        "results": results,
    }), flush=True)


if __name__ == "__main__":
    asyncio.run(amain())
