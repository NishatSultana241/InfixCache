"""vLLM baselines, same shape as hotpotqa_eval.py, to compare Automatic Prefix
Caching and LMCache's TTFT against the SGLang DAG-splicing arms (a-f).

vLLM's prefix cache is PREFIX-ONLY, same limitation as SGLang arm (e): the
document sits mid-prompt (after sys_text), so a plain prefix cache can only
match a LEADING prefix -- expect TTFT close to SGLang arm A/E, not arm D,
even with prefix_cache mode on here.

TTFT is measured via real token streaming (AsyncLLM, timing the first
yielded chunk), matching hotpotqa_eval.py's stream=True method exactly.

lmcache mode wires in LMCache in MP (multi-process) mode -- the current,
documented path (docs.lmcache.ai/getting_started/benchmarking.html): a
standalone `lmcache server` daemon holds the CPU cache and vLLM attaches to
it through `LMCacheMPConnector`. This matches the SGLang-side LMCache arm
(concurrent_lmcache_eval.py), which uses the same daemon, so both engines'
"LMCache" baselines run the same LMCache architecture and cache settings.

All LMCache cache settings (L1 size, eviction policy, chunk size) live on the
DAEMON, not in this script. Start it first, in the lmcache_test env, with
the SAME flags you use for the SGLang arm:

    lmcache server --host 127.0.0.1 --port 5555 --l1-size-gb 20 --eviction-policy LRU

    lmcache server --host 127.0.0.1 --port 5555 --chunk-size 256 \
  --l1-size-gb 20 --eviction-policy LRU \
  --engine-type blend --supported-transfer-mode lmcache_driven

FLASHINFER_DISABLE_VERSION_CHECK=1 /workspace/envs/vllm_with_cacheblend/bin/python3 concurrent_vllm_eval.py cacheblend 32 triviaqa 32  

The connector talks to the daemon on the ZMQ port (default 5555). Override
via LMCACHE_MP_HOST / LMCACHE_MP_PORT if you started it elsewhere.

NOTE: this is plain LMCache reuse, NOT CacheBlend's selective-recompute.
Blending is a legacy in-process-mode feature and is not available on the MP
path (and was broken in lmcache==0.5.1's in-process integration anyway).

cacheblend mode wires in the CacheBlendConnectorV1 port of SGLang's CacheBlend
mechanism (content-addressed infix-match splicing + divergence-guided partial
recompute). Needs its own SEPARATE environment (`vllm_cacheblend` conda env,
vLLM 0.25.1 editable-installed) -- the connector is an out-of-tree package
(dag_splice_vllm), loaded via kv_connector_module_path. dag_splice's doc
warm-up uses request_id=f"ragdoc:{qi}" so the connector's on_new_request/
request_finished hooks recognize and PERMANENTLY PIN it (RagCorpus-style).
Known MVP limitation: pinned documents are never unpinned across a run, so
max_pinned_tokens (default 300k, kv_connector_extra_config) bounds N.

Datasets: hotpotqa | musique | squad | 2wikimultihopqa
          nq | triviaqa | msmarco | qasper | narrativeqa
          samsum | multinews                    (summarization)
Loaders, multi-gold scoring, per-dataset decode budgets, and doc-char caps
mirror DAG_SPLICE/benchmark_eval.py exactly -- keep the two files in sync.

Usage:
    python3 benchmark_vllm.py <baseline|prefix_cache|lmcache|dag_splice> <n> <dataset>

Run with the matching interpreter:
    /workspace/miniconda3/bin/python3 benchmark_vllm.py prefix_cache 32 musique
    /workspace/envs/lmcache_test/bin/python3 benchmark_vllm.py lmcache 32 musique
    /workspace/envs/vllm_cacheblend/bin/python3 benchmark_vllm.py dag_splice 32 musique
"""
import asyncio, os, sys, json, re, string, collections, time

MODE = sys.argv[1]  # baseline | prefix_cache | lmcache | cacheblend | dag_splice

# CacheBlend V3 matcher requires chunk size 256 on the server; block size must divide it.
BLEND_SEP = os.environ.get("LMCACHE_BLEND_SPECIAL_STR", " # # ")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
DATASET = sys.argv[3] if len(sys.argv) > 3 else "musique"

# Separate cache dir per environment (datasets-version schema mismatch).
os.environ["HF_HOME"] = ("/workspace/hf_cache_lmcache_test"
                          if MODE in ("lmcache", "dag_splice")
                          else "/workspace/hf_cache_vllm_baseenv")

# Same block size on every vLLM arm; must match the SGLang page_size used in
# concurrent_lmcache_eval.py so the cache-layer comparison is like-for-like.
BLOCK_SIZE = int(os.environ.get("BLOCK_SIZE", "32"))

# LMCache MP daemon endpoint (must already be running -- see docstring).
LMCACHE_MP_HOST = os.environ.get("LMCACHE_MP_HOST", "127.0.0.1")
LMCACHE_MP_PORT = int(os.environ.get("LMCACHE_MP_PORT", "5555"))

from datasets import load_dataset
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM
from transformers import AutoTokenizer

if MODE in ("lmcache", "dag_splice"):
    from vllm.config import KVTransferConfig

MODEL = "Qwen/Qwen2.5-14B-Instruct"
#MODEL = "Qwen/Qwen3-8B"
#MODEL = "moonshotai/Moonlight-16B-A3B"
#MODEL = "mistralai/Mistral-7B-Instruct-v0.3" ##EPIC works
#MODEL= "01-ai/Yi-34B"
#MODEL="TheBloke/Mixtral-8x7B-Instruct-v0.1-AWQ"
#MODEL = "mistralai/Mistral-7B-Instruct-v0.2" #for EPIC
#MODEL = "NousResearch/Llama-2-70b-hf"

# Keep these three blocks byte-identical to DAG_SPLICE/benchmark_eval.py.
DATASET_MAX_NEW_TOKENS = {
    "msmarco": 48,
    "qasper": 64,
    "narrativeqa": 64,
    "samsum": 128,
    "multinews": 512,
}
MAX_NEW_TOKENS = DATASET_MAX_NEW_TOKENS.get(DATASET, 48)

DATASET_MAX_DOC_CHARS = {
    "triviaqa": 6000,
    "qasper": 8000,
    "nq": 8000,
    "multinews": 8000,
}
MAX_DOC_CHARS = DATASET_MAX_DOC_CHARS.get(DATASET)

if DATASET in ("samsum", "multinews"):
    ANSWER_INSTRUCTION = ""
elif DATASET in ("msmarco", "qasper", "narrativeqa"):
    ANSWER_INSTRUCTION = "\nAnswer briefly in one short sentence, no explanation:"
else:
    ANSWER_INSTRUCTION = "\nAnswer with only the entity, no explanation:"


def normalize(s):
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def truncate_for_scoring(pred, gold, buffer=1, min_words=3):
    pred = pred.strip().split("\n", 1)[0]
    max_words = max(len(gold.split()) + buffer, min_words)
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
    best = {"f1": -1.0, "rouge_l": 0.0, "scored_pred": "", "gold": golds[0]}
    for gold in golds:
        sp = truncate_for_scoring(pred_text, gold)
        f = f1(sp, gold)
        if f > best["f1"]:
            best = {"f1": f, "rouge_l": rouge_l(sp, gold), "scored_pred": sp, "gold": gold}
    return best


def _cap(doc_text):
    if MAX_DOC_CHARS and len(doc_text) > MAX_DOC_CHARS:
        return doc_text[:MAX_DOC_CHARS].rsplit(" ", 1)[0]
    return doc_text


# ---------------------------------------------------------------------------
# Loaders. Each returns [(question, [gold, ...], doc_text), ...].
# ---------------------------------------------------------------------------

def load_examples_hotpotqa(n):
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    out = []
    for ex in ds:
        if ex["answer"].strip().lower() in ("yes", "no"):
            continue
        titles = ex["context"]["title"]
        sents = ex["context"]["sentences"]
        doc_text = " ".join(" ".join(sents[i]) for i in range(min(3, len(titles))))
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


def load_examples_squad(n):
    ds = load_dataset("rajpurkar/squad", split="validation")
    out = []
    for ex in ds:
        answers = ex["answers"]["text"]
        if not answers:
            continue
        doc_text = ex["context"]
        if len(doc_text) < 200:
            continue
        out.append((ex["question"], list(dict.fromkeys(answers)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_2wikimultihopqa(n):
    ds = load_dataset("voidful/2WikiMultihopQA", split="validation")
    out = []
    for ex in ds:
        if ex["answer"].strip().lower() in ("yes", "no"):
            continue
        context = ex["context"]
        doc_text = " ".join(" ".join(sents) for _, sents in context[:3])
        if len(doc_text) < 200:
            continue
        out.append((ex["question"], [ex["answer"]], doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_nq(n):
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
        words = [toks["token"][j] for j in range(span[0], span[1]) if not toks["is_html"][j]]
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
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.wikipedia", split="validation")
    out = []
    for ex in ds:
        contexts = ex["entity_pages"]["wiki_context"]
        if not contexts:
            continue
        doc_text = _cap(contexts[0])
        if len(doc_text) < 200:
            continue
        ans = ex["answer"]
        golds = [ans["value"]] + [a for a in ans.get("aliases", []) if a]
        out.append((ex["question"], list(dict.fromkeys(golds)), doc_text))
        if len(out) >= n:
            break
    return out


def load_examples_msmarco(n):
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
        doc_text = _cap(" ".join([ex["title"], ex["abstract"]] + paras))
        if len(doc_text) < 200:
            continue
        qas = ex["qas"]
        for qi in range(len(qas["question"])):
            golds = []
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
            if not golds:
                continue
            out.append((qas["question"][qi], list(dict.fromkeys(golds)), doc_text))
            if len(out) >= n:
                break
        if len(out) >= n:
            break
    return out


def load_examples_narrativeqa(n):
    ds = load_dataset("deepmind/narrativeqa", split="validation")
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


def load_examples(n):
    loaders = {
        "musique": load_examples_musique,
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
    return loaders.get(DATASET, load_examples_hotpotqa)(n)


def _check_lmcache_server():
    """Fail fast if the MP daemon isn't reachable -- otherwise the connector
    silently degrades and the arm reports 0 cached tokens."""
    import socket
    try:
        with socket.create_connection((LMCACHE_MP_HOST, LMCACHE_MP_PORT), timeout=3):
            pass
    except OSError as e:
        sys.exit(f"lmcache mode: no LMCache MP server at "
                 f"{LMCACHE_MP_HOST}:{LMCACHE_MP_PORT} ({e}). Start it first:\n"
                 f"  lmcache server --host {LMCACHE_MP_HOST} --port {LMCACHE_MP_PORT} "
                 f"--l1-size-gb 20 --eviction-policy LRU")


async def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    examples = load_examples(N)

    engine_kwargs = dict(model=MODEL,
                         enable_prefix_caching=(MODE != "baseline"),
                         block_size=BLOCK_SIZE,
                         #tensor_parallel_size=2,  # avoid vLLM's tensor-parallelism for fair comparison
                         #quantization="awq",  # AWQ quantization for speed and memory efficiency
                         gpu_memory_utilization=0.9, dtype="auto", enforce_eager=True,)
                         #attention_backend="flashinfer")
    if MODE == "lmcache":
        _check_lmcache_server()
        engine_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "lmcache.mp.host": LMCACHE_MP_HOST,
                "lmcache.mp.port": LMCACHE_MP_PORT,
            },
        )
    elif MODE == "cacheblend":
        from vllm.config import KVTransferConfig
        # lmcache 0.5.3: blending exists only on the in-process V1 path
        # (vllm_v1_adapter.py), not the MP connector. No server needed.
        os.environ["LMCACHE_ENABLE_BLENDING"] = "True"
        os.environ["LMCACHE_USE_LAYERWISE"] = "True"          # required by blending
        os.environ["LMCACHE_BLEND_SPECIAL_STR"] = BLEND_SEP
        os.environ["LMCACHE_BLEND_CHECK_LAYERS"] = "1"
        os.environ["LMCACHE_BLEND_RECOMPUTE_RATIOS"] = os.environ.get(
            "LMCACHE_BLEND_RECOMPUTE_RATIOS", "0.15")
        os.environ["LMCACHE_CHUNK_SIZE"] = "256"
        os.environ["LMCACHE_LOCAL_CPU"] = "True"
        os.environ["LMCACHE_MAX_LOCAL_CPU_SIZE"] = os.environ.get(
            "LMCACHE_MAX_LOCAL_CPU_SIZE", "20")
        engine_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="LMCacheConnectorV1", kv_role="kv_both")
    elif MODE == "dag_splice":
        extra_config = {
            "dump_jsonl": os.environ.get("DAG_SPLICE_DUMP_JSONL"),
            "max_pinned_tokens": os.environ.get("DAG_SPLICE_MAX_PINNED_TOKENS"),
        }
        if extra_config["max_pinned_tokens"] is not None:
            extra_config["max_pinned_tokens"] = int(extra_config["max_pinned_tokens"])
        engine_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="DagSpliceConnectorV1",
            kv_connector_module_path="dag_splice_vllm.connector",
            kv_role="kv_both",
            kv_connector_extra_config={k: v for k, v in extra_config.items() if v is not None},
        )
    engine_args = AsyncEngineArgs(**engine_kwargs)
    llm = AsyncLLM.from_engine_args(engine_args)

    ##Zero-Shot
    sys_text = "Answer using the context.\n\nContext:\n"

        ##2-shot
    sys_text_2shot = (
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
    sys_ids = tok(sys_text, add_special_tokens=False)["input_ids"]
    sep_ids = tok(BLEND_SEP, add_special_tokens=False)["input_ids"]   # <-- add

    if MODE == "dag_splice":
        block_size = llm.vllm_config.cache_config.block_size
        target_len = -(-len(sys_ids) // block_size) * block_size
        extra_pad_blocks = int(os.environ.get("DAG_SPLICE_SYS_PAD_BLOCKS", "0"))
        target_len += extra_pad_blocks * block_size
        pad_id = tok(" ", add_special_tokens=False)["input_ids"][0]
        sys_ids = sys_ids + [pad_id] * (target_len - len(sys_ids))

    if MODE != "baseline":
        # Cache the shared sys_text prefix alone, once, never glued to a doc.
        async for _ in llm.generate(TokensPrompt(prompt_token_ids=sys_ids),
                                     SamplingParams(max_tokens=1, temperature=0),
                                     request_id="warm-sys"):
            pass

    results = []
    for qi, (q, golds, doc_text) in enumerate(examples):
        doc_ids = tok(doc_text, add_special_tokens=False)["input_ids"]
        q_text = f"\n\nQuestion: {q}" + ANSWER_INSTRUCTION
        q_ids = tok(q_text, add_special_tokens=False)["input_ids"]

        # doc warm-up: for cacheblend, store the document as its own blend chunk
        warm_ids = (sep_ids + doc_ids) if MODE == "cacheblend" else doc_ids

        if MODE != "baseline":
            warm_req_id = f"ragdoc:{qi}" if MODE == "dag_splice" else f"warm-{qi}"
            async for _ in llm.generate(TokensPrompt(prompt_token_ids=warm_ids),
                                         SamplingParams(max_tokens=1, temperature=0),
                                         request_id=warm_req_id):
                pass

        # query prompt: sys_text <sep> doc <sep> question  (cacheblend only)
        if MODE == "cacheblend":
            prompt_ids = sys_ids + sep_ids + doc_ids + sep_ids + q_ids
        else:
            prompt_ids = sys_ids + doc_ids + q_ids

        t0 = time.time()
        first_chunk_time = None
        out = None
        async for chunk in llm.generate(TokensPrompt(prompt_token_ids=prompt_ids),
                                         SamplingParams(max_tokens=MAX_NEW_TOKENS,
                                                        temperature=0),
                                         request_id=f"q-{qi}"):
            if first_chunk_time is None:
                first_chunk_time = time.time()
            out = chunk
        total = time.time() - t0
        ttft = first_chunk_time - t0

        text = out.outputs[0].text
        cached = getattr(out, "num_cached_tokens", None)
        best = score_against_golds(text, golds)
        results.append({
            "q": q, "gold": best["gold"], "golds": golds,
            "pred": text.strip(), "scored_pred": best["scored_pred"],
            "f1": round(best["f1"], 3),
            "rouge_l": round(best["rouge_l"], 3),
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": cached,
            "latency_s": round(total, 3),
            "ttft_s": round(ttft, 3),
        })

    llm.shutdown()

    warmup_latency_s = results[0]["latency_s"]
    warmup_ttft_s = results[0]["ttft_s"]
    steady = results[1:] if len(results) > 1 else results
    lat_vals = [r["latency_s"] for r in steady if r["latency_s"] is not None]
    ttft_vals = [r["ttft_s"] for r in steady if r["ttft_s"] is not None]

    avg_f1 = sum(r["f1"] for r in results) / len(results)
    avg_rouge_l = sum(r["rouge_l"] for r in results) / len(results)
    avg_lat = sum(lat_vals) / len(lat_vals) if lat_vals else None
    avg_ttft = sum(ttft_vals) / len(ttft_vals) if ttft_vals else None
    avg_cached = sum(r["cached_tokens"] or 0 for r in results) / len(results)

    print("PILOT_RESULT " + json.dumps({
        "arm": MODE, "n": len(results),
        "dataset": DATASET, "model": MODEL,
        "engine": "vllm", "cache_layer": MODE,
        "lmcache_mode": "mp" if MODE == "lmcache" else None,
        "lmcache_server": f"{LMCACHE_MP_HOST}:{LMCACHE_MP_PORT}" if MODE == "lmcache" else None,
        "block_size": BLOCK_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "avg_cached_tokens": round(avg_cached, 1),
        "avg_f1": round(avg_f1, 3), "avg_rouge_l": round(avg_rouge_l, 3),
        "avg_latency_s": round(avg_lat, 3) if avg_lat is not None else None,
        "avg_ttft_s": round(avg_ttft, 3) if avg_ttft is not None else None,
        "warmup_latency_s": warmup_latency_s,
        "warmup_ttft_s": warmup_ttft_s,
        "results": results,
    }))

    if MODE == "lmcache" and avg_cached < 1.0:
        print("[WARN] avg_cached_tokens < 1 -- LMCache likely not engaged; "
              "check the MP server is up (lmcache ping) and versions match.",
              file=sys.stderr)


if __name__ == "__main__":
    asyncio.run(main())