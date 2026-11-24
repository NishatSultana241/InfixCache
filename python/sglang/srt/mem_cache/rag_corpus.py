"""
rag_corpus.py -- M2: pre-cache RAG reference documents into the DAG radix
tree ahead of time, so later generation requests whose prompts embed
retrieved document text can splice against them.

See DIVERGENCE_GUIDED_RECOMPUTE.md and the RAG-pivot plan (M0-M4) for
context. M0 confirmed empirically (real TinyLlama run) that a document
pre-warmed this way is discovered by the existing walk_plan ->
splice_fold_contiguous path as a non-leading (infix) match, with zero new
matching code.

Ingestion uses a plain max_new_tokens=0 (prefill-only) request through the
normal Engine/scheduler path -- Req.is_prefill_only is already a first-class
scheduler state; it runs one real forward pass and completes through the
existing cache_finished_req -> RadixCacheCpp._insert -> RadixTree.writing_through
path. No new C++/scheduler code is needed for insertion itself.

Pinning does NOT reuse RadixCacheCpp.match_prefix (the Python wrapper) --
its DAG-hop locking is request-lifecycle-shaped (released in
cache_finished_req), the wrong semantics for a corpus that must outlive any
one request. Instead this module calls the raw C++ match_prefix binding
(tree_cache.tree.match_prefix, no side effects) to resolve node identity and
lock_ref()s each node itself, tracking pins for corpus-lifetime cleanup.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

if TYPE_CHECKING:
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.mem_cache.radix_cache_cpp import RadixCacheCpp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocHandle:
    doc_id: str
    token_ids: List[int]
    node_ids: List[int]

    @property
    def num_tokens(self) -> int:
        return len(self.token_ids)


class RagCorpusBudgetError(RuntimeError):
    """Raised when pinning a document would exceed the configured token budget."""


def _resolve_and_lock_document_nodes(
    tree_cache: "RadixCacheCpp", token_ids: Sequence[int]
) -> List[int]:
    """Resolve the tree node(s) covering `token_ids` (already inserted, e.g.
    via a prior prefill-only ingestion) and lock_ref() each one so it resists
    LRU eviction indefinitely.

    Handles both the common case (document is one clean new node, found via
    the ordinary contiguous walk -> last_device_node) and the overlap case
    (document content partially coincides with previously-indexed content
    elsewhere in the tree, surfaced as dag_segments during the walk -- same
    shape RadixCacheCpp.match_prefix itself locks, just done here without its
    request-scoped release).
    """
    (
        device_indices_vec,
        _host_indices_length,
        node_gpu,
        _node_cpu,
        dag_segments,
    ) = tree_cache.tree.match_prefix(list(token_ids))

    matched_len = sum(int(t.numel()) for t in device_indices_vec)
    if matched_len < len(token_ids):
        raise RuntimeError(
            f"document not fully resident after ingest: matched {matched_len} "
            f"of {len(token_ids)} tokens -- was it actually inserted?"
        )

    node_ids: List[int] = []
    seen = set()
    for seg in dag_segments:
        nid = int(seg.node)
        if nid not in seen:
            tree_cache.tree.lock_ref(nid, True)
            node_ids.append(nid)
            seen.add(nid)
    if node_gpu is not None:
        gpu_id = int(node_gpu)
        if gpu_id not in seen:
            tree_cache.tree.lock_ref(node_gpu, True)
            node_ids.append(gpu_id)
            seen.add(gpu_id)

    if not node_ids:
        raise RuntimeError(
            "match_prefix returned no node to pin for a fully-matched document "
            "-- unexpected (matched_len == len(token_ids) but no node handle)."
        )
    return node_ids


class RagCorpus:
    """Tracks a set of pre-cached, pinned RAG documents against a token
    budget. Permanent lock_ref pinning is the only eviction-resistance
    mechanism the C++ tree has (no priority/TTL tiers, no host offload
    reachable from RadixCacheCpp) -- so pins are scoped to an explicit
    budget, enforced here, rather than pinning an unbounded corpus.
    """

    def __init__(
        self,
        tree_cache: "RadixCacheCpp",
        max_pinned_tokens: int,
        enable_eviction: bool = True,
    ):
        self.tree_cache = tree_cache
        self.max_pinned_tokens = max_pinned_tokens
        # Off switch for _evict_lru_until_fits: a budget overflow always
        # raises RagCorpusBudgetError immediately instead, the pre-eviction
        # behavior. Worth reaching for on a workload with large documents
        # and a tight budget (e.g. multinews) -- eviction can otherwise
        # reproduce the exact pre-M7 failure mode permanent pinning was
        # built to fix: a document evicted by a LATER document's ingestion
        # before its OWN paired query ever runs, if the budget is too tight
        # relative to the incoming document stream. Raising
        # max_pinned_tokens (SGLANG_RAG_CORPUS_MAX_PINNED_FRACTION) is the
        # other lever for the same symptom -- try that first; this flag is
        # for confirming/ruling out eviction churn as the cause, or for a
        # workload where hard-failing on overflow is preferable to any
        # eviction at all.
        self.enable_eviction = enable_eviction
        self._docs: Dict[str, DocHandle] = {}
        self._pinned_tokens = 0
        # LRU-eviction recency, keyed by doc_id. NOTE this is a coarser
        # signal than the vLLM port's DagCorpus.mark_used: nothing in the
        # live request path (match_prefix/_score_and_trim_dag_merge) knows
        # about RagCorpus doc identity today -- that would need threading a
        # node_id -> doc_id lookback into radix_cache_cpp.py's hot matching
        # path, touched by every request, not just RAG ones, which is a
        # bigger and riskier change than this eviction feature needs. So
        # this only refreshes at (re-)pin/get() time -- effectively FIFO by
        # pin order, not true recency-of-actual-use. Safety doesn't depend
        # on this being precise, though (see _evict_lru_until_fits).
        self._last_used: Dict[str, float] = {}

    @property
    def pinned_tokens(self) -> int:
        return self._pinned_tokens

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._docs

    def get(self, doc_id: str) -> Optional[DocHandle]:
        handle = self._docs.get(doc_id)
        if handle is not None:
            self.mark_used(doc_id)
        return handle

    def mark_used(self, doc_id: str) -> None:
        self._last_used[doc_id] = time.monotonic()

    def ingest_document(
        self,
        engine: "Engine",
        doc_id: str,
        token_ids: Sequence[int],
    ) -> DocHandle:
        """Prefill `token_ids` (max_new_tokens=0), then pin the resulting
        tree node(s) permanently. Idempotent: re-ingesting an already-known
        doc_id returns the existing handle unchanged.

        Raises RagCorpusBudgetError before submitting the prefill if pinning
        this document would exceed max_pinned_tokens -- ingestion (which
        allocates real KV pool slots) only happens after the budget check
        passes, so a rejected document costs nothing.
        """
        if doc_id in self._docs:
            self.mark_used(doc_id)
            return self._docs[doc_id]

        n = len(token_ids)
        if self._pinned_tokens + n > self.max_pinned_tokens:
            self._evict_lru_until_fits(n)
        if self._pinned_tokens + n > self.max_pinned_tokens:
            raise RagCorpusBudgetError(
                f"pinning document {doc_id!r} ({n} tokens) would exceed the "
                f"corpus budget ({self._pinned_tokens}/{self.max_pinned_tokens} "
                f"already pinned, nothing evictable freed enough room)"
            )

        engine.generate(input_ids=list(token_ids), sampling_params={"max_new_tokens": 0})
        return self.pin_ingested_document(doc_id, token_ids)

    def pin_ingested_document(self, doc_id: str, token_ids: Sequence[int]) -> DocHandle:
        """Pin an already-inserted document's tree node(s), tracking it
        against the token budget. Use this instead of ingest_document when
        the max_new_tokens=0 prefill was already submitted by a separate
        caller with no Engine handle of its own -- e.g. the scheduler-side
        RagCorpusIngestReqInput handler, which runs in the same process as
        tree_cache but has no Engine to call generate() through (the client
        that wants pinning submits the prefill itself, then sends this RPC).
        Idempotent, same as ingest_document.
        """
        if doc_id in self._docs:
            self.mark_used(doc_id)
            return self._docs[doc_id]

        token_ids = list(token_ids)
        n = len(token_ids)
        if self._pinned_tokens + n > self.max_pinned_tokens:
            self._evict_lru_until_fits(n)
        if self._pinned_tokens + n > self.max_pinned_tokens:
            raise RagCorpusBudgetError(
                f"pinning document {doc_id!r} ({n} tokens) would exceed the "
                f"corpus budget ({self._pinned_tokens}/{self.max_pinned_tokens} "
                f"already pinned, nothing evictable freed enough room)"
            )

        node_ids = _resolve_and_lock_document_nodes(self.tree_cache, token_ids)
        handle = DocHandle(doc_id=doc_id, token_ids=token_ids, node_ids=node_ids)
        self._docs[doc_id] = handle
        self._pinned_tokens += n
        self.mark_used(doc_id)
        logger.info(
            f"[rag_corpus] pinned doc_id={doc_id!r} tokens={n} nodes={node_ids} "
            f"total_pinned={self._pinned_tokens}/{self.max_pinned_tokens}"
        )
        return handle

    def _evict_lru_until_fits(self, needed_tokens: int) -> None:
        """Evict least-recently-(re-)pinned docs (see _last_used's docstring
        note on what "recently" means here), oldest first, until there's
        room for `needed_tokens` more.

        Safety: unpin_document only calls tree.lock_ref(nid, False) -- it
        UNLOCKS, it does not force reclaim (see that method's own
        docstring). If a live request is also currently holding its own
        separate request-scoped lock on that same node (match_prefix's own
        lock_ref(nid, True), released in cache_finished_req), the node's
        lock count simply stays > 0 after RagCorpus's own unlock, and the
        tree's native evict() leaves it alone regardless of what RagCorpus
        does here -- no separate active-in-flight-request bookkeeping is
        needed for that guarantee. This is different from (and simpler
        than) the vLLM port's DagCorpus, whose splice is a one-shot block
        COPY rather than a live shared tree reference, so it had no
        equivalent built-in ref-counted protection to lean on and had to
        build its own active_refs tracking instead.

        Guarded against a doomed pin: if needed_tokens alone exceeds the
        WHOLE budget, no amount of eviction can ever make room (evicting
        every existing doc frees at most max_pinned_tokens), so evicting
        anything at all here would just destroy other docs for nothing --
        skip straight to the caller's own post-call budget check, which
        raises with everything else left untouched.
        """
        if not self.enable_eviction:
            return
        if needed_tokens > self.max_pinned_tokens:
            return
        victims = sorted(self._docs, key=lambda doc_id: self._last_used.get(doc_id, 0.0))
        for doc_id in victims:
            if self._pinned_tokens + needed_tokens <= self.max_pinned_tokens:
                break
            logger.info(
                f"[rag_corpus] evicting doc_id={doc_id!r} (LRU) to make room "
                f"for {needed_tokens} incoming tokens"
            )
            self.unpin_document(doc_id)

    def unpin_document(self, doc_id: str) -> None:
        """Release this document's pin, making its nodes evictable again
        (does not force eviction; the tree reclaims them under normal LRU
        pressure once nothing else references them). No-op if unknown."""
        handle = self._docs.pop(doc_id, None)
        if handle is None:
            return
        for nid in handle.node_ids:
            try:
                self.tree_cache.tree.lock_ref(nid, False)
            except Exception as e:
                logger.warning(f"[rag_corpus] unlock failed doc_id={doc_id!r} nid={nid}: {e}")
        self._pinned_tokens -= handle.num_tokens
        self._last_used.pop(doc_id, None)

    def reset(self) -> None:
        """Unpin every document (for between-eval-run cleanup)."""
        for doc_id in list(self._docs):
            self.unpin_document(doc_id)
