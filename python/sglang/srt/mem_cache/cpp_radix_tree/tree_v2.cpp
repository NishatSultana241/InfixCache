#include "tree_v2.h"

#include <ATen/core/TensorBody.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/tensor.h>
#include <ATen/ops/zeros.h>
#include <c10/util/irange.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>
#include <algorithm>

#include "common.h"
#include "tree_v2_impl.h"
#include "tree_v2_node.h"

namespace radix_tree_v2 {
// Minimum confirmed token run required before writing_through() will redirect
// an insert into an existing node via a DAG merge edge, rather than just
// continuing the plain trie batch. Guards against block_size==1 (page_size=1)
// making content_index single-token-granular: a single common token (e.g. a
// repeated "\n") can hash-collide with the first block of some unrelated
// existing node, and without this check that collision alone would redirect
// a genuinely longer literal run (e.g. a shared system prompt) through a DAG
// edge into that unrelated node — truncating real reusable prefix instead of
// storing/matching it as ordinary trie content.
static constexpr std::size_t kMinMergeRun = 4;
// Opt-in insert-path fixes (SGLANG_DAG_SPLIT_FIX=1): offset==0-only run
// splitting and whole-node merges in writing_through. Default off.
static bool split_fix_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_SPLIT_FIX");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}
// Content hash of one page-aligned block of token ids.
static BlockHash hash_block(const token_slice& blk) {
  // FNV-1a over the raw token ids — fast, content-only (NOT path-dependent).
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0; i < blk.size(); ++i) {
    h ^= static_cast<std::uint64_t>(blk[i]);
    h *= 1099511628211ull;
  }
  return static_cast<BlockHash>(h);
}
std::size_t RadixTree::match_infix_count(const token_vec_t& _key) {
  auto [matches, reused] = match_infix(_key);
  return reused;
} 
at::Tensor RadixTree::node_device_indices(NodeHandle id) {
  return m_impl->id2node(id)->_unsafe_device_indices();
}
std::vector<std::tuple<int, std::size_t, std::size_t, NodeHandle, std::size_t>>
RadixTree::walk_plan(const token_vec_t& tokens, std::size_t min_reuse_len, bool skip_dag_hop) {
  auto plan = m_impl->tree_walk_plan(
      token_slice{tokens.data(), m_impl->align(tokens.size())},
      min_reuse_len, skip_dag_hop);
  std::vector<std::tuple<int, std::size_t, std::size_t, NodeHandle, std::size_t>> out;
  out.reserve(plan.size());
  for (const auto& s : plan)
    out.emplace_back(int(s.kind), s.query_offset, s.length,
                     s.node_id, s.node_offset);
  return out;
}
//
// pybind (next to the match_prefix binding):
//   .def("walk_plan", &RadixTree::walk_plan,
//        py::arg("tokens"), py::arg("min_reuse_len") = 64)
//
// Python smoke test (no scheduler changes yet — read-only call):
//   plan = tree.walk_plan(token_ids, 64)
//   for kind, qoff, length, nid, noff in plan:
//       print("REUSE" if kind else "COMPUTE", qoff, length, nid, noff)
 

// ----------------------------------------------------------------------------
// Returns:
//   matches        : the reusable infix blocks (may be non-contiguous!)
//   reused_tokens  : total tokens served from cache (sum of match lengths)
// ----------------------------------------------------------------------------
// ============================================================================
// match_infix  —  READ-ONLY content-addressed infix lookup
// ----------------------------------------------------------------------------
// IMPORTANT: this is a pure lookup. It must NOT mutate ref_count / hit_count
// or any size accounting — those counters are owned exclusively by lock_ref,
// which keeps m_evictable_size / m_protected_size in sync. Bumping them here
// desyncs that bookkeeping and triggers "Evictable size is wrong" in
// debug_print. Reference/size changes happen only in the real integration
// path (via lock_ref), never in a probe.
// ============================================================================
std::tuple<std::vector<InfixMatch>, std::size_t>
RadixTree::match_infix(const token_vec_t& _key) {
  if (m_impl->disabled) return {};

  // 1. Page-align the incoming key, then chop into fixed content blocks.
  const auto key = token_slice{_key.data(), m_impl->align(_key.size())};
  const std::size_t B = m_impl->block_size;

  std::vector<InfixMatch> matches;
  std::size_t reused_tokens = 0;

  // 2. Probe EACH block independently by content hash.
  //    Unlike a prefix walk, a miss here does NOT stop the scan — a later
  //    block can still be an infix hit even if an earlier block missed.
  for (std::size_t off = 0; off + B <= key.size(); off += B) {
    const auto blk = token_slice{key.data() + off, B};
    const BlockHash bh = hash_block(blk);

    auto it = m_impl->content_index.find(bh);
    if (it == m_impl->content_index.end()) {
      continue;  // brand-new content → scheduler will prefill it
    }

    TreeNode* node = m_impl->node_of(it->second.node_id);

    // (Optional) hash-collision guard — enable once tokens_equal exists.
    // if (!node->tokens_equal(blk)) continue;

    // HIT: this block's KV is already cached and reusable at THIS offset,
    //      even though the prefix before `off` may differ from any prior req.
    //      READ-ONLY: report the match, do NOT touch ref_count/hit_count.
    if (node->device_indices().defined()) {
      matches.push_back(InfixMatch{
          /*node=*/           it->second.node_id,
          /*query_offset=*/   off,

          /*insert_offset=*/  node->insert_offset,
          
          /*length=*/         B,
          /*device_indices=*/ node->device_indices()});
      reused_tokens += B;
    }
  }

  return {std::move(matches), reused_tokens};
}

static NodeHandle node2id(TreeNode* node) {
  return node->node_id;
}

RadixTree::RadixTree(bool disabled, std::optional<std::size_t> host_size, std::size_t page_size, std::size_t threshold,
                      std::size_t min_index_block_run)
    : m_impl(std::make_unique<Impl>(disabled, host_size.has_value(), page_size, host_size.value_or(0), threshold,
                                     min_index_block_run)) {}

RadixTree::~RadixTree() = default;



std::tuple<std::vector<at::Tensor>, std::size_t, NodeHandle, NodeHandle, std::vector<DagSegment>>
RadixTree::match_prefix(const token_vec_t& _key, bool skip_dag_hop) {
  if (m_impl->disabled) return {};

  const auto key = token_slice{_key.data(), m_impl->align(_key.size())};

  // ── DAG-aware walk: contiguous trie hops + merged-node hops ──
  auto [segments, total_matched] = m_impl->tree_walk_dag(key, skip_dag_hop);

  // Collect device indices IN WALK ORDER (not walk_to_root, which can't
  // traverse a DAG path — the merged node's m_parent belongs to the donor).
  // Also emit position metadata for every dag hop so Python can RoPE-correct.
  std::vector<at::Tensor> indices{};
  std::vector<DagSegment> dag_segments{};
  TreeNode* last_node = m_impl->root_node();
  TreeNode* last_trie_node = m_impl->root_node();   // lock anchor
  bool crossed_dag = false;

  for (const auto& seg : segments) {
    if (!seg.node->on_gpu()) break;

    if (seg.via_dag) {
      crossed_dag = true;
      auto idx = seg.node->device_indices();
      if (std::size_t(idx.size(0)) > seg.length)
        idx = idx.slice(0, 0, seg.length);
      indices.push_back(idx);
      dag_segments.push_back(DagSegment{
          seg.query_offset, seg.insert_offset, seg.length, node2id(seg.node)});
    } else {
      indices.push_back(seg.node->device_indices());
      if (!crossed_dag) last_trie_node = seg.node;  // only pre-dag trie nodes anchor
    }
    last_node = seg.node;
  }

  std::size_t host_hit_length = 0;

  // return the PRE-DAG trie node as the lockable anchor: its m_parent chain
  // is the request's own path, so walk-to-root locking protects the request's
  // trie prefix. Dag segments are locked individually by the Python wrapper.
  return {std::move(indices), host_hit_length,
          node2id(last_trie_node), node2id(last_trie_node), std::move(dag_segments)};

}
void RadixTree::set_plain_insert(bool on) { m_impl->plain_insert = on; }
void RadixTree::set_insert_stop_at_owned(bool on) { m_impl->insert_stop_at_owned = on; }
std::vector<std::pair<std::size_t, std::size_t>> RadixTree::last_insert_unadopted() {
  return m_impl->last_unadopted;
}
at::Tensor RadixTree::owned_slot_mask(at::Tensor slots) const {
  const auto cpu = to_cpu_long(slots.reshape({-1}));
  const auto* s = cpu.data_ptr<std::int64_t>();
  auto mask = at::zeros({cpu.numel()}, at::TensorOptions().dtype(at::kBool));
  auto* m = mask.data_ptr<bool>();
  for (std::int64_t i = 0; i < cpu.numel(); ++i)
    m[i] = m_impl->slot_owner.count(s[i]) > 0;
  return mask;
}
std::pair<NodeHandle, std::size_t> RadixTree::slot_owner_of(std::int64_t slot) const {
  const auto it = m_impl->slot_owner.find(slot);
  if (it == m_impl->slot_owner.end()) return {0, 0};
  return it->second;
}
// SGLANG_DAG_GRAM_INDEX: where the request's own (never cached) text sits.
// A token is private when no kGram-window that was inserted by an earlier
// request covers it. Returns (prefix, head, tail):
//   prefix: tokens of the key matched as a plain trie prefix (the shared
//           template), read-only;
//   head:   private tokens from `prefix` up to the first cached window --
//           the question, when it comes before the shared paragraphs;
//   tail:   the private run just before the key's shared closing text (at
//           most tail_skip tokens of cached windows at the very end skipped)
//           -- the question, when it comes after them.
std::tuple<std::size_t, std::size_t, std::size_t>
RadixTree::qpos_heads(const token_vec_t& key, std::size_t tail_skip) {
  auto& impl = *m_impl;
  const std::size_t K = Impl::kGram;
  const std::size_t n = key.size();
  if (impl.disabled || n < K) return {0, n, n};
  const std::size_t nw = n - K + 1;
  std::vector<char> known(nw);
  for (std::size_t i = 0; i < nw; ++i)
    known[i] = impl.gram_count.count(Impl::gram_hash(key.data() + i)) > 0;
  const std::size_t prefix =
      std::min(impl.prefix_length_readonly(token_slice{key.data(), impl.align(n)}), nw);
  std::size_t first = prefix;
  while (first < nw && !known[first]) ++first;
  const std::size_t head = (first < nw) ? first - prefix : n - prefix;
  std::ptrdiff_t i = static_cast<std::ptrdiff_t>(nw) - 1;
  while (i >= 0 && known[i] && static_cast<std::size_t>(nw - i) <= tail_skip) --i;
  std::ptrdiff_t j = i;
  while (j >= 0 && !known[j]) --j;
  return {prefix, head, static_cast<std::size_t>(i - j)};
}

void RadixTree::set_insert_tag(std::int64_t tag) { m_impl->insert_tag = tag; }
std::int64_t RadixTree::node_tag(NodeHandle id) {
  TreeNode* n = m_impl->node_of(id);
  return n ? n->tag : -1;
}
std::size_t RadixTree::node_insert_offset(NodeHandle id) {
  TreeNode* n = m_impl->node_of(id);
  return n ? n->insert_offset : 0;
}
// tree_v2.cpp / .h / binding
std::vector<int> RadixTree::node_tokens(NodeHandle id) {
  TreeNode* n = m_impl->node_of(id);
  if (!n) return {};
  const auto& t = n->_unsafe_tokens();
  return {t.begin(), t.end()};
}

// TODO(ancestor-walk-binding), divergence.py module docstring: the missing
// binding that lets compute_d_struct compare against a donor's REAL
// ancestor-path tokens instead of the hardcoded donor_prefix_tokens=[]
// dag_splice.py's _score_and_trim/_score_and_trim_dag_merge currently pass.
// Walk from the node's immediate parent up toward root (walk_to_root is
// leaf->root order; collected chunks are reversed below for root->node /
// chronological order), stopping once max_tokens is reached -- the walk
// itself is cheap pointer-chasing regardless of depth (bounded by
// walk_to_root's own kMaxHops safety net), only the token copies are capped.
std::vector<int> RadixTree::ancestor_tokens(NodeHandle id, std::size_t max_tokens) {
  TreeNode* n = m_impl->node_of(id);
  if (!n) return {};
  TreeNode* parent = n->parent();
  if (parent == nullptr) return {};  // n is root itself

  std::vector<std::vector<int>> chunks_leaf_to_root;
  std::size_t collected = 0;
  walk_to_root(parent, [&](TreeNode* t) {
    if (collected >= max_tokens) return;
    const auto& toks = t->_unsafe_tokens();
    chunks_leaf_to_root.emplace_back(toks.begin(), toks.end());
    collected += toks.size();
  });

  std::vector<int> out;
  out.reserve(std::min(collected, max_tokens));
  for (auto it = chunks_leaf_to_root.rbegin(); it != chunks_leaf_to_root.rend(); ++it)
    out.insert(out.end(), it->begin(), it->end());
  if (out.size() > max_tokens)
    out.erase(out.begin(), out.end() - max_tokens);  // keep the tail (closest to n)
  return out;
}

// Same walk as ancestor_tokens, but the KV slots of the last max_tokens
// ancestor tokens (the context the node was cached under), for the junction
// score (dag_splice.junction_distance). Empty if any of them left the GPU.
at::Tensor RadixTree::ancestor_device_indices(NodeHandle id, std::size_t max_tokens) {
  TreeNode* n = m_impl->node_of(id);
  if (!n || n->parent() == nullptr) return at::empty({0}, at::kLong);
  std::vector<at::Tensor> chunks_leaf_to_root;
  std::size_t collected = 0;
  bool ok = true;
  walk_to_root(n->parent(), [&](TreeNode* t) {
    if (collected >= max_tokens || !ok) return;
    if (!t->on_gpu()) { ok = false; return; }
    chunks_leaf_to_root.push_back(t->_unsafe_device_indices());
    collected += chunks_leaf_to_root.back().numel();
  });
  if (!ok || chunks_leaf_to_root.empty()) return at::empty({0}, at::kLong);
  std::reverse(chunks_leaf_to_root.begin(), chunks_leaf_to_root.end());
  at::Tensor out = at::cat(chunks_leaf_to_root);
  const auto total = out.numel();
  if (total > static_cast<int64_t>(max_tokens))
    out = out.slice(0, total - static_cast<int64_t>(max_tokens));
  return out;
}
//================FABLE==========================
void RadixTree::sever_dag_links(TreeNode* node) {
  const NodeHandle my_id = node->node_id;

  // 1) BACKLINKS
  for (auto& [key, child_id] : node->dag_children) {
    auto child = m_impl->node_of(child_id);
    if (!child) continue;
    child->remove_parent_edges_from(my_id);   // keeps extra_parent_keys in sync
  }
  node->dag_children.clear();

  // 2) FORWARD LINKS
  for (const auto& e : node->extra_parents) {
    auto lender = m_impl->node_of(e.parent_id);
    if (!lender) continue;
    for (auto it = lender->dag_children.begin(); it != lender->dag_children.end(); )
      it = (it->second == my_id) ? lender->dag_children.erase(it) : std::next(it);
  }
  node->clear_parent_edges();

  // 3) INDEX
  unindex_blocks(node); 
}

void RadixTree::unindex_blocks(TreeNode* node) {
  // Was an O(content_index size) full-map scan -- the actual source of the
  // measured superlinear eviction blowup (confirmed via microbenchmark: this
  // function, called once per evicted node, dominated once the GPU pool
  // started requiring eviction on every insert). Delegates to the
  // O(node's own entries) version now that every content_index writer
  // records its keys on the owning node -- see TreeNode::content_index_keys.
  m_impl->unindex_blocks(node);
}

std::vector<at::Tensor> RadixTree::evict(std::size_t num_tokens) {
  if (m_impl->disabled || num_tokens == 0) return {};
  // Was: collect_leaves_device() (full tree walk) + build a fresh
  // std::priority_queue from ALL of them, every single call -- O(tree
  // size) per evict() regardless of how few tokens were requested.
  // Now: walk m_impl's intrusive LRU list directly from the
  // least-recently-used end. The list is maintained incrementally
  // (see resync_lru_candidacy / touch_lru / lru_link_back in
  // tree_v2_impl.h), so this loop only touches nodes it actually
  // considers or evicts -- O(1) amortized per node instead of O(tree
  // size) per call.
  std::vector<at::Tensor> evicted_values;
  std::size_t num_evict = 0;
  int skip_dag = 0, skip_io = 0, skip_lock = 0, n_freed = 0;

  TreeNode* cursor = m_impl->lru_tail;
  while (num_evict < num_tokens && cursor != nullptr) {
    TreeNode* node = cursor;
    TreeNode* prev = node->lru_prev;  // capture before `node` can be destroyed below

    if (!node->on_gpu() || node->ref_count != 0) { skip_lock++; cursor = prev; continue; }

    if (!node->dag_evictable()) {
      skip_dag++;
      sever_dag_links(node);    // borrow edges only (ref_count==0 guaranteed above)
    } else {
      unindex_blocks(node);
    }

    if (!node->is_io_free()) { skip_io++; cursor = prev; continue; }

    evicted_values.push_back(node->device_indices());
    num_evict += node->length();
    n_freed++;

    TreeNode* parent = node->parent();
    m_impl->remove_device_node(node);  // destroys `node`; may lru_link_back(parent)

    // If the parent just became a fresh candidate (this was its last
    // child), consider it next -- lets a single call cascade up a
    // thinning chain instead of freeing only one level per call, same as
    // the old code's mid-loop heap.push(parent) did.
    cursor = parent->in_lru ? parent : prev;
  }

  // SGLANG_DEBUG_EVICT=1: print per-call eviction stats. skip_dag counts
  // nodes evicted anyway despite having DAG edges (sever_dag_links pays
  // O(dag_children + extra_parents) to tear them down first) -- the thing
  // we actually want a number for, not a guess.
  static const bool debug_evict = std::getenv("SGLANG_DEBUG_EVICT") != nullptr;
  if (debug_evict) {
    fprintf(stderr, "[EVICT] want=%zu freed=%zu nodes=%d skip_dag=%d skip_io=%d skip_lock=%d\n",
            num_tokens, num_evict, n_freed, skip_dag, skip_io, skip_lock);
  }
  return evicted_values;
}
//================FABLE==========================


std::tuple<std::vector<std::tuple<IOTicket, at::Tensor, at::Tensor>>, std::size_t>
RadixTree::writing_through(const token_vec_t& _key, at::Tensor value) {
  if (m_impl->disabled) return {};
  _assert(_key.size() == std::size_t(value.size(0)), "Key and value must have the same size");

  // just align the key to the page size, clip the unaligned tail
  const auto key = token_slice{_key.data(), m_impl->align(_key.size())};
  const std::size_t B = m_impl->block_size;

  // walk the tree to find the right place to insert
  const auto [host_node, host_prefix_length] = m_impl->tree_walk(key);

  // SGLANG_DAG_SAFE_INSERT (plain inserts only). A request that shared a
  // donor in place (DAG hop) holds the DONOR's slot ids in that range. The
  // plain insert used to store them in a new node as well, so two nodes owned
  // the same slots and evicting either freed KV the other still served.
  // Here a slot already owned by a node is never adopted again: the insert
  // follows that node instead (a whole-node, same-slot match, i.e. exactly
  // the in-place share), and anything it cannot hang reachably is reported
  // in last_unadopted for the caller to free (at finish) or keep using.
  // The merging insert (plain_insert off) takes this path too, with one more
  // step (2b): a run of the caller's own slots whose content a cached node
  // already holds is linked to that node by an edge instead of stored again.
  // The unsafe merging path below used to adopt borrowed (in-place) slots
  // into a second node, and the caller freed them while the donor still
  // served them -- every later request read overwritten KV.
  if (safe_insert_enabled()) {
    auto& impl = *m_impl;
    const std::size_t B = impl.block_size;
    const std::size_t n = key.size();
    impl.last_unadopted.clear();
    const auto vcpu = to_cpu_long(value.slice(0, 0, static_cast<std::int64_t>(n)));
    const auto* vs = vcpu.data_ptr<std::int64_t>();
    auto owned = [&](std::size_t p) { return impl.slot_owner.count(vs[p]) > 0; };
    // record the caller-owned (not tree-owned) positions of [a, b)
    auto mark_unadopted = [&](std::size_t a, std::size_t b) {
      std::size_t p = a;
      while (p < b) {
        while (p < b && owned(p)) ++p;
        std::size_t q = p;
        while (q < b && !owned(q)) ++q;
        if (q > p) impl.last_unadopted.emplace_back(p, q);
        p = q;
      }
    };

    TreeNode* parent = host_node;
    std::size_t off = host_prefix_length;
    while (off < n) {
      // 1. an existing trie child: those tokens are already stored (by this
      //    request's earlier insert, or by another request with other slots)
      const auto kb = token_vec_t{key.begin() + off, key.begin() + off + B};
      const auto cit = parent->find_child(kb);
      if (cit != parent->end()) {
        TreeNode* child = cit->second.get();
        const std::size_t plen = impl.align(child->diff_key(key.subspan(off), B) + B);
        TreeNode* tgt = (plen < child->length()) ? impl.split_node(cit, plen) : child;
        mark_unadopted(off, off + plen);  // duplicates only; shared slots are owned
        parent = tgt;
        off += plen;
        continue;
      }
      // 2. a slot some node already owns: the request shared that node in place
      const auto oit = impl.slot_owner.find(vs[off]);
      if (oit != impl.slot_owner.end()) {
        TreeNode* o = impl.node_of(oit->second.first);
        // SGLANG_DAG_HANG_BORROWED: the shared run may start or end inside o
        // (in-place gaps, a head probe's computed head). Split o at the run's
        // page-aligned ends and link this path through the run, so later
        // walks reach the rest of the document instead of stopping here.
        if (hang_borrowed_enabled() && !impl.insert_stop_at_owned && o != nullptr &&
            o != parent && !o->is_root() && oit->second.second % B == 0) {
          bool cycle = false;  // o must not already be on this path
          for (TreeNode* t = parent; t != nullptr && !t->is_root(); t = t->parent())
            if (t == o) { cycle = true; break; }
          const std::size_t k = oit->second.second;
          std::size_t m = 0;
          if (!cycle) {
            const auto ocpu = to_cpu_long(o->device_indices());
            const auto* os = ocpu.data_ptr<std::int64_t>();
            const auto& ot = o->tokens();
            while (off + m < n && k + m < o->length() && os[k + m] == vs[off + m] &&
                   ot[k + m] == key[off + m])
              ++m;
            m = m / B * B;
          }
          if (m > 0) {
            auto iter_of = [&](TreeNode* x) {
              return x->parent()->find_child(
                  token_vec_t{x->tokens().begin(), x->tokens().begin() + B});
            };
            if (k > 0) impl.split_node(iter_of(o), k);  // o keeps the suffix
            TreeNode* piece = (m < o->length()) ? impl.split_node(iter_of(o), m) : o;
            if (piece->add_parent_edge(ParentEdge{parent->node_id, off}))
              impl.link_child(parent, piece, token_slice{key.data() + off, B});
            parent = piece;
            off += m;
            continue;
          }
        }
        bool follow =!impl.insert_stop_at_owned && o != nullptr && o != parent &&
                      oit->second.second == 0 && off + o->length() <= n &&
                      o->tokens_equal_at(0, key.subspan(off, o->length()));
        if (follow) {
          const auto ocpu = to_cpu_long(o->device_indices());
          const auto* os = ocpu.data_ptr<std::int64_t>();
          for (std::size_t i = 0; follow && i < o->length(); ++i) follow = os[i] == vs[off + i];
        }
        if (follow) {
          if (o->add_parent_edge(ParentEdge{parent->node_id, off}))
            impl.link_child(parent, o, token_slice{key.data() + off, B});
          parent = o;
          off += o->length();
          continue;
        }
        mark_unadopted(off, n);  // nowhere reachable to hang the rest
        break;
      }
      // 2b. merging insert: a cached node that starts with these tokens and
      //     matches whole (SGLANG_DAG_SPLIT_FIX's rule) gets an edge from
      //     here; the caller's slots for that range stay the caller's. Only
      //     where tree_walk_dag would hop, and never into a node already on
      //     this path (a cycle).
      auto mergeable = [&](std::size_t p) -> TreeNode* {
        if (impl.plain_insert || p + B > n) return nullptr;
        const auto it = impl.content_index.find(hash_block(token_slice{key.data() + p, B}));
        if (it == impl.content_index.end() || it->second.offset != 0) return nullptr;
        TreeNode* e = impl.node_of(it->second.node_id);
        if (e == nullptr || !e->on_gpu() || e->is_root() || p + e->length() > n ||
            !e->tokens_equal_at(0, key.subspan(p, e->length())))
          return nullptr;
        return e;
      };
      if (TreeNode* e = mergeable(off); e != nullptr && e != parent &&
          impl.dag_hop_taken(e, off, e->length())) {
        bool cycle = false;
        for (TreeNode* t = parent; t != nullptr && !t->is_root(); t = t->parent())
          if (t == e) { cycle = true; break; }
        if (!cycle) {
          if (e->add_parent_edge(ParentEdge{parent->node_id, off}))
            impl.link_child(parent, e, token_slice{key.data() + off, B});
          mark_unadopted(off, off + e->length());
          parent = e;
          off += e->length();
          continue;
        }
      }
      // 3. the maximal run of caller-owned slots becomes one new node (the
      //    merging insert also ends it where a mergeable node's content starts)
      std::size_t run_end = off + 1;
      while (run_end < n && !owned(run_end) &&
             !(run_end % B == 0 && mergeable(run_end) != nullptr))
        ++run_end;
      run_end = off + impl.align(run_end - off);
      if (run_end == off) {  // an owned slot inside this page
        mark_unadopted(off, n);
        break;
      }
      const bool index_this_doc = n >= impl.min_index_block_run;
      TreeNode* created = impl.create_device_node(
          parent, {key.begin() + off, key.begin() + run_end},
          value.slice(0, off, run_end), off, /*do_index=*/index_this_doc);
      if (gram_index_enabled()) impl.add_grams(created, key, off, run_end);
      if (index_this_doc) {
        for (std::size_t o = off; o + B <= run_end; o += B) {
          const BlockHash bh = hash_block(token_slice{key.data() + o, B});
          const auto [it, inserted] = impl.content_index.emplace(
              bh, Impl::BlockRef{created->node_id, o - off});
          if (inserted) created->content_index_keys.push_back(bh);
          impl.index_copy(bh, created, o - off);
        }
      }
      parent = created;
      off = run_end;
    }
    walk_to_root(host_node, [&](TreeNode* nd) { nd->hit_count++; });
    _assert(!impl.use_hicache, "SGLANG_DAG_SAFE_INSERT does not support hicache");
    return {std::vector<std::tuple<IOTicket, at::Tensor, at::Tensor>>{}, host_prefix_length};
  }

  // ── DAG insert: process the uncovered suffix block-by-block. On a
  //    content_index hit, ADD AN EDGE to the existing node (merge) instead
  //    of creating a duplicate; on a miss, create a node for a maximal run
  //    of missing blocks (batched, so the common no-merge case stays one
  //    node like before). ──────────────────────────────────────────────
  TreeNode* current_parent = host_node;
  std::size_t off = host_prefix_length;
  while (off < key.size()) {
    // SGLANG_DAG_SPLIT_FIX: if current_parent already has a trie child for the
    // next block, DESCEND into it (splitting it if the key only matches part)
    // instead of merging/creating below. tree_walk above is trie-only, so it
    // cannot see nodes hung under a DAG-merged donor; without this, a second
    // insert of the same request (the next prefill chunk) hit the "child
    // exists" branch further down, skipped one block and re-anchored to
    // host_node, hanging the rest of the key where no match can reach it.
    if (split_fix_enabled()) {
      const auto kb0 = token_vec_t{key.begin() + off, key.begin() + off + B};
      const auto cit = current_parent->find_child(kb0);
      if (cit != current_parent->end()) {
        TreeNode* child = cit->second.get();
        const std::size_t plen = m_impl->align(child->diff_key(key.subspan(off), B) + B);
        current_parent = (plen < child->length()) ? m_impl->split_node(cit, plen) : child;
        off += plen;
        continue;
      }
    }
    const auto blk = token_slice{key.data() + off, B};
    const BlockHash bh = hash_block(blk);

    auto it = m_impl->content_index.find(bh);
    TreeNode* existing =
        (it != m_impl->content_index.end()) ? m_impl->node_of(it->second.node_id) : nullptr;

    // Confirm a real multi-token run matches before trusting the single-block
    // hash hit — see kMinMergeRun above.
    const bool run_confirmed = existing != nullptr &&
        off + kMinMergeRun <= key.size() &&
        existing->length() >= kMinMergeRun &&
        existing->tokens_equal_at(0, token_slice{key.data() + off, kMinMergeRun});

    bool merge_ok = !m_impl->plain_insert && existing != nullptr && existing->on_gpu() &&
        existing != current_parent && it->second.offset == 0 && run_confirmed;
    // Consume the WHOLE donor node on a merge, and refuse the merge unless the
    // key matches all of it. Everything inserted after a merge is hung as a
    // child of `existing`, i.e. after its FULL content. If the key only
    // matched a prefix of `existing` (e.g. the 4-token run_confirmed check
    // passed but the node is longer and then diverges), a later match_prefix
    // follows the hop, runs into the divergence inside `existing`, and never
    // reaches those children -- the tokens just inserted cannot be found
    // again. A chunked request then re-matches a shorter prefix every round
    // and re-prefills the same chunk forever (observed: d 12 multinews,
    // rematch 629 < inserted 658, 1000+ identical rounds). The old
    // one-block-per-node fragmentation hid this because donor nodes were 1-5
    // tokens, so a 4-token match usually was the whole node. Gated on
    // SGLANG_DAG_SPLIT_FIX so the default insert path is unchanged.
    std::size_t merge_len = B;
    if (merge_ok && split_fix_enabled()) {
      const auto& et = existing->_unsafe_tokens();
      std::size_t m = 0;
      while (m < et.size() && off + m < key.size() && et[m] == key[off + m]) ++m;
      if (m < et.size()) merge_ok = false;   // partial match: fall through to the MISS path
      else merge_len = m;
    }
    // Merge only where tree_walk_dag would hop (e.g. SGLANG_DAG_SAME_POS_HOPS
    // refuses a donor at another position); otherwise the next match stops
    // at this edge and a chunked request re-matches short (rematch 90 of a
    // 1048-token prefill). `hop_len` is what the walk would cover.
    if (merge_ok) {
      std::size_t hop_len = B;
      while (off + hop_len + B <= key.size() && existing->length() >= hop_len + B &&
             existing->tokens_equal_at(hop_len, token_slice{key.data() + off + hop_len, B}))
        hop_len += B;
      merge_ok = m_impl->dag_hop_taken(existing, off, hop_len);
    }
    if (merge_ok) {
      // O(1) dedup (was an O(existing parents) linear scan) -- see
      // extra_parent_keys' comment in tree_v2_node.h.
      const auto edge = ParentEdge{current_parent->node_id, off};
      if (existing->add_parent_edge(edge)) {
        m_impl->link_child(current_parent, existing, blk);
      }
      current_parent = existing;
      off += merge_len;
      continue;
    }

    // MISS: batch up a maximal run of consecutive missing blocks into ONE node
    std::size_t run_end = off + B;
    // plain_insert: no index-driven splitting -- the whole suffix is one node,
    // exactly what a standard radix tree would store.
    if (m_impl->plain_insert) run_end = key.size();
    // Stop the run only on a collision that could ACTUALLY be merged later --
    // i.e. offset==0 (some other node's own start), matching the merge check
    // above (line ~329) and tokens_prefix_equal's node-start-only comparison
    // (tree_v2_node.h), which is the only kind of content_index entry any
    // merge (here or in tree_walk_dag's lookup-time hop) can ever succeed on.
    // Before this fix, ANY offset collision stopped the run -- but a non-zero
    // -offset entry can never pass tokens_prefix_equal, so it was cutting a
    // new node boundary for a "merge" that could never happen. Content is
    // hashed per single page_size-token block (dense, not anchor-sampled),
    // so on any corpus with repeated short phrases this fired on nearly
    // every token once enough documents were indexed, fragmenting later
    // documents into ~1300-1400 nodes of 1-5 tokens each (see
    // vldb_submission/new_finding.md Section 2's root-cause note). Gating on
    // offset==0 removes only the spurious splits; the dense per-token index
    // itself is untouched, so Phase B's interior/overlapping-span matching
    // (tree_walk_plan, which uses any offset) keeps its full resolution.
    // OPT-IN (SGLANG_DAG_SPLIT_FIX=1): only stop the run on offset==0
    // collisions, as described above. Default OFF = the original behavior
    // (stop on a collision at ANY offset), because with the fix on,
    // `concurrent_eval.py d 12 multinews 12` never finishes: the scheduler
    // spins in forward_extend's rotate_key_by_delta (RoPE re-rotation of
    // DAG-merged KV). With the fix off the same command completes. The root
    // cause of that spin is not yet understood.
    while (!m_impl->plain_insert && run_end + B <= key.size()) {
      const auto nblk = token_slice{key.data() + run_end, B};
      const auto nit = m_impl->content_index.find(hash_block(nblk));
      if (nit != m_impl->content_index.end() && (!split_fix_enabled() || nit->second.offset == 0))
        break;
      run_end += B;
    }
    // MISS path, before create_device_node:
    const auto kb = token_vec_t{key.begin() + off, key.begin() + off + B};
    if (current_parent->find_child(kb) != current_parent->end()) {
      off += B;                 // child exists — don't overwrite; skip this block
      current_parent = host_node;  // and re-anchor conservatively
      continue;
    }
    const bool index_this_doc = key.size() >= m_impl->min_index_block_run;
    TreeNode* created = m_impl->create_device_node(
        current_parent,
        {key.begin() + off, key.begin() + run_end},
        value.slice(0, off, run_end),
        off,
        /*do_index=*/index_this_doc);
    if (gram_index_enabled()) m_impl->add_grams(created, key, off, run_end);
    // register every block of the new node so future requests can merge into
    // it — but only for documents long enough to be worth the hashing tax;
    // short documents remain reachable via ordinary prefix lookup regardless.
    if (index_this_doc) {
      for (std::size_t o = off; o + B <= run_end; o += B) {
        const BlockHash bh = hash_block(token_slice{key.data() + o, B});
        const auto [it, inserted] = m_impl->content_index.emplace(
            bh, Impl::BlockRef{created->node_id, o - off});
        // only record ownership if OUR emplace actually won -- otherwise
        // this hash already belongs to some other node and we'd wrongly
        // erase that node's entry when we ourselves get evicted.
        if (inserted) created->content_index_keys.push_back(bh);
        m_impl->index_copy(bh, created, o - off);
      }
    }
    current_parent = created;
    off = run_end;
  }

  // add the hit count for the device node
  walk_to_root(host_node, [&](TreeNode* n) { n->hit_count++; });

  std::vector<std::tuple<IOTicket, at::Tensor, at::Tensor>> result;

  // don't write through if hicache is disabled (no host memory), fast path
  if (!m_impl->use_hicache) return {std::move(result), host_prefix_length};
  throw std::runtime_error("Not implemented yet");
}

std::tuple<IOTicket, std::vector<at::Tensor>> RadixTree::loading_onboard(NodeHandle, at::Tensor) {
  if (m_impl->disabled) return {};
  throw std::runtime_error("Not implemented yet");
}

void RadixTree::commit_writing_through(IOTicket, bool) {
  if (m_impl->disabled) return;
  throw std::runtime_error("Not implemented yet");
}

void RadixTree::commit_loading_onboard(IOTicket, bool) {
  if (m_impl->disabled) return;
  throw std::runtime_error("Not implemented yet");
}

void RadixTree::reset() {
  m_impl->reset();
}

void RadixTree::lock_ref(NodeHandle node_id, bool increment) {
  if (m_impl->disabled) return;
  m_impl->lock_ref(node_id, increment);
}

std::size_t RadixTree::evictable_size() const {
  return m_impl->evictable_size();
}

std::size_t RadixTree::protected_size() const {
  return m_impl->protected_size();
}

std::size_t RadixTree::total_size() const {
  return m_impl->total_size();
}

}  // namespace radix_tree_v2
