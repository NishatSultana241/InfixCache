#pragma once
#include <c10/util/irange.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iosfwd>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <tuple>
#include <utility>
#include <vector>
#include <algorithm>

#include "common.h"
#include "tree_v2.h"
#include "tree_v2_node.h"
#include "anchor_hash.h"

namespace radix_tree_v2 {

using node_iterator_t = typename TreeNode::iterator_t;

// Content hash type for the multi-root infix index.
using BlockHash = std::uint64_t;

// Opt-in (SGLANG_DAG_HOP_AFTER_SPLIT=1): let tree_walk_dag try a DAG hop right
// after a partial trie match splits a node. Default off.
inline bool hop_after_split_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_HOP_AFTER_SPLIT");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// Opt-in (SGLANG_DAG_SAME_POS_HOPS=1): share a donor in place only when its KV
// already sits at the recipient's position. A hop that would need a RoPE shift
// is not taken; tree_walk_dag reports it instead and walk_plan turns it into a
// REUSE segment, which the fold path copies and rotates into the request's own
// slots. Without this, the shift was applied to the donor's SHARED K in place
// (model_runner's infix_rotate loop) while the node kept its old
// insert_offset, so every later reader saw K at the wrong position.
inline bool same_pos_hops_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_SAME_POS_HOPS");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// Opt-in (SGLANG_DAG_VERSIONS=1), without SGLANG_DAG_INPLACE_SHARE: a DAG hop
// is never taken in place. The walk stops there and reports the donor (as for
// a shifted same_pos hop), so walk_plan plans it as REUSE and the fold path
// (dag_splice.py) chooses WHICH cached version of the document to copy, or to
// recompute it. With in-place sharing the hop is taken as usual and
// radix_cache_cpp.py's match_prefix makes that choice on the shared span.
inline bool dag_versions_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_VERSIONS");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// Opt-in (SGLANG_DAG_INPLACE_SHARE=1): K is stored without RoPE and the
// attention kernel rotates it by each reader's own position, so a donor's KV
// is valid at ANY offset. Shifted hops then share it in place (no copy, no
// rotation), which overrides SGLANG_DAG_SAME_POS_HOPS.
inline bool inplace_share_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_INPLACE_SHARE");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// SGLANG_DAG_INPLACE_MIN_LEN (default 16): a shifted hop shorter than this is
// not shared in place. At page_size 1 any common token can hit the content
// index, and a 1-token in-place hop saves nothing but still blocks the
// request's inserts at the borrowed slot.
inline std::size_t inplace_min_len() {
  static const std::size_t v = [] {
    const char* e = std::getenv("SGLANG_DAG_INPLACE_MIN_LEN");
    return e != nullptr ? static_cast<std::size_t>(std::strtoul(e, nullptr, 10))
                        : std::size_t{16};
  }();
  return v;
}

// Opt-in (SGLANG_DAG_SAFE_INSERT=1, plain inserts only): track which node owns
// each KV slot, and never store a slot in a second node. See writing_through.
inline bool safe_insert_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_SAFE_INSERT");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// Opt-in (SGLANG_DAG_GRAM_INDEX=1): token-precise content index -- a count of
// every kGram-token window of text inserted into the tree (by window start
// inside the inserting node), so qpos_heads can tell, token by token, whether
// a request's text was already cached by another request. content_index only
// holds page/anchor-aligned blocks, so its matches start up to ~50 tokens into
// a shared paragraph. Windows are owned by the node that inserted them and
// dropped when it is evicted; a later split leaves them with the original
// node (a few stale or missing windows, fine for qpos_heads' run lengths).
// SGLANG_DAG_MULTI_COPY (2026-10-21, neighbour-context experiment): index
// every cached copy of a block (content_all, up to kMaxCopies per hash), not
// just the first, and at a mid-prompt lookup (tree_walk_plan Phase B) reuse
// the copy whose stored token run keeps matching the request longest -- the
// copy computed with the request's own neighbours. Needs copies to exist:
// use with plain inserts (SGLANG_SPLICE_CONTENT_INDEX_ONLY / PLAIN_INSERT);
// a merging insert keeps one copy per block.
inline bool multi_copy_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_MULTI_COPY");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// SGLANG_DAG_CONTEXT_PICK (2026-10-22, with SGLANG_DAG_MULTI_COPY): among the
// cached copies of a block that match the request about as long as the best
// (>= 90% of its length), Phase B reuses the one computed under the most
// similar context -- Jaccard of the token sets of the
// SGLANG_DAG_CONTEXT_WINDOW (256) tokens before the copy on its cached path
// vs before the match in the request. Off = longest match, as before.
inline bool context_pick_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_CONTEXT_PICK");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}
inline std::size_t context_window() {
  static const std::size_t v = [] {
    const char* e = std::getenv("SGLANG_DAG_CONTEXT_WINDOW");
    return e != nullptr ? static_cast<std::size_t>(std::strtoul(e, nullptr, 10)) : std::size_t{256};
  }();
  return v;
}

// SGLANG_DAG_EDGE_WALK (2026-10-21): in tree_walk_plan Phase B, a match
// that reaches the end of a cached node continues into that node's child --
// first its trie child (the same donor's next tokens, KV computed right
// after this node), else a DAG child edge -- as long as the request keeps
// matching, so one reuse runs across several nodes. Emitted as one REUSE
// segment per node piece; candidates (with SGLANG_DAG_MULTI_COPY) are ranked
// by the whole walked length.
inline bool edge_walk_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_EDGE_WALK");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

inline bool gram_index_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_GRAM_INDEX");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// Opt-in (SGLANG_DAG_SPLIT_REINDEX=1): keep content_index offsets correct
// across split_node. See rebase_index_after_split.
// Opt-in (SGLANG_DAG_HANG_BORROWED=1, with safe insert): a request that shared
// a run of another node's slots starting mid-node (in-place gaps, head probe)
// splits that node at the run's ends and links its path through the run, so
// the next walk follows the whole document instead of stopping. See
// writing_through.
inline bool hang_borrowed_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_HANG_BORROWED");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

// SGLANG_DAG_WALK_DEBUG=1: print where tree_walk_dag stops (debug only)
inline bool walk_debug_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_WALK_DEBUG");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

inline bool split_reindex_enabled() {
  static const bool v = [] {
    const char* e = std::getenv("SGLANG_DAG_SPLIT_REINDEX");
    return e != nullptr && e[0] == '1';
  }();
  return v;
}

inline at::Tensor to_cpu_long(const at::Tensor& t) {
  return t.cpu().to(at::kLong).contiguous();
}

struct RadixTree::Impl {
 public:
  Impl(bool disabled, bool use_hicache, std::size_t page_size, std::size_t host_size, std::size_t threshold,
       std::size_t min_index_block_run = 0)
      : m_root(/*node_id_=*/0),
        m_evictable_size(0),
        m_protected_size(0),
        m_cached_vec(),
        m_node_map(),
        m_node_counter(1),  // start from 1 to avoid confusion with root node
        disabled(disabled),
        use_hicache(use_hicache),
        page_size(page_size),
        block_size(page_size),  // infix granularity == page size
        threshold(threshold),
        min_index_block_run(min_index_block_run) {
    _assert(page_size > 0, "Page size must be greater than zero");
    _assert(use_hicache == (host_size > 0), "Hierarchical cache is enabled iff host size > 0");
    m_root.ref_count = 1;                  // root node is always protected
    m_cached_vec.reserve(page_size);       // to avoid repeated allocations
    m_node_map[m_root.node_id] = &m_root;  // add root to the map
  }
  TreeNode* root_node() { return &m_root; }
  // ── tree_v2_impl.h : link_child, corrected for owning m_children ───────
  void link_child(TreeNode* parent, TreeNode* existing, const token_slice& blk) {
    _assert(parent != nullptr && existing != nullptr);
    parent->add_dag_child(token_vec_t{blk.begin(), blk.end()}, existing->node_id);
  }
  
  // ── 1a. content_index now stores WHERE in the node the block lives ──────
  // (replaces `std::unordered_map<BlockHash, NodeHandle> content_index;`)
  struct BlockRef {
    NodeHandle  node_id;
    std::size_t offset;   // block start within the node's m_tokens
  };
  std::unordered_map<BlockHash, BlockRef> content_index;
  // SGLANG_DAG_MULTI_COPY: every copy of a block, newest last.
  static constexpr std::size_t kMaxCopies = 8;
  std::unordered_map<BlockHash, std::vector<BlockRef>> content_all;
  void index_copy(BlockHash bh, TreeNode* node, std::size_t off) {
    if (!multi_copy_enabled()) return;
    auto& v = content_all[bh];
    for (const auto& r : v)
      if (r.node_id == node->node_id && r.offset == off) return;
    v.push_back(BlockRef{node->node_id, off});
    if (v.size() > kMaxCopies) v.erase(v.begin());
    node->content_all_keys.push_back(bh);
  }

  // SGLANG_DAG_GRAM_INDEX (see gram_index_enabled): window hash -> count.
  static constexpr std::size_t kGram = 16;
  std::unordered_map<std::uint64_t, std::uint32_t> gram_count;
  static std::uint64_t gram_hash(const token_t* t) {
    std::uint64_t h = 1469598103934665603ull;  // FNV-1a
    for (std::size_t i = 0; i < kGram; ++i) {
      h ^= static_cast<std::uint64_t>(t[i]);
      h *= 1099511628211ull;
    }
    return h;
  }
  // windows starting in [begin, end) of key (they may run past end into the
  // rest of the key, so text straddling two nodes is still indexed)
  void add_grams(TreeNode* node, token_slice key, std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end && i + kGram <= key.size(); ++i) {
      const auto h = gram_hash(key.data() + i);
      ++gram_count[h];
      node->gram_keys.push_back(h);
    }
  }
  void drop_grams(TreeNode* node) {
    for (const auto h : node->gram_keys) {
      const auto it = gram_count.find(h);
      if (it != gram_count.end() && --it->second == 0) gram_count.erase(it);
    }
    node->gram_keys.clear();
  }
  // trie-only prefix match length, read-only (tree_walk splits nodes)
  std::size_t prefix_length_readonly(token_slice key) {
    std::size_t total = 0;
    TreeNode* node = &m_root;
    while (key.size() >= page_size) {
      const auto it = node->find_child(token_vec_t{key.begin(), key.begin() + page_size});
      if (it == node->end()) break;
      node = it->second.get();
      const std::size_t m = node->diff_key(key, 0);
      total += m;
      if (m < node->length()) break;
      key = key.subspan(m);
    }
    return total;
  }

  // SGLANG_DAG_SAFE_INSERT: KV slot -> (owning node, offset in that node).
  // Maintained on create/split/remove only while the flag is on.
  std::unordered_map<std::int64_t, std::pair<NodeHandle, std::size_t>> slot_owner;
  // Key ranges [begin, end) of the last writing_through whose slots were not
  // adopted by the tree and are still owned by the caller.
  std::vector<std::pair<std::size_t, std::size_t>> last_unadopted;
  // Set by the caller before writing_through: stop at the first slot another
  // node owns instead of following it (an unfinished request keeps its slots).
  bool insert_stop_at_owned = false;

  void own_slots(TreeNode* node) {
    if (!safe_insert_enabled() || !node->on_gpu()) return;
    const auto cpu = to_cpu_long(node->device_indices());
    const auto* s = cpu.data_ptr<std::int64_t>();
    for (std::int64_t i = 0; i < cpu.numel(); ++i)
      slot_owner[s[i]] = {node->node_id, static_cast<std::size_t>(i)};
  }

  void disown_slots(TreeNode* node) {
    if (!safe_insert_enabled() || !node->on_gpu()) return;
    const auto cpu = to_cpu_long(node->device_indices());
    const auto* s = cpu.data_ptr<std::int64_t>();
    for (std::int64_t i = 0; i < cpu.numel(); ++i) {
      const auto it = slot_owner.find(s[i]);
      if (it != slot_owner.end() && it->second.first == node->node_id) slot_owner.erase(it);
    }
  }

  // ── eviction-candidate LRU list ──────────────────────────────────────
  // Intrusive doubly-linked list of nodes currently qualifying as eviction
  // candidates (is_leaf() && ref_count == 0), ordered lru_head (most
  // recently used) -> lru_tail (least recently used). Replaces evict()'s
  // old collect_leaves_device() + full-heap-rebuild (O(tree size) EVERY
  // call) with O(1) incremental maintenance: every place that can change
  // whether a node qualifies (add_child, remove_device_node, lock_ref)
  // calls resync_lru_candidacy/lru_link_back below; every place that
  // touches a node on a cache hit (tree_walk/tree_walk_dag/tree_walk_plan)
  // calls touch_lru to keep recency order meaningful.
  TreeNode* lru_head = nullptr;
  TreeNode* lru_tail = nullptr;

  void lru_link_front(TreeNode* node) {
    node->lru_prev = nullptr;
    node->lru_next = lru_head;
    if (lru_head) lru_head->lru_prev = node;
    lru_head = node;
    if (!lru_tail) lru_tail = node;
    node->in_lru = true;
  }

  void lru_link_back(TreeNode* node) {
    node->lru_next = nullptr;
    node->lru_prev = lru_tail;
    if (lru_tail) lru_tail->lru_next = node;
    lru_tail = node;
    if (!lru_head) lru_head = node;
    node->in_lru = true;
  }

  // Idempotent: safe to call on a node already unlinked.
  void lru_unlink(TreeNode* node) {
    if (!node->in_lru) return;
    if (node->lru_prev) node->lru_prev->lru_next = node->lru_next;
    else lru_head = node->lru_next;
    if (node->lru_next) node->lru_next->lru_prev = node->lru_prev;
    else lru_tail = node->lru_prev;
    node->lru_prev = node->lru_next = nullptr;
    node->in_lru = false;
  }

  // Idempotent: call after ANY change that might affect whether `node`
  // qualifies as an eviction candidate (children gained/lost, ref_count
  // changed). Newly-qualifying nodes go to the front (most-recently-used
  // position) -- appropriate for "just created" or "just unlocked", which
  // is everything this is used for except the parent-revival case in
  // remove_device_node (that one calls lru_link_back directly instead --
  // see the comment there for why).
  void resync_lru_candidacy(TreeNode* node) {
    if (node->is_root()) return;  // root is never an eviction candidate
    const bool qualifies = node->is_leaf() && node->ref_count == 0;
    if (qualifies && !node->in_lru) lru_link_front(node);
    else if (!qualifies && node->in_lru) lru_unlink(node);
  }

  // Move an already-linked candidate to the front on a cache hit. No-op
  // for anything not currently a candidate (internal nodes are never
  // linked in the first place).
  void touch_lru(TreeNode* node) {
    if (!node->in_lru || node == lru_head) return;
    lru_unlink(node);
    lru_link_front(node);
  }

  // index_blocks / unindex_blocks: change the stored value only
  void index_blocks(TreeNode* node) {
    const auto& toks = node->_unsafe_tokens();
    for (std::size_t off : find_anchors(toks.data(), toks.size())) {
      if (off + page_size > toks.size()) break;   // anchors are sorted; tail guard
      token_slice blk{toks.data() + off, page_size};
      const BlockHash bh = hash_block(blk);
      content_index[bh] = BlockRef{node->node_id, off};
      node->content_index_keys.push_back(bh);
      index_copy(bh, node, off);
    }
  }
  // O(entries this node itself added), not O(content_index size) -- walks
  // node->content_index_keys (populated by every content_index writer, both
  // this function and writing_through's fixed block-aligned MISS-path loop)
  // instead of recomputing anchors or scanning the whole map.
  void unindex_blocks(TreeNode* node) {
    for (std::uint64_t bh : node->content_index_keys) {
      const auto it = content_index.find(bh);
      if (it != content_index.end() && it->second.node_id == node->node_id)
        content_index.erase(it);
    }
    node->content_index_keys.clear();
    for (std::uint64_t bh : node->content_all_keys) {
      const auto it = content_all.find(bh);
      if (it == content_all.end()) continue;
      auto& v = it->second;
      v.erase(std::remove_if(v.begin(), v.end(),
                             [&](const BlockRef& r) { return r.node_id == node->node_id; }),
              v.end());
      if (v.empty()) content_all.erase(it);
    }
    node->content_all_keys.clear();
  }
  // SGLANG_DAG_SPLIT_REINDEX: split_node moves old_node's first prefix_length
  // tokens into new_node, but old_node's content_index entries kept offsets
  // measured from its OLD start. Every entry then pointed prefix_length tokens
  // off, so the Phase-B content-hash scan (which verifies the token at the
  // stored offset) could never find that content again. Re-point each entry:
  // blocks in the prefix move to new_node, the rest shift down.
  void rebase_index_after_split(TreeNode* new_node, TreeNode* old_node,
                                std::size_t prefix_length) {
    std::vector<std::uint64_t> kept;
    for (std::uint64_t bh : old_node->content_index_keys) {
      const auto it = content_index.find(bh);
      if (it == content_index.end() || it->second.node_id != old_node->node_id) continue;
      if (it->second.offset < prefix_length) {
        it->second.node_id = new_node->node_id;
        new_node->content_index_keys.push_back(bh);
      } else {
        it->second.offset -= prefix_length;
        kept.push_back(bh);
      }
    }
    old_node->content_index_keys = std::move(kept);
    std::vector<std::uint64_t> kept_all;
    for (std::uint64_t bh : old_node->content_all_keys) {
      const auto it = content_all.find(bh);
      if (it == content_all.end()) continue;
      bool moved = false;
      for (auto& r : it->second) {
        if (r.node_id != old_node->node_id) continue;
        if (r.offset < prefix_length) { r.node_id = new_node->node_id; moved = true; }
        else r.offset -= prefix_length;
      }
      (moved ? new_node->content_all_keys : kept_all).push_back(bh);
    }
    old_node->content_all_keys = std::move(kept_all);
  }

  // NOTE: every other user of content_index (insert-time merge in
  // writing_through, the lazy probe in tree_walk_dag) now reads
  // `cit->second.node_id` and can ALSO handle `offset != 0` — for now,
  // keep their old behavior by requiring `cit->second.offset == 0` there.
  TreeNode* split_node(node_iterator_t iterator, std::size_t prefix_length) {
    // from `parent -> old_node` to `parent-> new_node -> old_node`
    // the prefix part of the old node is moved to the new node
    auto old_node_ptr = std::move(iterator->second);
    auto new_node_ptr = std::make_unique<TreeNode>(m_node_counter++);
    auto* old_node = old_node_ptr.get();
    auto* new_node = new_node_ptr.get();
    auto* parent = old_node->parent();
    // set up data structures
    split_prefix(new_node, old_node, prefix_length);

    // propagate insert_offset across the split:
    //   new_node (prefix half) begins where old_node began
    //   old_node (suffix half) now begins prefix_length tokens later
    new_node->insert_offset = old_node->insert_offset;
    new_node->tag = old_node->tag;
    old_node->insert_offset = old_node->insert_offset + prefix_length;
    
    // set up parent-child relationship
    add_child(new_node, std::move(old_node_ptr));
    add_child(parent, std::move(new_node_ptr), iterator);
    m_node_map[new_node->node_id] = new_node;  // add to the map
    // Incoming DAG edges point at where the node's content STARTS, which is
    // now new_node (the prefix half); old_node keeps the node id but holds
    // the suffix. Before 2026-10-22 the edges stayed on old_node, so a later
    // edge hop landed on the suffix's tokens (hang-borrowed splits donors
    // often: turn-2 lookups fell back to many short splices). Outgoing edges
    // (dag_children) leave from the node's end and stay on old_node.
    if (!old_node->extra_parents.empty()) {
      for (const auto& e : old_node->extra_parents) {
        TreeNode* lender = node_of(e.parent_id);
        if (lender != nullptr)
          for (auto& [blk, child_id] : lender->dag_children)
            if (child_id == old_node->node_id) child_id = new_node->node_id;
        new_node->add_parent_edge(e);
      }
      old_node->clear_parent_edges();
    }
    if (split_reindex_enabled()) rebase_index_after_split(new_node, old_node, prefix_length);
    index_blocks(new_node);                    // keep content index in sync
    own_slots(new_node);                       // prefix half's slots moved here
    own_slots(old_node);                       // suffix half's offsets shifted
    return new_node;
  }

  // node: x -> [GPU]
  // do_index: whether to register this node's blocks into content_index via
  // the anchor-based index_blocks() below. Callers that already decided a
  // document is below min_index_block_run should pass false here too —
  // otherwise this call re-indexes the same content that the fixed
  // block-aligned loop in writing_through() was told to skip.
  TreeNode* create_device_node(TreeNode* parent, token_vec_t vec, at::Tensor indices, std::size_t insert_offset = 0,
                                bool do_index = true) {
    auto new_node_ptr = std::make_unique<TreeNode>(m_node_counter++);
    auto new_node = new_node_ptr.get();
    new_node_ptr->_unsafe_tokens() = std::move(vec);
    new_node_ptr->_unsafe_device_indices() = std::move(indices);

    new_node_ptr->insert_offset = insert_offset;
    new_node_ptr->tag = insert_tag;

    m_evictable_size += new_node_ptr->length();
    add_child(parent, std::move(new_node_ptr));
    m_node_map[new_node->node_id] = new_node;  // add to the map
    if (do_index) index_blocks(new_node);      // register block content -> node
    own_slots(new_node);
    return new_node;
  }

  // node: [GPU] -> x
  void remove_device_node(TreeNode* node) {
    _assert(node->on_gpu_only() && node->ref_count == 0);
    m_evictable_size -= node->length();
    unindex_blocks(node);  // drop block content -> node entries
    drop_grams(node);
    disown_slots(node);
    lru_unlink(node);      // node is leaving the tree entirely
    TreeNode* parent = node->parent();
    const std::size_t node_id = node->node_id;   // capture before erase_child destroys `node`
    parent->erase_child(get_key(node));          // `node` is a dangling pointer after this line
    m_node_map.erase(node_id);  // remove from the map
    // parent may have just become a leaf again (this was its last child).
    // Link at the TAIL (most evictable), not resync_lru_candidacy's usual
    // front: a parent whose whole subtree just got evicted for being cold
    // is itself the best next candidate, and this lets a single evict()
    // call cascade up a thinning chain instead of freeing one level per
    // call (mirrors the old collect-and-heap code's mid-loop heap.push,
    // which made a revived parent immediately poppable in the same call).
    if (!parent->is_root() && parent->is_leaf() && parent->ref_count == 0 && !parent->in_lru)
      lru_link_back(parent);
  }
  // ── DAG-aware walk result: one entry per matched segment ──────────────
  struct MatchedSegment {
    TreeNode*   node;
    std::size_t query_offset;   // where this segment sits in the QUERY
    std::size_t insert_offset;  // where the node's KV was stored originally
    std::size_t length;
    bool        via_dag;        // reached through a dag_children edge
  };

  // DAG-aware walk: identical to tree_walk while descending m_children,
  // but on a trie miss it additionally probes dag_children (exact one-block
  // key) and continues through merged nodes. Returns per-segment info so
  // the caller can RoPE-correct via_dag segments (query != insert offset).
  // NOTE: does NOT split nodes on partial dag matches — a dag_children key
  // is always exactly one block, so partial matches can't occur on that hop.
  // ── add to TreeNode (next to tokens_prefix_equal) ──
  // Compare `blk` against m_tokens starting at `offset` (memcmp-style).
  // ── add to Impl (dump these at request end or via a stats hook) ──
  struct DagWalkStats {
    std::size_t edge_hit = 0;        // hop via existing dag_children edge
    std::size_t index_miss = 0;      // content_index had no entry
    std::size_t verify_reject = 0;   // hash hit but token verify / guard failed
    std::size_t lazy_merge = 0;      // lookup-time merge succeeded
    std::size_t intra_pages = 0;     // extra pages harvested inside merged nodes
    std::size_t beyond_gap = 0;      // shareable content beyond the miss point
  } dag_walk_stats;

  // skip_dag_hop: ablation control (SGLANG_SPLICE_DISABLE_DAG_MERGE) --
  // default false preserves today's behavior exactly for every existing
  // caller. When true, step 2 below (dag_children edge / lookup-time merge)
  // never runs, so a trie miss just breaks out immediately, same as a
  // genuine miss against a plain radix tree with no merge edges at all.
  // shifted_out (SGLANG_DAG_SAME_POS_HOPS): if the walk stopped at a hop it
  // did not take because the donor sits at another position, the donor node
  // and how many tokens it would have covered; {nullptr, 0} otherwise.
  // Whether tree_walk_dag takes a hop into `merged` at query offset `pos`
  // covering `len` tokens. The merging insert (tree_v2.cpp writing_through)
  // asks the same question: a merge the walk would refuse hangs the rest of
  // the key where no later match can reach it.
  // Among node's DAG edges keyed by key's first page, the on-GPU target that
  // starts with that page and matches key longest (a target that no longer
  // starts with it -- stale after a split -- is skipped: its KV is other text).
  TreeNode* best_dag_child(TreeNode* node, token_slice key) {
    if (key.size() < page_size) return nullptr;
    const token_vec_t blk{key.begin(), key.begin() + page_size};
    const auto [b, e] = node->dag_children.equal_range(blk);
    TreeNode* best = nullptr;
    std::size_t best_len = 0;
    for (auto it = b; it != e; ++it) {
      TreeNode* c = node_of(it->second);
      if (c == nullptr || !c->on_gpu() || !c->tokens_prefix_equal(blk)) continue;
      std::size_t l = page_size;
      while (l + page_size <= key.size() && l + page_size <= c->length() &&
             c->tokens_equal_at(l, key.subspan(l, page_size)))
        l += page_size;
      // a target matched to its end continues into its trie children: count
      // that too, so a piece that leads on along the request's own path
      // beats an equally long piece that ends the match (ties at the piece
      // boundary are common once hang-borrowed has split donors)
      if (l == c->length()) l += trie_continuation(c, key.subspan(l));
      if (l > best_len) { best = c; best_len = l; }
    }
    return best;
  }

  // tokens of key matched by walking down from node's end through trie
  // children only (read-only, no splits)
  std::size_t trie_continuation(TreeNode* node, token_slice key) {
    std::size_t total = 0;
    while (key.size() >= page_size) {
      const auto it = node->find_child(token_vec_t{key.begin(), key.begin() + page_size});
      if (it == node->end() || !it->second->on_gpu()) break;
      TreeNode* c = it->second.get();
      std::size_t l = 0;
      while (l + page_size <= key.size() && l + page_size <= c->length() &&
             c->tokens_equal_at(l, key.subspan(l, page_size)))
        l += page_size;
      total += l;
      if (l < c->length()) break;
      key = key.subspan(l);
      node = c;
    }
    return total;
  }

  bool dag_hop_taken(const TreeNode* merged, std::size_t pos, std::size_t len) const {
    return !((dag_versions_enabled() && !inplace_share_enabled()) ||
             (same_pos_hops_enabled() &&
              (!inplace_share_enabled() || len < inplace_min_len()) &&
              merged->insert_offset != pos));
  }

  std::pair<std::vector<MatchedSegment>, std::size_t>
  tree_walk_dag(token_slice key, bool skip_dag_hop = false,
                std::pair<TreeNode*, std::size_t>* shifted_out = nullptr) {
    _assert(key.size() % page_size == 0, "Key should be page-aligned");

    std::vector<MatchedSegment> segments;
    std::size_t total_matched = 0;
    TreeNode* node = &m_root;

    const auto now = std::chrono::steady_clock::now();
    while (key.size() > 0) {
      // ── 1. normal trie hop (owned children) ──
      const auto iterator = node->find_child(get_key(key));
      if (iterator != node->end()) {
        node = iterator->second.get();
        const auto prefix_length = align(node->diff_key(key, page_size) + page_size);

        if (prefix_length < node->length()) {
          TreeNode* tail = split_node(iterator, prefix_length);
          segments.push_back(MatchedSegment{
              tail, total_matched, tail->insert_offset, prefix_length, false});
          total_matched += prefix_length;
          // SGLANG_DAG_HOP_AFTER_SPLIT=1: the split leaves a node boundary
          // exactly at the divergence point, so keep walking from it instead
          // of returning. `tail`'s only child is the diverging suffix, so the
          // next iteration's trie hop misses and the DAG hop below gets its
          // chance here. Without this, the first lookup (match_prefix) could
          // not hop, but the very next one (walk_plan's own internal walk,
          // same round) could, so Phase B treated the span as already matched
          // by Phase A and skipped it: the request reused nothing that round.
          // With skip_dag_hop the hop never runs, so the result is unchanged.
          if (!hop_after_split_enabled()) return {std::move(segments), total_matched};
          node = tail;
          key = key.subspan(prefix_length);
          continue;
        }

        node->access(now);
        touch_lru(node);
        segments.push_back(MatchedSegment{
            node, total_matched, node->insert_offset, prefix_length, false});
        total_matched += prefix_length;
        key = key.subspan(prefix_length);
        continue;
      }

      // ── 2. DAG hop: prior edge, or lookup-time merge via content index ──
      // skip_dag_hop=true takes this branch out entirely, falling through
      // to the plain-miss `break` below -- identical to what a real radix
      // tree with no merge edges at all would do here.
      if (!skip_dag_hop && key.size() >= page_size) {
        const auto blk_key = token_vec_t{key.begin(), key.begin() + page_size};
        TreeNode* merged = nullptr;

        // (a) existing edge (the longest-matching one; stale edges skipped)
        merged = best_dag_child(node, key);
        if (merged != nullptr) dag_walk_stats.edge_hit++;

        // (b) LOOKUP-TIME MERGE: no edge yet — probe the global content index
        if (merged == nullptr) {
          const BlockHash bh = hash_block(token_slice{blk_key.data(), page_size});
          const auto cit = content_index.find(bh);
          if (cit == content_index.end()) {
            dag_walk_stats.index_miss++;
          } else {
            TreeNode* cand = node_of(cit->second.node_id);
            if (cand != nullptr && cand->on_gpu()
                && cand != node
                && cand->tokens_prefix_equal(blk_key)) {
              merged = cand;
              dag_walk_stats.lazy_merge++;
              // O(1) dedup (was an O(existing parents) linear scan) --
              // see extra_parent_keys' comment in tree_v2_node.h.
              cand->add_parent_edge(ParentEdge{node->node_id, total_matched});
              node->add_dag_child(blk_key, cand->node_id);
            } else {
              dag_walk_stats.verify_reject++;
            }
          }
        }

        if (merged != nullptr && merged->on_gpu()) {
          merged->access(now);
          touch_lru(merged);

          // ── NEW: continue INSIDE the merged node, page by page ──
          // We entered at merged's block 0; harvest as many subsequent
          // pages as both the key and the node's verified tokens allow.
          std::size_t len = page_size;
          while (key.size() > len
                && merged->length() >= len + page_size
                && merged->tokens_equal_at(len, key.subspan(len, page_size))) {
            len += page_size;
            dag_walk_stats.intra_pages++;
          }

          // A hop that matches merged to its end continues through merged's
          // trie children: judge the whole run, not the first node. Under
          // hang-borrowed, later requests split a shared piece at their own
          // boundaries, so a request's edge can lead to a 1-token head of a
          // long run; judged alone it fell under SAME_POS_HOPS' minimum and
          // the next turn stopped there (adaptive_repair.md section 32).
          // (only a hop under the minimum needs it, so long hops pay nothing)
          std::size_t run = len;
          if (len < inplace_min_len() && len == merged->length())
            run += trie_continuation(merged, key.subspan(len));
          if (!dag_hop_taken(merged, total_matched, run)) {
            if (walk_debug_enabled())
              fprintf(stderr, "[WALK-DBG] hop refused at %zu len %zu node %zu ins_off %zu\n",
                      total_matched, len, (size_t)merged->node_id, merged->insert_offset);
            if (shifted_out != nullptr) *shifted_out = {merged, len};
            break;
          }

          segments.push_back(MatchedSegment{
              merged, total_matched, merged->insert_offset, len, true});
          total_matched += len;
          key = key.subspan(len);
          node = merged;
          continue;
        }
      }

      if (walk_debug_enabled() && !segments.empty() && key.size() >= page_size) {
        std::size_t nd = 0;
        for (const auto& kv : node->dag_children) (void)kv, ++nd;
        fprintf(stderr, "[WALK-DBG] stop at %zu after %s, node %zu len %zu children %zu dag %zu "
                "next_tok %d last_via_dag %d\n", total_matched,
                segments.back().via_dag ? "dag" : "trie", (size_t)node->node_id, node->length(),
                (size_t)std::distance(node->begin(), node->end()), nd, (int)key[0],
                (int)segments.back().via_dag);
      }
      break;
    }
    // ── lookahead: shareable content beyond the miss point ──
    for (auto k = key; k.size() >= page_size; k = k.subspan(page_size))
      if (content_index.count(hash_block(k.subspan(0, page_size))))
        dag_walk_stats.beyond_gap += page_size;
      
    static std::size_t calls = 0;
    /*if (++calls % 100 == 0)
      std::cerr << "[DAG-STATS] edge=" << dag_walk_stats.edge_hit
                << " miss=" << dag_walk_stats.index_miss
                << " reject=" << dag_walk_stats.verify_reject
                << " lazy=" << dag_walk_stats.lazy_merge
                << " intra=" << dag_walk_stats.intra_pages 
                << " beyond=" << dag_walk_stats.beyond_gap << "\n";*/

    return {std::move(segments), total_matched};
  }
  struct PlanSegment {
    enum Kind : std::uint8_t { COMPUTE = 0, REUSE = 1 };
    Kind        kind;
    std::size_t query_offset;  // where the segment starts in the query
    std::size_t length;        // tokens (page-aligned)
    // REUSE only:
    NodeHandle  node_id = 0;   // donor node
    std::size_t node_offset = 0;  // donor-internal start (token index)
  };
 
  // ── 1c. the planner: contiguous walk first, then gap scan ───────────────
  // min_reuse_len: profitability gate — spans shorter than this are folded
  // into COMPUTE (copying 16 tokens isn't worth the splice bookkeeping).
  // skip_dag_hop: forwarded to the internal tree_walk_dag call below (see
  // its own comment) -- without this, Phase B's own anchor scan starts
  // AFTER whatever tree_walk_dag matched via a merge edge, silently
  // excluding that span from Phase B's search instead of leaving it for
  // Phase B to (re-)find by content hash.
  std::vector<PlanSegment> tree_walk_plan(token_slice key,
                                        std::size_t min_reuse_len,
                                        bool skip_dag_hop = false) {
    _assert(key.size() % page_size == 0, "Key should be page-aligned");
    std::vector<PlanSegment> plan;

    // Phase A: reuse the existing contiguous dag-aware walk untouched.
    std::pair<TreeNode*, std::size_t> shifted{nullptr, 0};
    auto [segments, matched] = tree_walk_dag(key, skip_dag_hop, &shifted);
    // The contiguous prefix is handled by the existing prefix_indices path;
    // the plan describes only what lies BEYOND it.
    const std::size_t pos = matched;    // base offset of the remainder
    const token_slice full = key;       // whole query (SGLANG_DAG_CONTEXT_PICK)
    key = key.subspan(matched);

    const auto now = std::chrono::steady_clock::now();

    std::size_t compute_start = pos;    // open COMPUTE run start
    // SGLANG_DAG_SAME_POS_HOPS: the DAG found the donor right at the prefix
    // end but did not share it (position differs). Plan it as REUSE so the
    // fold path copies and rotates it into the request's own slots.
    if (shifted.first != nullptr && shifted.second >= min_reuse_len) {
      plan.push_back(PlanSegment{PlanSegment::REUSE, pos, shifted.second,
                                 shifted.first->node_id, 0});
      compute_start = pos + shifted.second;
    }
    auto flush_compute = [&](std::size_t upto) {
      if (upto > compute_start)
        plan.push_back(PlanSegment{PlanSegment::COMPUTE, compute_start,
                                   upto - compute_start});
    };

    // Phase B: probe at QUERY anchor positions (content-defined; matches
    // the anchor positions index_blocks used on the donor side).
    const auto anchors = find_anchors(key.data(), key.size());
    for (std::size_t a : anchors) {
      const std::size_t q_abs = pos + a;        // absolute query offset
      if (q_abs < compute_start) continue;      // inside an emitted REUSE span
      if (a + page_size > key.size()) break;

      token_slice blk = key.subspan(a, page_size);
      const BlockHash bh = hash_block(blk);
      // candidate copies: the primary entry, plus (SGLANG_DAG_MULTI_COPY)
      // every indexed copy; keep the one that matches the request longest
      std::vector<BlockRef> cands;
      const auto cit = content_index.find(bh);
      if (cit != content_index.end()) cands.push_back(cit->second);
      if (multi_copy_enabled()) {
        const auto ait = content_all.find(bh);
        if (ait != content_all.end())
          cands.insert(cands.end(), ait->second.rbegin(), ait->second.rend());
      }
      // pieces: (node, offset in node, length) of one walked match
      using Piece = std::tuple<TreeNode*, std::size_t, std::size_t>;
      std::vector<Piece> best;
      std::size_t len = 0;
      // SGLANG_DAG_CONTEXT_PICK: every candidate's (length, context score, pieces)
      std::vector<std::tuple<std::size_t, double, std::vector<Piece>>> scored;
      std::unordered_set<std::int32_t> qctx;
      if (context_pick_enabled()) {
        const std::size_t w = std::min(context_window(), q_abs);
        qctx.insert(full.begin() + (q_abs - w), full.begin() + q_abs);
      }
      // Jaccard of the request's preceding tokens with the context the copy at
      // (node d, offset off) was computed under: d's tokens before off, then
      // its ancestors' along the cached path, up to the same window
      auto context_score = [&](TreeNode* d, std::size_t off) {
        std::unordered_set<std::int32_t> dctx;
        std::size_t need = context_window();
        for (TreeNode* t = d; t != nullptr && !t->is_root() && need > 0; t = t->parent()) {
          const auto& tt = t->_unsafe_tokens();
          std::size_t end = (t == d) ? off : tt.size();
          std::size_t take = std::min(need, end);
          dctx.insert(tt.begin() + (end - take), tt.begin() + end);
          need -= take;
        }
        std::size_t inter = 0;
        for (auto x : dctx) inter += qctx.count(x);
        const std::size_t uni = dctx.size() + qctx.size() - inter;
        return uni == 0 ? 1.0 : static_cast<double>(inter) / uni;
      };
      for (const auto& c : cands) {
        TreeNode* d = node_of(c.node_id);
        TreeNode* const d0 = d;
        if (d == nullptr || !d->on_gpu() || !d->tokens_equal_at(c.offset, blk)) continue;
        std::vector<Piece> pieces;
        std::size_t total = 0, noff = c.offset, init = page_size;
        while (d != nullptr) {
          // Greedy-extend forward, token-wise (offsets are arbitrary now).
          const auto& dtoks = d->_unsafe_tokens();
          std::size_t l = init;
          while (a + total + l < key.size() && noff + l < dtoks.size()
                 && dtoks[noff + l] == key[a + total + l])
            ++l;
          pieces.emplace_back(d, noff, l);
          total += l;
          // SGLANG_DAG_EDGE_WALK: reached this node's end and the request
          // goes on -> continue into the child that holds the next tokens
          if (!edge_walk_enabled() || noff + l != dtoks.size()
              || a + total + page_size > key.size() || total % page_size != 0)
            break;
          token_slice nb = key.subspan(a + total, page_size);
          token_vec_t kb{nb.begin(), nb.end()};
          TreeNode* nxt = nullptr;
          const auto cit2 = d->find_child(kb);
          if (cit2 != d->end()) nxt = cit2->second.get();
          if (nxt == nullptr) nxt = best_dag_child(d, key.subspan(a + total));
          if (nxt == nullptr || !nxt->on_gpu() || !nxt->tokens_equal_at(0, nb)) break;
          d = nxt; noff = 0; init = page_size;
        }
        if (context_pick_enabled()) {
          scored.emplace_back(total, context_score(d0, c.offset), std::move(pieces));
          continue;
        }
        if (total > len) { len = total; best = std::move(pieces); }
      }
      if (!scored.empty()) {  // SGLANG_DAG_CONTEXT_PICK: best context among near-longest
        std::size_t maxlen = 0;
        for (const auto& s : scored) maxlen = std::max(maxlen, std::get<0>(s));
        double bs = -1.0;
        for (auto& s : scored)
          if (10 * std::get<0>(s) >= 9 * maxlen && std::get<1>(s) > bs) {
            bs = std::get<1>(s); len = std::get<0>(s); best = std::move(std::get<2>(s));
          }
      }
      if (best.empty()) continue;

      if (len < min_reuse_len) continue;        // not profitable

      flush_compute(q_abs);                     // close COMPUTE run before us
      std::size_t q = q_abs;
      for (const auto& [pn, po, pl] : best) {
        pn->access(now);
        touch_lru(pn);
        plan.push_back(PlanSegment{PlanSegment::REUSE, q, pl, pn->node_id, po});
        q += pl;
      }
      compute_start = q_abs + len;
    }

    flush_compute(pos + key.size());            // trailing COMPUTE (incl. tail)
    return plan;
}
  /**
   * @brief Walk the tree to find the node that matches the key.
   * If the key partially matches a node, it will split that node.
   * @return A pair containing the last node that matches the key and
   * the total prefix length matched (on gpu and cpu) so far.
   */
  std::pair<TreeNode*, std::size_t> tree_walk(token_slice key) {
    _assert(key.size() % page_size == 0, "Key should be page-aligned");

    std::size_t total_prefix_length = 0;
    TreeNode* node = &m_root;

    const auto now = std::chrono::steady_clock::now();
    while (key.size() > 0) {
      const auto iterator = node->find_child(get_key(key));
      if (iterator == node->end()) break;

      // walk to the child node
      node = iterator->second.get();

      // at least `page_size` tokens are matched, and there may be more tokens to match
      // the return value prefix_length is no less than `page_size`
      const auto prefix_length = align(node->diff_key(key, page_size) + page_size);
      total_prefix_length += prefix_length;

      // split the node if the prefix is not the whole token vector
      if (prefix_length < node->length()) {
        return {split_node(iterator, prefix_length), total_prefix_length};
      }

      // we have matched the whole key, continue to the next node
      node->access(now);
      touch_lru(node);
      key = key.subspan(prefix_length);
    }

    return {node, total_prefix_length};
  }

  std::vector<TreeNode*> collect_leaves() const {
    std::vector<TreeNode*> leaves;
    std::vector<TreeNode*> stack = {};

    auto process_node = [&](TreeNode* node) {
      if (node->is_leaf()) {
        if (node->ref_count == 0) {
          leaves.push_back(node);
        }
      } else {
        stack.push_back(node);
      }
    };
    for (const auto& [_, child] : m_root) {
      process_node(child.get());
    }
    while (!stack.empty()) {
      const auto node = stack.back();
      stack.pop_back();
      for (const auto& [_, child] : *node) {
        process_node(child.get());
      }
    }
    return leaves;
  }

  std::vector<TreeNode*> collect_leaves_device() const {
    // for non-hicache, every leaf device node is a leaf node (since no backup on host)
    if (!use_hicache) return collect_leaves();
    std::vector<TreeNode*> leaves;
    std::vector<TreeNode*> stack = {};

    auto process_node = [&](TreeNode* node) {
      if (!node->on_gpu()) return;  // skip nodes that are not on GPU

      if (node->is_leaf_device()) {
        if (node->ref_count == 0) {
          leaves.push_back(node);
        }
      } else {
        stack.push_back(node);
      }
    };
    for (const auto& [_, child] : m_root) {
      process_node(child.get());
    }
    while (!stack.empty()) {
      const auto node = stack.back();
      stack.pop_back();
      for (const auto& [_, child] : *node) {
        process_node(child.get());
      }
    }

    return leaves;
  }

  void lock_ref(TreeNode* node, bool increment) {
    if (node->is_root()) return;  // skip root node
    _assert(node->on_gpu(), "Cannot lock reference on an evicted node");
    if (increment)
      walk_to_root(node, [this](TreeNode* n) {
        if (n->ref_count == 0) {
          m_evictable_size -= n->length();
          m_protected_size += n->length();
        }
        n->ref_count++;
        resync_lru_candidacy(n);  // no-op unless n is a leaf (only leaves are ever candidates)
      });
    else
      walk_to_root(node, [this](TreeNode* n) {
        _assert(n->ref_count != 0, "Cannot decrement reference count = zero");
        n->ref_count--;
        if (n->ref_count == 0) {
          m_protected_size -= n->length();
          m_evictable_size += n->length();
        }
        resync_lru_candidacy(n);
      });
  }

  void lock_ref(NodeHandle node_ptr, bool increment) {
    return lock_ref(id2node(node_ptr), increment);
  }

  void lock(TreeNode* node) {
    return lock_ref(node, /*increment=*/true);
  }

  void unlock(TreeNode* node) {
    return lock_ref(node, /*increment=*/false);
  }

  std::size_t total_size() const {
    std::size_t size = 0;
    std::vector<const TreeNode*> stack = {&m_root};
    while (!stack.empty()) {
      auto* node = stack.back();
      stack.pop_back();
      size += node->length();
      for (const auto& [_, child] : *node)
        stack.push_back(child.get());
    }
    return size;
  }

  std::size_t evictable_size() const {
    return m_evictable_size;
  }

  std::size_t protected_size() const {
    return m_protected_size;
  }

  std::size_t align(std::size_t size) const {
    return (size / page_size) * page_size;  // align to page size
  }

  TreeNode* id2node(NodeHandle node_id) const {
    const auto iterator = m_node_map.find(node_id);
    _assert(iterator != m_node_map.end(), "Node not found in the map");
    return iterator->second;
  }

  // accessor used by match_infix
  // tree_v2_impl.h — replace node_of body:
  TreeNode* node_of(NodeHandle node_id) const {
    const auto it = m_node_map.find(node_id);
    return (it == m_node_map.end()) ? nullptr : it->second;
  }

  // ---- content-addressed infix index helpers --------------------------------
  // Hash one page_size-long block of token ids (content only, not path).
  static BlockHash hash_block(const token_slice& blk) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < blk.size(); ++i) {
      h ^= static_cast<std::uint64_t>(blk[i]);
      h *= 1099511628211ull;
    }
    return static_cast<BlockHash>(h);
  }

  
  void reset() {
    _assert(m_root.ref_count == 1, "Root node must be protected during reset");
    m_node_counter = 1;  // reset node counter
    m_root.root_reset();
    m_evictable_size = 0;
    m_protected_size = 0;
    m_node_map.clear();
    content_index.clear();                 // clear infix index too
    gram_count.clear();
    slot_owner.clear();
    lru_head = lru_tail = nullptr;         // all nodes destroyed by root_reset(); don't dangle
    m_node_map[m_root.node_id] = &m_root;  // re-add root to the map
  }

  void debug_print(std::ostream& os) const;

 private:
  // some auxiliary functions
  token_vec_t& get_key(token_slice tokens) {
    _assert(tokens.size() >= page_size, "Key should be at least page-sized");
    tokens = tokens.subspan(0, page_size);
    m_cached_vec.assign(tokens.begin(), tokens.end());
    return m_cached_vec;
  }

  // justify for _unsafe call: we need to read the key part of the tokens
  token_vec_t& get_key(TreeNode* node) {
    return get_key(node->_unsafe_tokens());
  }

  void add_child(TreeNode* parent, std::unique_ptr<TreeNode>&& child) {
    TreeNode* child_raw = child.get();
    parent->add_child(get_key(child.get()), std::move(child));
    // parent may have just gained its first child (leaf -> non-leaf); the
    // child is newly linked in and may itself qualify (typically true for
    // a freshly created leaf, unchanged for a re-parented subtree root).
    resync_lru_candidacy(parent);
    resync_lru_candidacy(child_raw);
  }

  void add_child(TreeNode* parent, std::unique_ptr<TreeNode>&& child, node_iterator_t it) {
    TreeNode* child_raw = child.get();
    parent->add_child(it, std::move(child));
    // This overload REPLACES an existing child-map entry (used by
    // split_node), so parent's child count is unchanged -- but resync is
    // idempotent and cheap, so no need to special-case it out.
    resync_lru_candidacy(parent);
    resync_lru_candidacy(child_raw);
  }

  TreeNode m_root;                                        // root node of the tree
  std::size_t m_evictable_size;                           // number of evictable tokens on GPU (lock ref = 0)
  std::size_t m_protected_size;                           // number of protected tokens on GPU (lock ref > 0)
  token_vec_t m_cached_vec;                               // cached vector of tokens for the current operation
  std::unordered_map<std::size_t, TreeNode*> m_node_map;  // map of node keys to nodes
  std::size_t m_node_counter;                             // counter for node IDs

 public:
  // content-addressed index: block content hash -> node id owning that block.
  // This is what makes infix (non-prefix) lookup possible.
  

  // some public constant configurations (without m_ prefix)
  const bool disabled;          // whether the cache is enabled, or just a temporary cache
  const bool use_hicache;       // whether to use the HiCache for this tree
  const std::size_t page_size;  // size of each page in the cache
  const std::size_t block_size; // infix block granularity (== page_size)
  const std::size_t threshold;  // threshold for write_through
  // documents shorter than this (in tokens) skip content_index registration
  // in the writing_through MISS path; 0 = always index (current behavior).
  const std::size_t min_index_block_run;
  // Ablation control (SGLANG_SPLICE_DISABLE_DAG_MERGE): make writing_through
  // behave like a standard radix-tree insert -- no insert-time merge edges and
  // no content-index-driven splitting, so the uncovered suffix becomes ONE
  // node. The content index is still populated, so a separate content-hash
  // lookup (walk_plan) can find it. Default false = today's behavior.
  bool plain_insert = false;
  std::int64_t insert_tag = 0;  // debug: tag given to nodes created by inserts
};

}  // namespace radix_tree_v2