#pragma once
#include <ATen/core/TensorBody.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <map>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "common.h"

namespace radix_tree_v2 {

struct ParentEdge {
    NodeHandle  parent_id;
    std::size_t insert_offset;   // this node's position along THAT parent's path
  };

// Hash for the (parent_id, insert_offset) dedup key mirrored alongside
// extra_parents. unordered_set always verifies full equality on a hash
// collision, so a collision here can never cause a false "already have this
// edge" -- it only affects bucket placement, not correctness.
struct ParentEdgeKeyHash {
  std::size_t operator()(const std::pair<NodeHandle, std::size_t>& p) const {
    const std::size_t h1 = std::hash<NodeHandle>{}(p.first);
    const std::size_t h2 = std::hash<std::size_t>{}(p.second);
    return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
  }
};

struct std_vector_hash {
  // see https://stackoverflow.com/questions/20511347/a-good-hash-function-for-a-vector
  std::size_t operator()(const token_vec_t& vec) const {
    std::size_t hash = 0;
    for (const auto& token : vec) {
      hash ^= token + 0x9e3779b9 + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};

struct TreeNode {
 public:
  using childern_map_t = std::unordered_map<token_vec_t, std::unique_ptr<TreeNode>, std_vector_hash>;
  using iterator_t = typename childern_map_t::iterator;
  using const_iterator_t = typename childern_map_t::const_iterator;
  using timestamp_t = std::chrono::steady_clock::time_point;

  TreeNode(std::size_t node_id_)
      : ref_count(0),
        hit_count(0),
        m_io_locked(std::nullopt),
        m_io_status(IOStatus::None),
        m_io_ticket(),
        m_tokens(),
        m_device_indices(),
        m_host_indices(),
        m_parent(),
        m_children(),
        m_last_access_time(std::chrono::steady_clock::now()),
        //node_id(node_id_) {}
        node_id(node_id_),
        insert_offset(0) {}
  
  // ── tree_v2_node.h : add inside TreeNode (public section) ──────────────
  // Non-owning DAG children: merged nodes reachable from this parent along
  // an extra edge. Keyed like m_children (full block token vec) so a walk
  // can consult both maps symmetrically. Ownership stays with the node's
  // primary trie parent; lifetime safety comes from dag_evictable().
  // Was std::map (O(log k) per hop); this is looked up on every DAG hop
  // (tree_walk_dag), so an unordered_map with the same hasher m_children
  // already uses is a strict win -- find/emplace/erase/full-iteration are
  // the only operations used on it, none order-dependent.
  // A multimap since 2026-10-22: the key is one page (one token at page size
  // 1), so different merged nodes often share it (every LongBench passage
  // starts with "Title"); a plain map kept only the first edge and later
  // requests hopped into another passage. Lookups pick the longest match
  // (Impl::best_dag_child).
  std::unordered_multimap<token_vec_t, NodeHandle, std_vector_hash> dag_children;
  // DAG lookup-merge collision guard: does this node's content START with blk?
  bool tokens_prefix_equal(const token_vec_t& blk) const {
    if (m_tokens.size() < blk.size()) return false;
    for (std::size_t i = 0; i < blk.size(); ++i)
      if (m_tokens[i] != blk[i]) return false;
    return true;
  }
  bool tokens_equal_at(std::size_t offset, token_slice blk) const {
    if (offset + blk.size() > m_tokens.size()) return false;
    return std::memcmp(m_tokens.data() + offset, blk.data(),
                      blk.size() * sizeof(m_tokens[0])) == 0;
  }
  void add_dag_child(const token_vec_t& v, NodeHandle child_id) {
    const auto [b, e] = dag_children.equal_range(v);
    for (auto it = b; it != e; ++it)
      if (it->second == child_id) return;  // idempotent per (key, child)
    dag_children.emplace(v, child_id);
  }      
  //===============FABLE==========================
  // ── DAG extension (step 1: fields only, no behavior change) ──
  

  // inside TreeNode:
  std::vector<ParentEdge> extra_parents;   // beyond the primary trie parent, insertion order

  // O(1) mirror of extra_parents' (parent_id, insert_offset) pairs, kept in
  // sync by add_parent_edge/remove_parent_edge/clear_parent_edges below.
  // Before this, every lazy-merge (tree_v2_impl.h) and every insert-path
  // merge (tree_v2.cpp writing_through) did a linear std::any_of scan over
  // extra_parents just to check for a duplicate edge -- for a donor node
  // shared across many distinct request paths (the common case in RAG
  // workloads: the same document reused from many different prompt
  // prefixes), that scan grows with the number of splices that have ever
  // merged into this node, making total work across n requests ~O(n^2).
  std::unordered_set<std::pair<NodeHandle, std::size_t>, ParentEdgeKeyHash>
      extra_parent_keys;

  bool has_parent_edge(NodeHandle parent_id, std::size_t insert_offset) const {
    return extra_parent_keys.count({parent_id, insert_offset}) != 0;
  }

  // Idempotent: returns false (no-op) if this exact edge already exists.
  bool add_parent_edge(const ParentEdge& edge) {
    if (!extra_parent_keys.insert({edge.parent_id, edge.insert_offset}).second)
      return false;
    extra_parents.push_back(edge);
    return true;
  }

  // Drop every edge from a given parent (used by sever_dag_links).
  void remove_parent_edges_from(NodeHandle parent_id) {
    extra_parents.erase(
        std::remove_if(extra_parents.begin(), extra_parents.end(),
                        [&](const ParentEdge& e) {
                          if (e.parent_id != parent_id) return false;
                          extra_parent_keys.erase({e.parent_id, e.insert_offset});
                          return true;
                        }),
        extra_parents.end());
  }

  void clear_parent_edges() {
    extra_parents.clear();
    extra_parent_keys.clear();
  }

  // Every content_index (BlockHash -> BlockRef{node_id, offset}) key that
  // currently points at THIS node, regardless of which of content_index's
  // two writers (anchor-based index_blocks, or writing_through's fixed
  // block-aligned MISS-path loop) added it. Lets eviction remove exactly
  // this node's entries in O(entries owned by this node) instead of
  // scanning the whole map -- see RadixTree::unindex_blocks.
  std::vector<std::uint64_t> content_index_keys;
  // SGLANG_DAG_MULTI_COPY: the content_all keys this node added (every copy
  // of a block is indexed there, see Impl::index_copy), dropped on eviction.
  std::vector<std::uint64_t> content_all_keys;
  // SGLANG_DAG_GRAM_INDEX: the gram_count keys this node added (see
  // Impl::add_grams), dropped again when the node leaves the tree.
  std::vector<std::uint64_t> gram_keys;

  // Intrusive doubly-linked eviction-candidate list membership, maintained
  // by Impl (lru_link_front/lru_link_back/lru_unlink/resync_lru_candidacy/
  // touch_lru in tree_v2_impl.h). A node is linked here iff it currently
  // qualifies as an eviction candidate (is_leaf() && ref_count == 0) --
  // this is what lets evict() walk straight to candidates in O(1) each,
  // instead of re-deriving the whole candidate set via a full tree walk
  // (collect_leaves_device()) on every single call.
  TreeNode* lru_prev = nullptr;
  TreeNode* lru_next = nullptr;
  bool in_lru = false;

  // helper: structural ref = trie parent (implicit) + extra edges
  std::size_t structural_refs() const { return 1 + extra_parents.size(); }

  // new eviction rule (used in step 2, harmless now):
  bool dag_evictable() const {
    return ref_count == 0 && extra_parents.empty();
  }
  //===============FABLE==========================  
  void access(timestamp_t time = std::chrono::steady_clock::now()) {
    m_last_access_time = time;
  }

  bool is_root() const {
    return m_parent == nullptr;
  }

  timestamp_t time() const {
    return m_last_access_time;
  }

  bool on_gpu() const {
    return m_device_indices.defined();
  }

  bool on_cpu() const {
    return m_host_indices.defined();
  }

  bool on_gpu_only() const {
    return on_gpu() && !on_cpu();
  }

  bool on_cpu_only() const {
    return !on_gpu() && on_cpu();
  }

  bool on_both() const {
    return on_gpu() && on_cpu();
  }

  std::size_t length() const {
    return m_tokens.size();
  }

  const token_vec_t& tokens() const {
    return m_tokens;
  }

  bool is_leaf() const {
    return m_children.empty();
  }

  bool is_leaf_device() const {
    for (const auto& [_, child] : m_children)
      if (child->on_gpu()) return false;  // at least one child is on the device
    return true;
  }

  void add_child(const token_vec_t& v, std::unique_ptr<TreeNode>&& child) {
    child->m_parent = this;
    m_children[v] = std::move(child);
  }

  void add_child(iterator_t it, std::unique_ptr<TreeNode>&& child) {
    child->m_parent = this;
    it->second = std::move(child);
  }

  void erase_child(const token_vec_t& v) {
    _assert(m_children.erase(v) > 0, "Child node not found");
  }

  iterator_t find_child(const token_vec_t& v) {
    return m_children.find(v);
  }

  iterator_t begin() {
    return m_children.begin();
  }

  iterator_t end() {
    return m_children.end();
  }

  const_iterator_t begin() const {
    return m_children.begin();
  }

  const_iterator_t end() const {
    return m_children.end();
  }

  TreeNode* parent() {
    return m_parent;
  }

  // set up all data structures except for parent-child relationship
  friend void split_prefix(TreeNode* new_node, TreeNode* old_node, std::size_t prefix_length) {
    auto tokens = std::move(old_node->m_tokens);
    _assert(0 < prefix_length && prefix_length < tokens.size(), "Invalid prefix size for split");

    // set up tokens
    old_node->m_tokens = token_vec_t(tokens.begin() + prefix_length, tokens.end());
    new_node->m_tokens = std::move(tokens);
    new_node->m_tokens.resize(prefix_length);

    // set up values
    const int64_t new_size = new_node->length();
    const int64_t old_size = old_node->length();
    if (old_node->m_device_indices.defined()) {
      auto new_indices = old_node->m_device_indices.split_with_sizes({new_size, old_size});
      new_node->m_device_indices = std::move(new_indices[0]);
      old_node->m_device_indices = std::move(new_indices[1]);
    }
    if (old_node->m_host_indices.defined()) {
      auto new_indices = old_node->m_host_indices.split_with_sizes({new_size, old_size});
      new_node->m_host_indices = std::move(new_indices[0]);
      old_node->m_host_indices = std::move(new_indices[1]);
    }

    // set up ref counts and hit counts
    new_node->ref_count = old_node->ref_count;
    new_node->hit_count = old_node->hit_count;

    // If the old node (child) was locked for IO, the new node (parent) does not need
    // to be locked, since it is naturally protected by the child node's lock.
    if (old_node->m_io_locked.has_value()) {
      new_node->m_io_locked = false;
      new_node->m_io_status = old_node->m_io_status;
      new_node->m_io_ticket = old_node->m_io_ticket;
    }
  }

  /// @return The first index in `m_tokens` that differs from `key`.
  std::size_t diff_key(token_slice key, std::size_t offset) const {
    const auto a = token_slice{key}.subspan(offset);
    const auto b = token_slice{m_tokens}.subspan(offset);
    const auto [it_a, it_b] = std::ranges::mismatch(a, b);
    return it_a - a.begin();  // return the index of the first differing token
  }

  at::Tensor device_indices() const {
    return m_device_indices;
  }
  at::Tensor host_indices() const {
    return m_host_indices;
  }

  // visiting tokens are always unsafe (use `diff_key` instead)
  token_vec_t& _unsafe_tokens() {
    return m_tokens;
  }
  at::Tensor& _unsafe_device_indices() {
    return m_device_indices;
  }
  at::Tensor& _unsafe_host_indices() {
    return m_host_indices;
  }

  bool is_io_free() const {
    return m_io_status == IOStatus::None;
  }

  bool is_io_device_to_host() const {
    return m_io_status == IOStatus::DeviceToHost;
  }

  bool is_io_host_to_device() const {
    return m_io_status == IOStatus::HostToDevice;
  }

  void root_reset() {
    _assert(is_root(), "Only root node can call root_reset");
    _assert(
        m_io_status == IOStatus::None && m_io_locked == std::nullopt,
        "IO operation in progress, cannot reset root node");
    _assert(this->m_tokens.empty(), "Root node tokens should be empty on reset");
    _assert(
        !this->m_device_indices.defined() && !this->m_host_indices.defined(),
        "Root node indices should be always be empty and never assigned");
    m_children.clear();
    this->access();
  }

 public:
  std::size_t ref_count;
  std::size_t hit_count;

 private:
  enum class IOStatus : std::uint8_t {
    None,
    HostToDevice,
    DeviceToHost,
  };

  std::optional<bool> m_io_locked;  // whether the node is locked in IO operation
  IOStatus m_io_status;
  IOTicket m_io_ticket;

  token_vec_t m_tokens;
  at::Tensor m_device_indices;  // indices of device value
  at::Tensor m_host_indices;    // indices of host value
  TreeNode* m_parent;
  childern_map_t m_children;
  timestamp_t m_last_access_time;

 public:
  const std::size_t node_id;  // unique ID for the node
  std::size_t insert_offset;  // absolute token offset where this node's content was first inserted
  std::int64_t tag = 0;       // debug: who inserted this node (RadixTree::set_insert_tag)
};

template <typename F>
inline TreeNode* walk_to_root(TreeNode* t, const F& f) {
  // Bounded hop count: m_parent is set once at node creation (add_child) and
  // is never reassigned afterward (DAG merge edges live in the separate
  // dag_children/extra_parents overlay, untouched here), so a real trie can
  // never form a cycle through m_parent. If this loop ever exceeds a sane
  // depth, the parent chain has been corrupted (e.g. a dangling TreeNode*
  // left over from a use-after-free/eviction race) -- fail loudly instead of
  // spinning forever holding the GIL, which previously hung the whole
  // scheduler with no traceback (see SPLICE-UNLOCK livelock investigation).
  constexpr std::size_t kMaxHops = 1 << 20;
  std::size_t hops = 0;
  while (!t->is_root()) {
    f(t);
    t = t->parent();
    _assert(++hops <= kMaxHops,
            "walk_to_root: exceeded max hops -- corrupted/cyclic parent chain");
  }
  return t;  // return the root node
}

}  // namespace radix_tree_v2
