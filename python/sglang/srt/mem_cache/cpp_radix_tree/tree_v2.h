#pragma once
#include <ATen/core/TensorBody.h>
#include <c10/core/Device.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include "common.h"

namespace radix_tree_v2 {

/// One reusable infix block found by match_infix.
/// The scheduler gathers these (possibly non-contiguous) KV slots into the
/// request's token map, applies a RoPE position shift for the new offset,
/// and hands them to HKVD selective recompute before they are trusted.
struct InfixMatch {
  NodeHandle  node;            // graph node holding this block's KV
  std::size_t query_offset;    // position of this block in the incoming request

  std::size_t insert_offset;   // absolute offset where this block's KV was first cached (for RoPE delta)
  
  std::size_t length;          // tokens in the block
  at::Tensor  device_indices;  // KV cache slot indices for this block

};
struct DagSegment {
  std::size_t query_offset;
  std::size_t insert_offset;
  std::size_t length;
  NodeHandle  node;
};
class TreeNode;
struct RadixTree {
 public:
  RadixTree(bool disabled, std::optional<std::size_t> host_size, std::size_t page_size, std::size_t threshold,
            std::size_t min_index_block_run = 0);
  ~RadixTree();

  // Trees should not be copied or moved, as they manage their own memory and state.
  RadixTree(const RadixTree&) = delete;
  RadixTree(RadixTree&&) = delete;
  RadixTree& operator=(const RadixTree&) = delete;
  RadixTree& operator=(RadixTree&&) = delete;

  /// @return (device indices that are matched, host indices length, device node, host node)
  /// @param skip_dag_hop ablation control (SGLANG_SPLICE_DISABLE_DAG_MERGE):
  ///   when true, the walk never takes a dag merge-edge hop, i.e. behaves
  ///   like a plain radix tree with no merge edges. Default false preserves
  ///   today's behavior exactly.
  std::tuple<std::vector<at::Tensor>, std::size_t, NodeHandle, NodeHandle, std::vector<DagSegment>>
  match_prefix(const token_vec_t& key, bool skip_dag_hop = false);

  /// @brief Content-addressed multi-root infix lookup.
  /// Unlike match_prefix (one contiguous walk from root), this probes EACH
  /// page-aligned block by its content hash, so a shared block is reusable
  /// wherever it appears — regardless of the preceding prefix.
  /// @return (reusable infix blocks, total tokens served from cache)
  std::tuple<std::vector<InfixMatch>, std::size_t> match_infix(const token_vec_t& key);
  std::size_t match_infix_count(const token_vec_t& key);
  /// @return Device indices that need to be evicted (on python side).
  std::vector<at::Tensor> evict(std::size_t num_tokens);
  /// @brief (Un-)Lock a node.
  void lock_ref(NodeHandle node_id, bool increment /* increment or decrement */);
  /// @brief Update new key-value pair and try to perform write-through.
  std::tuple<std::vector<std::tuple<IOTicket, at::Tensor, at::Tensor>>, std::size_t>
  writing_through(const token_vec_t& key, at::Tensor value);
  /// @brief Load to device from host within a range of nodes.
  std::tuple<IOTicket, std::vector<at::Tensor>> loading_onboard(NodeHandle host_id, at::Tensor indices);
  /// @brief Commit a transaction of write-through.
  void commit_writing_through(IOTicket ticket, bool success);
  /// @brief Commit a transaction of load onboard.
  void commit_loading_onboard(IOTicket ticket, bool success);
  std::vector<int> node_tokens(NodeHandle id);
  /// @brief Ancestor-path tokens for a node: the concatenation of every
  /// ancestor's own tokens from its immediate parent up toward the root
  /// (NOT including the node's own tokens), in root-to-node (chronological
  /// prefix) order. A node hanging directly off root returns [] (root's own
  /// tokens are always empty). Capped at max_tokens, keeping the tokens
  /// closest to the node (same truncation direction as divergence.py's
  /// MAX_COMPARE_TOKENS) so a deep or fragmented chain stays cheap.
  std::vector<int> ancestor_tokens(NodeHandle id, std::size_t max_tokens = 8192);
  at::Tensor ancestor_device_indices(NodeHandle id, std::size_t max_tokens = 64);
  at::Tensor node_device_indices(NodeHandle id);
  //   // returns per-segment tuples:
  //   // (kind:int, query_offset, length, node_id, node_offset)
  //   // skip_dag_hop: see match_prefix's own doc above.
  std::vector<std::tuple<int, std::size_t, std::size_t, NodeHandle, std::size_t>>
  walk_plan(const std::vector<token_t>& tokens, std::size_t min_reuse_len,
            bool skip_dag_hop = false);
  std::size_t node_insert_offset(NodeHandle id);
  void set_insert_tag(std::int64_t tag);
  std::int64_t node_tag(NodeHandle id);
  /// @brief SGLANG_DAG_GRAM_INDEX: (shared prefix, private head, private
  /// tail) of a request's tokens against the cached text; see tree_v2.cpp.
  std::tuple<std::size_t, std::size_t, std::size_t>
  qpos_heads(const token_vec_t& key, std::size_t tail_skip = 48);
  void unindex_blocks(TreeNode* node);
  /// @brief Standard-radix-tree insert (no merge edges / no index-driven node splitting).
  void set_plain_insert(bool on);
  /// @brief SGLANG_DAG_SAFE_INSERT: make the next inserts stop at a slot
  /// another node owns (an unfinished request keeps its own slots).
  void set_insert_stop_at_owned(bool on);
  /// @brief SGLANG_DAG_SAFE_INSERT: key ranges [begin, end) of the last
  /// writing_through whose slots the tree did not adopt (still the caller's).
  std::vector<std::pair<std::size_t, std::size_t>> last_insert_unadopted();
  /// @brief SGLANG_DAG_SAFE_INSERT: which of these KV slots a tree node owns
  /// (bool mask, same length). Debug aid for catching frees of tree-owned KV.
  at::Tensor owned_slot_mask(at::Tensor slots) const;
  /// @brief SGLANG_DAG_SAFE_INSERT: the node owning this KV slot and the
  /// slot's offset in it, or (0, 0) when no node owns it.
  std::pair<NodeHandle, std::size_t> slot_owner_of(std::int64_t slot) const;
  void sever_dag_links(TreeNode* node);
  //
  /// @brief Clear and reset the tree.
  void reset();

  /// @return How many size are still evictable (on device + not locked).
  std::size_t evictable_size() const;
  /// @return How many size are protected (locked).
  std::size_t protected_size() const;
  /// @return How many size are used on device.
  std::size_t total_size() const;

  /// @brief Print debug information of the tree.
  void debug_print() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

}  // namespace radix_tree_v2