#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace radix_tree_v2 {

// Content-defined anchor positions over a token sequence.
// Deterministic on token CONTENT only (position-independent):
// identical passages -> identical anchors, regardless of offset.
struct AnchorCfg {
  static constexpr std::size_t W        = 16;  // window = block size
  static constexpr std::uint64_t MASK   = 15;  // (h & MASK)==0 -> avg spacing 16
  static constexpr std::size_t MIN_GAP  = 8;   // min distance between anchors
  static constexpr std::size_t MAX_GAP  = 32;  // force an anchor at least this often
  static constexpr std::uint64_t MULT   = 0x9E3779B97F4A7C15ULL; // odd constant
};

// Returns anchor start offsets in [0, n - W], sorted ascending.
// Offset 0 is ALWAYS an anchor (preserves offset==0 legacy guards).
inline std::vector<std::size_t> find_anchors(const std::int32_t* toks, std::size_t n) {
  using C = AnchorCfg;
  std::vector<std::size_t> out;
  if (n < C::W) return out;

  // Precompute MULT^(W-1) for O(1) rolling removal of the outgoing token.
  std::uint64_t mult_w1 = 1;
  for (std::size_t i = 0; i + 1 < C::W; ++i) mult_w1 *= C::MULT;

  // Initial window hash: h = t0*M^(W-1) + t1*M^(W-2) + ... + t(W-1)
  std::uint64_t h = 0;
  for (std::size_t i = 0; i < C::W; ++i)
    h = h * C::MULT + static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[i]));

  out.push_back(0);                 // rule: offset 0 always anchors
  for (std::size_t pos = 1; pos + C::W <= n; ++pos) {
    h -= static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[pos - 1])) * mult_w1;
    h  = h * C::MULT + static_cast<std::uint64_t>(static_cast<std::uint32_t>(toks[pos + C::W - 1]));
    // finalize: mix high bits down before masking (murmur-style)
    std::uint64_t fh = h;
    fh ^= fh >> 33; fh *= 0xFF51AFD7ED558CCDULL; fh ^= fh >> 33;
    if ((fh & C::MASK) == 0)        // stateless: content-only decision
      out.push_back(pos);
  }
  return out;
}

} // namespace radix_tree_v2
