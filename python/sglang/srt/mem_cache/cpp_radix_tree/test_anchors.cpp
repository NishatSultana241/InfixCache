// test_anchors.cpp — g++ -std=c++20 -O2 test_anchors.cpp && ./a.out
#include "anchor_hash.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace radix_tree_v2;

int main() {
  // fake "passage" of 200 tokens
  std::vector<int32_t> passage(200);
  for (int i = 0; i < 200; ++i) passage[i] = (i * 7919 + 13) % 30000;

  // embed at offset 7 and offset 40 with different junk before/after
  std::vector<int32_t> a, b;
  for (int i = 0; i < 7;  ++i) a.push_back(100000 + i);
  a.insert(a.end(), passage.begin(), passage.end());
  for (int i = 0; i < 40; ++i) b.push_back(200000 + i);
  b.insert(b.end(), passage.begin(), passage.end());

  auto aa = find_anchors(a.data(), a.size());
  auto bb = find_anchors(b.data(), b.size());

  // collect anchors that fall fully inside the passage, passage-relative
  auto inside = [&](const std::vector<std::size_t>& v, std::size_t off) {
    std::vector<std::size_t> r;
    for (auto p : v)
      if (p >= off && p + AnchorCfg::W <= off + 200) // skip warmup edge
        r.push_back(p - off);
    return r;
  };
  auto ra = inside(aa, 7), rb = inside(bb, 40);
  assert(ra == rb && "anchors must be position-independent");
  printf("OK: %zu shared anchors, position-independent\n", ra.size());
}
