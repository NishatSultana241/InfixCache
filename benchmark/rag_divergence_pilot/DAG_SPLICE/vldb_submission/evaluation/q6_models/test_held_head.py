"""_materialize_reuse_span(borrow=True): a head the request already holds is
copied into own slots, the rest stays borrowed; no held head -> pure borrow."""
import os, sys, types, torch
os.environ.update(SGLANG_DAG_INPLACE_SHARE="1", SGLANG_SPLICE_GAP_INPLACE="1")
sys.path.insert(0, "/workspace/InfixCache/python")
from sglang.srt.mem_cache import dag_splice as ds

class KV:
    layer_num = 2
    def __init__(s): s.k = [torch.randn(100, 4) for _ in range(2)]; s.v = [torch.randn(100, 4) for _ in range(2)]
    def get_key_buffer(s, l): return s.k[l]
    def get_value_buffer(s, l): return s.v[l]
class Pool:
    page_size = 1
    def __init__(s): s.next = 90
    def available_size(s): return 1000
    def alloc(s, n): a = s.next; s.next += n; return torch.arange(a, a + n)
class Tree:
    def node_device_indices(s, nid): return torch.arange(10, 30)
    def lock_ref(s, nid, on): pass
    def evictable_size(s): return 0
kv, pool, tree = KV(), Pool(), Tree()
ok = True
# request already holds slots 10, 11 (node offset 0, 1) in its prefix
req = types.SimpleNamespace(prefix_indices=torch.tensor([1, 2, 10, 11]))
out = ds._materialize_reuse_span(req, tree, pool, kv, 1, 0, 8, 50, 0, borrow=True)
exp_tail = list(range(12, 18))
ok &= out[2:].tolist() == exp_tail and out[:2].tolist() == [90, 91]
ok &= all(torch.equal(kv.k[l][90], kv.k[l][10]) and torch.equal(kv.v[l][91], kv.v[l][11]) for l in range(2))
print("held head copied, rest borrowed:", out.tolist())
req2 = types.SimpleNamespace(prefix_indices=torch.tensor([1, 2, 3]))
out2 = ds._materialize_reuse_span(req2, tree, pool, kv, 1, 4, 6, 50, 0, borrow=True)
ok &= out2.tolist() == list(range(14, 20))
print("nothing held, pure borrow:", out2.tolist())
req3 = types.SimpleNamespace(prefix_indices=torch.arange(10, 30))
out3 = ds._materialize_reuse_span(req3, tree, pool, kv, 1, 0, 5, 50, 0, borrow=True)
ok &= len(out3) == 5 and all(x >= 90 for x in out3.tolist())
print("all held, all copied:", out3.tolist())
print("PASS" if ok else "FAIL")
