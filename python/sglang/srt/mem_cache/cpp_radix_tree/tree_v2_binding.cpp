#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <cstddef>
#include <optional>

#include "tree_v2.h"

PYBIND11_MODULE(radix_tree_cpp, m) {
  using namespace radix_tree_v2;
  namespace py = pybind11;

  // Expose InfixMatch so match_infix's return value can convert to Python.
  py::class_<InfixMatch>(m, "InfixMatch")
      .def_readonly("node", &InfixMatch::node)
      .def_readonly("query_offset", &InfixMatch::query_offset)
      .def_readonly("insert_offset", &InfixMatch::insert_offset)
      .def_readonly("length", &InfixMatch::length)
      .def_readonly("device_indices", &InfixMatch::device_indices);
      
  py::class_<DagSegment>(m, "DagSegment")
    .def_readonly("query_offset",  &DagSegment::query_offset)
    .def_readonly("insert_offset", &DagSegment::insert_offset)
    .def_readonly("length",        &DagSegment::length)
    .def_readonly("node",          &DagSegment::node);    

  py::class_<RadixTree>(m, "RadixTree")
      .def(
          py::init<bool, std::optional<std::size_t>, std::size_t, std::size_t, std::size_t>(),
          py::arg("disabled"),
          py::arg("host_size"),
          py::arg("page_size"),
          py::arg("write_through_threshold"),
          py::arg("min_index_block_run") = 0)
      .def("match_prefix", &RadixTree::match_prefix,
        py::arg("key"), py::arg("skip_dag_hop") = false)
      .def("walk_plan", &RadixTree::walk_plan,
        py::arg("tokens"), py::arg("min_reuse_len") = 64,
        py::arg("skip_dag_hop") = false)
      // if no for_each_node exists, iterate m_node_map values instead  
      .def("node_insert_offset", &RadixTree::node_insert_offset)
      .def("set_insert_tag", &RadixTree::set_insert_tag)
      .def("node_tag", &RadixTree::node_tag)
      .def("qpos_heads", &RadixTree::qpos_heads,
           py::arg("key"), py::arg("tail_skip") = 48)
      .def("node_tokens", &RadixTree::node_tokens)
      .def("ancestor_tokens", &RadixTree::ancestor_tokens,
        py::arg("id"), py::arg("max_tokens") = 8192)
      .def("ancestor_device_indices", &RadixTree::ancestor_device_indices,
        py::arg("id"), py::arg("max_tokens") = 64)
      .def("node_device_indices", &RadixTree::node_device_indices)
      .def("set_plain_insert", &RadixTree::set_plain_insert)
      .def("set_insert_stop_at_owned", &RadixTree::set_insert_stop_at_owned)
      .def("last_insert_unadopted", &RadixTree::last_insert_unadopted)
      .def("owned_slot_mask", &RadixTree::owned_slot_mask)
      .def("slot_owner_of", &RadixTree::slot_owner_of)
      .def("match_infix", &RadixTree::match_infix)
      .def("match_infix_count", &RadixTree::match_infix_count)
      .def("evict", &RadixTree::evict)
      .def("lock_ref", &RadixTree::lock_ref)
      .def("evictable_size", &RadixTree::evictable_size)
      .def("protected_size", &RadixTree::protected_size)
      .def("total_size", &RadixTree::total_size)
      .def("writing_through", &RadixTree::writing_through)
      .def("loading_onboard", &RadixTree::loading_onboard)
      .def("commit_writing_through", &RadixTree::commit_writing_through)
      .def("commit_loading_onboard", &RadixTree::commit_loading_onboard)
      .def("reset", &RadixTree::reset)
      .def("debug_print", &RadixTree::debug_print);
}