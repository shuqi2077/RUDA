m.attr("dense_attention_api_version") = 1;
m.attr("dense_attention_window_api_version") = 1;
m.attr("attention_strides_api_version") = 1;
m.def("initialize_dense_attention",[](uintptr_t address) {
  TORCH_CHECK(allocate_native && address && !dense_attention_native,"invalid or repeated dense attention initialization");
  dense_attention_native=reinterpret_cast<DenseAttention>(address);
});
m.def("initialize_dense_attention_window",[](uintptr_t address) {
  TORCH_CHECK(allocate_native && address && !dense_attention_window_native,"invalid or repeated windowed dense attention initialization");
  dense_attention_window_native=reinterpret_cast<DenseAttentionWindow>(address);
});
m.def("dense_attention",dense_attention_call);
m.def("dense_attention_inference",dense_attention_inference,
  pybind11::arg("q"),pybind11::arg("k"),pybind11::arg("v"),pybind11::arg("mask"),
  pybind11::arg("score_shape"),pybind11::arg("mask_kind"),pybind11::arg("causal"),
  pybind11::arg("scale"),pybind11::arg("window_size")=0);
m.attr("indexed_dense_attention_api_version") = 1;
m.def("initialize_indexed_dense_attention",[](uintptr_t address) {
  TORCH_CHECK(allocate_native && address && !indexed_dense_attention_native,"invalid or repeated indexed dense attention initialization");
  indexed_dense_attention_native=reinterpret_cast<IndexedDenseAttention>(address);
});
m.def("indexed_dense_attention",indexed_dense_attention_call);
m.attr("attention_dropout_api_version") = 1;
m.def("initialize_attention_dropout",[](uintptr_t address) {
  TORCH_CHECK(allocate_native && address && !attention_dropout_native,"invalid or repeated attention dropout initialization");
  attention_dropout_native=reinterpret_cast<AttentionDropout>(address);
});
m.def("attention_dropout",attention_dropout_call);
