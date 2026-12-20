target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/ssd_kv.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ssd_kv_kernels.cu"
)
