target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/ssd_kv.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/ssd_kv_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ssd_kv_gather.cu"
  "${CMAKE_CURRENT_LIST_DIR}/ssd_kv_wide.cu"
)
