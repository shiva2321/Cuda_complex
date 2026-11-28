add_executable(bench_ops bench_ops.cu)
target_link_libraries(bench_ops PRIVATE cplx::cplx cplx_flag_profile)
target_compile_options(bench_ops PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
)

add_executable(ptxas_probe ptxas_probe.cu)
target_link_libraries(ptxas_probe PRIVATE cplx::cplx cplx_flag_profile)
target_compile_options(ptxas_probe PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xptxas=-v>
)
