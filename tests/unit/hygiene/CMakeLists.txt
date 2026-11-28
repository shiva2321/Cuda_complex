set(_hygiene_public_headers
    "cplx/complex.hpp"
    "cplx/type.hpp"
    "cplx/arith.hpp"
    "cplx/parts.hpp"
    "cplx/classify.hpp"
    "cplx/expfam.hpp"
    "cplx/trig.hpp"
    "cplx/fast.hpp"
    "cplx/interop.hpp"
    "cplx/detail/config.hpp"
    "cplx/detail/fp_traits.hpp"
    "cplx/detail/backend.hpp"
)

set(_hygiene_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${_hygiene_gen_dir}")

set(_hygiene_no_half_macros
    __CUDA_NO_HALF_OPERATORS__
    __CUDA_NO_HALF_CONVERSIONS__
    __CUDA_NO_HALF2_OPERATORS__
    __CUDA_NO_BFLOAT16_CONVERSIONS__
)

set(_hygiene_no_half_sources "")
foreach(_hdr IN LISTS _hygiene_public_headers)
    string(MAKE_C_IDENTIFIER "${_hdr}" _hdr_id)

    # (a) Standalone header TU with __CUDA_NO_* macros defined
    set(_tu_no_half "${_hygiene_gen_dir}/no_half_${_hdr_id}.cu")
    file(WRITE "${_tu_no_half}" "#include <${_hdr}>\nvoid cplx_hygiene_no_half_${_hdr_id}() {}\n")
    list(APPEND _hygiene_no_half_sources "${_tu_no_half}")

    # (b) Windows: <windows.h> before header without NOMINMAX
    if(WIN32)
        set(_tu_win "${_hygiene_gen_dir}/win_nominmax_${_hdr_id}.cpp")
        file(WRITE "${_tu_win}" "#include <windows.h>\n#include <${_hdr}>\nvoid cplx_hygiene_win_${_hdr_id}() {}\n")
        add_library(hygiene_win_${_hdr_id} OBJECT "${_tu_win}")
        target_link_libraries(hygiene_win_${_hdr_id} PRIVATE cplx::cplx)
    endif()

    # (c) Compiling under C++17 (must fail with "requires C++20")
    set(_tu_cpp17 "${_hygiene_gen_dir}/cpp17_${_hdr_id}.cu")
    file(WRITE "${_tu_cpp17}" "#include <${_hdr}>\nvoid cplx_hygiene_cpp17_${_hdr_id}() {}\n")
    add_library(hygiene_cpp17_${_hdr_id} OBJECT EXCLUDE_FROM_ALL "${_tu_cpp17}")
    target_include_directories(hygiene_cpp17_${_hdr_id} PRIVATE "${PROJECT_SOURCE_DIR}/include")
    foreach(_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
        target_include_directories(hygiene_cpp17_${_hdr_id} PRIVATE "${_inc}")
    endforeach()
    if(EXISTS "${CUDAToolkit_INCLUDE_DIRS}/cccl")
        target_include_directories(hygiene_cpp17_${_hdr_id} PRIVATE "${CUDAToolkit_INCLUDE_DIRS}/cccl")
    endif()
    set_target_properties(hygiene_cpp17_${_hdr_id} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    if(MSVC)
        target_compile_options(hygiene_cpp17_${_hdr_id} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        )
    endif()

    add_test(
        NAME hygiene_cpp17_${_hdr_id}
        COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}" --target hygiene_cpp17_${_hdr_id}
    )
    set_tests_properties(hygiene_cpp17_${_hdr_id} PROPERTIES
        PASS_REGULAR_EXPRESSION "requires C\\+\\+20"
    )
endforeach()

add_library(hygiene_no_half_macros OBJECT ${_hygiene_no_half_sources})
target_link_libraries(hygiene_no_half_macros PRIVATE cplx::cplx cplx_flag_profile)
target_compile_definitions(hygiene_no_half_macros PRIVATE ${_hygiene_no_half_macros})

# Also test including <cplx/complex.hpp> BEFORE <cuda_fp16.h>
set(_tu_after_fp16 "${_hygiene_gen_dir}/fp16_after.cu")
file(WRITE "${_tu_after_fp16}"
    "#include <cplx/complex.hpp>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"
    "__device__ float cplx_fp16_after_check() { cplx::chalf h = cplx::complex_cast<__half>(cplx::cfloat{1.f, 2.f}); return __half2float(h.re); }\n"
)
add_library(hygiene_fp16_after OBJECT "${_tu_after_fp16}")
target_link_libraries(hygiene_fp16_after PRIVATE cplx::cplx cplx_flag_profile)
