cmake_minimum_required(VERSION 3.28...4.4)

set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CPLX_ARCHS "portable" CACHE STRING "CUDA architectures: 'portable' (multi-arch fatbin + PTX), 'native', or semicolon list (e.g. 86 or 75;80;86;89;90;100;120)")
set(CPLX_FLAG_CONFIG "default" CACHE STRING "Compiler flag profile: default, nofma, ftz, fastmath")
set_property(CACHE CPLX_FLAG_CONFIG PROPERTY STRINGS default nofma ftz fastmath)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CPLX_ARCHS STREQUAL "portable")
        # Intersect portable SM list with architectures supported by installed nvcc + highest virtual PTX.
        find_program(_cplx_nvcc_probe nvcc HINTS "$ENV{CUDA_PATH}/bin" "/usr/local/cuda/bin")
        set(_cplx_desired 75 80 86 89 90 100 120)
        set(_cplx_resolved "")
        set(_cplx_highest "")
        if(_cplx_nvcc_probe)
            execute_process(
                COMMAND "${_cplx_nvcc_probe}" --list-gpu-arch
                OUTPUT_VARIABLE _cplx_nvcc_archs
                ERROR_QUIET
                RESULT_VARIABLE _cplx_probe_rc
            )
            if(_cplx_probe_rc EQUAL 0)
                foreach(_sm IN LISTS _cplx_desired)
                    string(FIND "${_cplx_nvcc_archs}" "compute_${_sm}" _found)
                    if(NOT _found EQUAL -1)
                        list(APPEND _cplx_resolved "${_sm}-real")
                        set(_cplx_highest "${_sm}")
                    endif()
                endforeach()
            endif()
        endif()
        if(_cplx_resolved AND _cplx_highest)
            list(APPEND _cplx_resolved "${_cplx_highest}-virtual")
            set(CMAKE_CUDA_ARCHITECTURES "${_cplx_resolved}")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90-real;90-virtual")
        endif()
    else()
        set(CMAKE_CUDA_ARCHITECTURES "${CPLX_ARCHS}")
    endif()
endif()

project(CudaComplex VERSION 0.5.0 LANGUAGES CXX CUDA)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(CUDAToolkit REQUIRED)

set(_cplx_cuda_flag_options "")
if(CPLX_FLAG_CONFIG STREQUAL "default")
    # Default IEEE-754 / FMA enabled / FTZ off
elseif(CPLX_FLAG_CONFIG STREQUAL "nofma")
    list(APPEND _cplx_cuda_flag_options "--fmad=false")
elseif(CPLX_FLAG_CONFIG STREQUAL "ftz")
    list(APPEND _cplx_cuda_flag_options "--ftz=true")
elseif(CPLX_FLAG_CONFIG STREQUAL "fastmath")
    list(APPEND _cplx_cuda_flag_options "--use_fast_math")
else()
    message(FATAL_ERROR "Unsupported CPLX_FLAG_CONFIG='${CPLX_FLAG_CONFIG}'. Expected one of: default, nofma, ftz, fastmath.")
endif()

add_library(cplx INTERFACE)
add_library(cplx::cplx ALIAS cplx)

target_include_directories(cplx INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
foreach(_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
    target_include_directories(cplx INTERFACE $<BUILD_INTERFACE:${_inc}>)
endforeach()
if(EXISTS "${CUDAToolkit_INCLUDE_DIRS}/cccl")
    target_include_directories(cplx INTERFACE
        $<BUILD_INTERFACE:${CUDAToolkit_INCLUDE_DIRS}/cccl>
    )
endif()

target_compile_features(cplx INTERFACE cxx_std_20 cuda_std_20)
target_compile_options(cplx INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/Zc:__cplusplus>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/Zc:preprocessor>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:__cplusplus>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>
)

add_library(cplx_flag_profile INTERFACE)
if(_cplx_cuda_flag_options)
    target_compile_options(cplx_flag_profile INTERFACE
        $<$<COMPILE_LANGUAGE:CUDA>:${_cplx_cuda_flag_options}>
    )
endif()

option(CPLX_BUILD_BENCH "Build micro-benchmarks" OFF)
option(CPLX_BUILD_OPS "Build compiled cplx_ops CUDA shared library" ON)

if(CPLX_BUILD_OPS)
    add_library(cplx_ops SHARED
        src/ops_pointwise.cu
        src/ops_norm_scan.cu
        src/ops_wave_vsa_geom.cu
        src/ops_cvnn.cu
        src/ops_domains_ext.cu
    )
    add_library(cplx::ops ALIAS cplx_ops)
    set_target_properties(cplx_ops PROPERTIES EXPORT_NAME ops)
    target_link_libraries(cplx_ops PRIVATE cplx::cplx cplx_flag_profile)
    target_compile_definitions(cplx_ops
        PRIVATE CPLX_OPS_EXPORTS
        INTERFACE CPLX_OPS_SHARED
    )
    target_compile_options(cplx_ops PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/MD>
    )
    if(WIN32 AND TARGET CUDA::cudart_static)
        set_target_properties(cplx_ops PROPERTIES CUDA_RUNTIME_LIBRARY Static)
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
if(CPLX_BUILD_BENCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

# CMake package install rules: enables find_package(cplx CONFIG REQUIRED)
option(CPLX_INSTALL "Generate CMake install target for cplx::cplx and cplx::ops" ON)
if(CPLX_INSTALL)
    set(_cplx_install_targets cplx cplx_flag_profile)
    if(CPLX_BUILD_OPS)
        list(APPEND _cplx_install_targets cplx_ops)
    endif()
    install(TARGETS ${_cplx_install_targets}
        EXPORT cplxTargets
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(DIRECTORY include/cplx
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(EXPORT cplxTargets
        FILE cplxTargets.cmake
        NAMESPACE cplx::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cplx
    )
    configure_package_config_file(
        cmake/cplxConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/cplxConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cplx
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/cplxConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/cplxConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/cplxConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/cplx
    )
endif()
