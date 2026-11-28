add_library(cplx_doctest INTERFACE)
target_include_directories(cplx_doctest INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest)

add_executable(test_type unit/test_type.cu)
target_link_libraries(test_type PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_type COMMAND test_type)

add_executable(test_fp16_include_order unit/test_fp16_include_order.cu)
target_link_libraries(test_fp16_include_order PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_fp16_include_order COMMAND test_fp16_include_order)

add_executable(test_arith unit/test_arith.cu)
target_link_libraries(test_arith PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_arith COMMAND test_arith)

add_executable(test_parts unit/test_parts.cu)
target_link_libraries(test_parts PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_parts COMMAND test_parts)

add_executable(test_expfam unit/test_expfam.cu)
target_link_libraries(test_expfam PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_expfam COMMAND test_expfam)

add_executable(test_trig unit/test_trig.cu)
target_link_libraries(test_trig PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_trig COMMAND test_trig)

add_executable(test_fast unit/test_fast.cu)
target_link_libraries(test_fast PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
add_test(NAME unit_fast COMMAND test_fast)

if(CPLX_BUILD_OPS)
    add_executable(test_ops unit/test_ops.cu)
    target_link_libraries(test_ops PRIVATE cplx::cplx cplx::ops cplx_flag_profile cplx_doctest)
    add_executable(test_domains unit/test_domains.cu)
    target_link_libraries(test_domains PRIVATE cplx::cplx cplx::ops cplx_flag_profile cplx_doctest)
    add_executable(test_linalg unit/test_linalg.cu)
    target_link_libraries(test_linalg PRIVATE cplx::cplx cplx_flag_profile cplx_doctest)
    add_executable(test_guard_zones unit/test_guard_zones.cu)
    target_link_libraries(test_guard_zones PRIVATE cplx::cplx cplx::ops cplx_flag_profile cplx_doctest)
    if(WIN32)
        add_custom_command(TARGET test_ops POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                $<TARGET_FILE:cplx_ops>
                $<TARGET_FILE_DIR:test_ops>
        )
    endif()
    add_test(NAME unit_ops COMMAND test_ops)
    add_test(NAME unit_domains COMMAND test_domains)
    add_test(NAME unit_linalg COMMAND test_linalg)
    add_test(NAME unit_guard_zones COMMAND test_guard_zones)
endif()

add_executable(test_host unit/test_host.cpp)
target_include_directories(test_host PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test_host PRIVATE cplx_doctest)
set_target_properties(test_host PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
add_test(NAME unit_host COMMAND test_host)

add_library(hygiene_host_fastmath OBJECT EXCLUDE_FROM_ALL unit/host_fastmath/fail_fastmath.cpp)
target_include_directories(hygiene_host_fastmath PRIVATE ${PROJECT_SOURCE_DIR}/include)
set_target_properties(hygiene_host_fastmath PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
if(MSVC)
    target_compile_options(hygiene_host_fastmath PRIVATE /fp:fast)
else()
    target_compile_options(hygiene_host_fastmath PRIVATE -ffast-math)
endif()
add_test(
    NAME hygiene_host_fastmath
    COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}" --target hygiene_host_fastmath
)
set_tests_properties(hygiene_host_fastmath PROPERTIES
    PASS_REGULAR_EXPRESSION "is not supported"
)

add_subdirectory(unit/hygiene)
