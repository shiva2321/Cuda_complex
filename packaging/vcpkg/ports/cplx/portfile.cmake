vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO shiva2321/Cuda_complex
    REF "v${VERSION}"
    SHA512 0 # Update with `vcpkg hash` after v0.4.0 tag tarball is published
    HEAD_REF main
)

# Header-only installation (works without CUDA toolkit installed)
file(INSTALL "${SOURCE_PATH}/include/cplx" DESTINATION "${CURRENT_PACKAGES_DIR}/include")
file(INSTALL "${SOURCE_PATH}/LICENSE" DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}" RENAME copyright)

file(WRITE "${CURRENT_PACKAGES_DIR}/share/${PORT}/cplxConfig.cmake"
"if(NOT TARGET cplx::cplx)
    add_library(cplx::cplx INTERFACE IMPORTED)
    set_target_properties(cplx::cplx PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES \"\${CMAKE_CURRENT_LIST_DIR}/../../include\"
        INTERFACE_COMPILE_FEATURES \"cxx_std_20\"
    )
endif()
")
