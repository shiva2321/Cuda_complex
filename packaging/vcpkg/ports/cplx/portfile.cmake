vcpkg_from_github(
    OUT_SOURCE_PATH SOURCE_PATH
    REPO shiva2321/Cuda_complex
    REF "v${VERSION}"
    SHA512 f5b53c122ecaebd85d96242f2024059dcaca01b32262ebcb329e8e1aefcb66f2772390fc901f2d475977a29592cbf3611cbea09c140e5abe63454d83de0052b4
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
