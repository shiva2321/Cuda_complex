from conan import ConanFile
from conan.tools.files import copy
import os


class CplxConan(ConanFile):
    name = "cplx"
    version = "0.4.3"
    license = "Apache-2.0"
    url = "https://github.com/shiva2321/Cuda_complex"
    homepage = "https://github.com/shiva2321/Cuda_complex"
    description = "Strict C99 Annex G complex math headers for C++20 and CUDA (f16/bf16/f32/f64)"
    topics = ("cuda", "complex", "c++20", "math", "ieee754", "header-only")
    package_type = "header-library"
    settings = "os", "arch", "compiler", "build_type"
    no_copy_source = True

    def export_sources(self):
        root = os.path.join(self.recipe_folder, "..", "..")
        copy(self, "*.hpp", src=os.path.join(root, "include"), dst=os.path.join(self.export_sources_folder, "include"))
        copy(self, "*.h", src=os.path.join(root, "include"), dst=os.path.join(self.export_sources_folder, "include"))
        copy(self, "LICENSE", src=root, dst=self.export_sources_folder)

    def package(self):
        copy(self, "*", src=os.path.join(self.source_folder, "include"), dst=os.path.join(self.package_folder, "include"))
        copy(self, "LICENSE", src=self.source_folder, dst=os.path.join(self.package_folder, "licenses"))

    def package_id(self):
        self.info.clear()

    def package_info(self):
        self.cpp_info.bindirs = []
        self.cpp_info.libdirs = []
        self.cpp_info.set_property("cmake_file_name", "cplx")
        self.cpp_info.set_property("cmake_target_name", "cplx::cplx")
