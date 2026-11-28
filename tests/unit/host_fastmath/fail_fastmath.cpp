#include <cplx/complex.hpp>

int main() {
    cplx::cfloat z(1.0f, 2.0f);
    return static_cast<int>(z.real());
}
