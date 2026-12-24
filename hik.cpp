#include <algorithm>
extern "C" void hik(const float *A, const float *B, int na, int nb, int d, double *K) {
  for (int i = 0; i < na; ++i)
    for (int j = 0; j < nb; ++j) {
      const float *x = A + (size_t)i * d, *y = B + (size_t)j * d;
      float s = 0;
      for (int k = 0; k < d; ++k) s += std::min(x[k], y[k]);
      K[(size_t)i * nb + j] = s;
    }
}
