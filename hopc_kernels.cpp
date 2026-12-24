// HOPC kernels (Rahmani et al., TPAMI 2016). Equation numbers refer to the paper.
// Point clouds are "organised": X[t][v][u][3] on the depth-image grid, mask[t][v][u] = valid point.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct Cloud {
  const float *X;
  const uint8_t *mask;
  int T, H, W;
  float fx;  // focal length in pixels: converts a metric radius into a pixel window
  inline const float *pt(int t, int v, int u) const { return X + 3 * ((size_t)(t * H + v) * W + u); }
  inline bool valid(int t, int v, int u) const { return mask[(size_t)(t * H + v) * W + u]; }
};

// Jacobi eigen-solver for a symmetric 3x3 matrix. Output sorted so w[0] >= w[1] >= w[2].
// V[j] is the eigenvector of w[j].
void eig3(const double C[6], double w[3], double V[3][3]) {
  double a[3][3] = {{C[0], C[1], C[2]}, {C[1], C[3], C[4]}, {C[2], C[4], C[5]}};
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    double diag = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
    if (off <= 1e-22 * diag + 1e-300) break;
    for (int p = 0; p < 2; ++p)
      for (int q = p + 1; q < 3; ++q) {
        if (a[p][q] == 0.0) continue;
        double th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        double t = (th >= 0 ? 1.0 : -1.0) / (std::fabs(th) + std::sqrt(th * th + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < 3; ++k) {
          double akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          double apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          double vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq;
          v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  int o[3] = {0, 1, 2};
  std::sort(o, o + 3, [&](int i, int j) { return a[i][i] > a[j][j]; });
  for (int j = 0; j < 3; ++j) {
    w[j] = std::max(a[o[j]][o[j]], 0.0);
    for (int k = 0; k < 3; ++k) V[j][k] = v[k][o[j]];
  }
}

struct Moments {
  double n = 0, s[3] = {0, 0, 0}, m[6] = {0, 0, 0, 0, 0, 0};
  inline void add(float x, float y, float z) {
    n += 1;
    s[0] += x; s[1] += y; s[2] += z;
    m[0] += x * x; m[1] += x * y; m[2] += x * z;
    m[3] += y * y; m[4] += y * z; m[5] += z * z;
  }
  void cov(double C[6]) const {  // Eq. 1
    double mx = s[0] / n, my = s[1] / n, mz = s[2] / n;
    C[0] = m[0] / n - mx * mx; C[1] = m[1] / n - mx * my; C[2] = m[2] / n - mx * mz;
    C[3] = m[3] / n - my * my; C[4] = m[4] / n - my * mz; C[5] = m[5] / n - mz * mz;
  }
};

// Add all points of frame tt inside the sphere (centre p, radius r). Offsets o = q - p (Eq. 3).
inline void gather(const Cloud &c, int tt, int v, int u, const float *p, float r, int stride,
                   Moments &M, std::vector<float> &buf) {
  if (tt < 0 || tt >= c.T) return;
  float z = std::max(p[2] - r, p[2] * 0.5f);
  int w = std::min((int)std::ceil(c.fx * r / z), std::max(c.H, c.W));
  int k = w / stride;
  float r2 = r * r;
  for (int dv = -k; dv <= k; ++dv) {
    int vv = v + dv * stride;
    if (vv < 0 || vv >= c.H) continue;
    for (int du = -k; du <= k; ++du) {
      int uu = u + du * stride;
      if (uu < 0 || uu >= c.W || !c.valid(tt, vv, uu)) continue;
      const float *q = c.pt(tt, vv, uu);
      float x = q[0] - p[0], y = q[1] - p[1], zz = q[2] - p[2];
      if (x * x + y * y + zz * zz > r2) continue;
      M.add(x, y, zz);
      buf.push_back(x); buf.push_back(y); buf.push_back(zz);
    }
  }
}

// Sign disambiguation (Eq. 3) followed by the handedness fix described under it.
void orient(double V[3][3], const std::vector<float> &buf) {
  double S[3] = {0, 0, 0};
  for (size_t i = 0; i < buf.size(); i += 3)
    for (int j = 0; j < 3; ++j) {
      double d = buf[i] * V[j][0] + buf[i + 1] * V[j][1] + buf[i + 2] * V[j][2];
      S[j] += d * std::fabs(d);
    }
  for (int j = 0; j < 3; ++j)
    if (S[j] < 0)
      for (int k = 0; k < 3; ++k) V[j][k] = -V[j][k];
  double det = V[0][0] * (V[1][1] * V[2][2] - V[1][2] * V[2][1]) -
               V[0][1] * (V[1][0] * V[2][2] - V[1][2] * V[2][0]) +
               V[0][2] * (V[1][0] * V[2][1] - V[1][1] * V[2][0]);
  if (det < 0) {
    int s = 0;
    for (int j = 1; j < 3; ++j)
      if (std::fabs(S[j]) < std::fabs(S[s])) s = j;
    for (int k = 0; k < 3; ++k) V[s][k] = -V[s][k];
  }
}

inline void store(float *ev, float *V_out, const double w[3], const double V[3][3]) {
  for (int j = 0; j < 3; ++j) {
    ev[j] = (float)w[j];
    for (int k = 0; k < 3; ++k) V_out[3 * j + k] = (float)V[j][k];
  }
}

// h_j = lambda_j * bhat_j / ||bhat_j||  (Eqs. 4-6), added into out[60].
// U holds the 20 unit dodecahedron vertices; psi = sqrt(5)/3 is the cosine between neighbours.
inline void add_hist(const float *U, const double v[3], double lambda, float psi, float *out) {
  float b[20], n2 = 0;
  for (int i = 0; i < 20; ++i) {
    float d = (float)(U[3 * i] * v[0] + U[3 * i + 1] * v[1] + U[3 * i + 2] * v[2]) - psi;
    b[i] = d > 0 ? d : 0;
    n2 += b[i] * b[i];
  }
  if (n2 <= 0) return;
  float s = (float)lambda / std::sqrt(n2);
  for (int i = 0; i < 20; ++i) out[i] += s * b[i];
}

}  // namespace

extern "C" {

// Spatio-temporal (tau > 0) or spatial (tau = 0) eigen-decomposition at every centre.
void point_eigen(const float *X, const uint8_t *mask, int T, int H, int W, float fx, int N,
                 const int32_t *tvu, float r, int tau, int stride, int min_pts,
                 float *ev, float *vec, int32_t *count) {
  Cloud c{X, mask, T, H, W, fx};
  std::vector<float> buf;
  for (int i = 0; i < N; ++i) {
    int t = tvu[3 * i], v = tvu[3 * i + 1], u = tvu[3 * i + 2];
    const float *p = c.pt(t, v, u);
    Moments M;
    buf.clear();
    for (int tt = t - tau; tt <= t + tau; ++tt) gather(c, tt, v, u, p, r, stride, M, buf);
    count[i] = (int)M.n;
    if (M.n < min_pts) {
      std::memset(ev + 3 * i, 0, 3 * sizeof(float));
      std::memset(vec + 9 * i, 0, 9 * sizeof(float));
      continue;
    }
    double C[6], w[3], V[3][3];
    M.cov(C);
    eig3(C, w, V);
    orient(V, buf);
    store(ev + 3 * i, vec + 9 * i, w, V);
  }
}

// Algorithm 1: tau* = argmin lambda2/lambda1 + lambda3/lambda2 over tau = 1..tau_m (smallest on ties).
// tau_out = 0 means "discard" (tau* == tau_m).
void temporal_scale(const float *X, const uint8_t *mask, int T, int H, int W, float fx, int N,
                    const int32_t *tvu, float r, int tau_m, int stride, int min_pts,
                    int32_t *tau_out, float *ev, float *vec) {
  Cloud c{X, mask, T, H, W, fx};
  std::vector<float> buf;
  std::vector<size_t> len(tau_m + 1);
  for (int i = 0; i < N; ++i) {
    int t = tvu[3 * i], v = tvu[3 * i + 1], u = tvu[3 * i + 2];
    const float *p = c.pt(t, v, u);
    Moments M, best_M;
    buf.clear();
    gather(c, t, v, u, p, r, stride, M, buf);
    double best = 1e30;
    int bt = 0;
    for (int tau = 1; tau <= tau_m; ++tau) {
      gather(c, t - tau, v, u, p, r, stride, M, buf);
      gather(c, t + tau, v, u, p, r, stride, M, buf);
      len[tau] = buf.size();
      if (M.n < min_pts) continue;
      double C[6], w[3], V[3][3];
      M.cov(C);
      eig3(C, w, V);
      if (w[0] <= 0 || w[1] <= 0) continue;
      double A = w[1] / w[0] + w[2] / w[1];
      if (A < best - 1e-9) { best = A; bt = tau; best_M = M; }
    }
    tau_out[i] = 0;
    if (bt == 0 || bt >= tau_m) continue;
    buf.resize(len[bt]);
    double C[6], w[3], V[3][3];
    best_M.cov(C);
    eig3(C, w, V);
    orient(V, buf);
    store(ev + 3 * i, vec + 9 * i, w, V);
    tau_out[i] = bt;
  }
}

// Local HOPC (Section 5, Eqs. 11-15). idx maps a grid position to a row of ev/vec (-1 = none).
// Output: n_stk x (2*2*3 cells) x 60.
void local_descriptors(const float *X, const int32_t *idx, int T, int H, int W, float fx,
                       int n_stk, const int32_t *tvu, const int32_t *taus, const float *R,
                       float r, const float *ev, const float *vec, const float *U,
                       float theta, int stride, float *out) {
  const float psi = std::sqrt(5.0f) / 3.0f;
  const int D = 12 * 60;
  for (int s = 0; s < n_stk; ++s) {
    int t = tvu[3 * s], v = tvu[3 * s + 1], u = tvu[3 * s + 2], tau = taus[s];
    const float *p = X + 3 * ((size_t)(t * H + v) * W + u);
    const float *Rm = R + 9 * s;  // rows are the spatial eigenvectors: R = V_S^T
    float *desc = out + (size_t)s * D;
    std::memset(desc, 0, D * sizeof(float));
    float z = std::max(p[2] - r, p[2] * 0.5f);
    int w = std::min((int)std::ceil(fx * r / z), std::max(H, W));
    int k = w / stride;
    for (int tt = std::max(0, t - tau); tt <= std::min(T - 1, t + tau); ++tt) {
      int tb = std::min(2, (tt - t + tau) * 3 / (2 * tau + 1));
      for (int dv = -k; dv <= k; ++dv) {
        int vv = v + dv * stride;
        if (vv < 0 || vv >= H) continue;
        for (int du = -k; du <= k; ++du) {
          int uu = u + du * stride;
          if (uu < 0 || uu >= W) continue;
          size_t g = (size_t)(tt * H + vv) * W + uu;
          int q = idx[g];
          if (q < 0) continue;
          const float *Q = X + 3 * g;
          float o[3] = {Q[0] - p[0], Q[1] - p[1], Q[2] - p[2]};
          if (o[0] * o[0] + o[1] * o[1] + o[2] * o[2] > r * r) continue;
          const float *l = ev + 3 * q;
          if (l[0] <= 0) continue;
          bool d12 = l[0] > theta * l[1], d23 = l[1] > theta * l[2];
          bool use[3] = {d12, d12 && d23, d23};
          if (!d12 && !d23) continue;
          float x = Rm[0] * o[0] + Rm[1] * o[1] + Rm[2] * o[2];
          float y = Rm[3] * o[0] + Rm[4] * o[1] + Rm[5] * o[2];
          int cell = ((x >= 0) * 2 + (y >= 0)) * 3 + tb;
          float *h = desc + cell * 60;
          for (int j = 0; j < 3; ++j) {
            if (!use[j]) continue;
            const float *e = vec + 9 * q + 3 * j;
            double rv[3];
            for (int a = 0; a < 3; ++a)
              rv[a] = Rm[3 * a] * e[0] + Rm[3 * a + 1] * e[1] + Rm[3 * a + 2] * e[2];
            add_hist(U, rv, l[j], psi, h + 20 * j);
          }
        }
      }
    }
    for (int cell = 0; cell < 12; ++cell) {  // Eq. 14
      float *h = desc + cell * 60, n2 = 0;
      for (int i = 0; i < 60; ++i) n2 += h[i] * h[i];
      if (n2 > 0) {
        float a = 1 / std::sqrt(n2);
        for (int i = 0; i < 60; ++i) h[i] *= a;
      }
    }
  }
}

}  // extern "C"
