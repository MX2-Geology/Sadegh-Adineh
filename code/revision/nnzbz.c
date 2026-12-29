
#include <math.h>
#include <stddef.h>
#include <float.h>

void nn_zbz_eta(const double *t_yr, const double *x, const double *y, const double *m,
                int n, double b, double df, double *eta_out) {
    // Precompute w[i] = 10^(-b * m[i])
    double *w = (double*)__builtin_malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) w[i] = pow(10.0, -b * m[i]);
    eta_out[0] = INFINITY;
    double half_df = 0.5 * df;
    for (int j = 1; j < n; j++) {
        double tj = t_yr[j], xj = x[j], yj = y[j];
        double best = INFINITY;
        for (int i = 0; i < j; i++) {
            double dt = tj - t_yr[i];
            if (dt <= 0.0) continue;
            double dx = x[i] - xj, dy = y[i] - yj;
            double r2 = dx*dx + dy*dy;
            if (r2 < 0.01) r2 = 0.01; // 0.1 km floor
            double e = dt * pow(r2, half_df) * w[i];
            if (e < best) best = e;
        }
        eta_out[j] = best;
    }
    __builtin_free(w);
}
