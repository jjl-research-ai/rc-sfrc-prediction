// Independent implementation of squared-error gradient boosting for the
// specific dense, complete, small-sample grids in fixed_test_25.json.
// No rows or columns are sampled. Each distinct training value fits in a bin
// (at most 159 training rows, 256 bins). This is not an XGBoost library build.
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace {
constexpr int MAX_ROWS = 256;
constexpr int MAX_FEATURES = 11;
using Rows = std::array<int, MAX_ROWS>;
using Values = std::array<float, MAX_ROWS>;

struct DenseBoost {
    int n_train, n_test, n_features, max_depth;
    float eta;
    const float *x, *y;
    float *prediction;
    Values residual;
    std::array<Rows, MAX_FEATURES> rank;
    std::array<Values, MAX_FEATURES> cut_after;

    float value(int row, int feature) const {
        return x[row * n_features + feature];
    }

    // One finite bin per distinct observed value of the training feature.
    // Keep cut points fixed as the tree grows, including unoccupied bins.
    void cuts() {
        Rows order;
        for (int j = 0; j < n_features; ++j) {
            std::iota(order.begin(), order.begin() + n_train, 0);
            std::sort(order.begin(), order.begin() + n_train,
                      [&](int a, int b) { return value(a, j) < value(b, j); });
            float next = INFINITY;
            for (int i = n_train - 1; i >= 0; --i) {
                int row = order[i];
                rank[j][row] = i;
                if (i + 1 < n_train && value(row, j) != value(order[i + 1], j))
                    next = value(order[i + 1], j);
                cut_after[j][row] = next;
            }
        }
    }

    // Sum of Hessians = number of rows. L2 penalty = 1. No L1 penalty.
    static float score(double sum, int count) {
        return static_cast<float>(sum * sum / (count + 1));
    }

    void grow(int depth, int *train, int n, int *test, int m) {
        double total = 0.0;
        for (int i = 0; i < n; ++i) total += residual[train[i]];
        int feature = -1;
        float cut = 0.0f, best = 0.0f;
        if (n > 1 && depth < max_depth) {
            float parent = score(total, n);
            for (int j = 0; j < n_features; ++j) {
                Rows order;
                std::copy(train, train + n, order.begin());
                std::sort(order.begin(), order.begin() + n,
                          [&](int a, int b) { return rank[j][a] < rank[j][b]; });
                double left_sum = 0.0;
                for (int i = 0; i < n - 1; ++i) {
                    int row = order[i];
                    left_sum += residual[row];
                    if (value(row, j) == value(order[i + 1], j)) continue;
                    float gain = score(left_sum, i + 1)
                               + score(total - left_sum, n - i - 1) - parent;
                    if (gain > best) {
                        best = gain;
                        feature = j;
                        cut = cut_after[j][row];
                    }
                }
            }
        }
        if (feature < 0 || best <= 1.0e-6f) {
            float leaf = static_cast<float>(total / (1 + n)) * eta;
            for (int i = 0; i < n; ++i) prediction[train[i]] += leaf;
            for (int i = 0; i < m; ++i) prediction[test[i]] += leaf;
            return;
        }
        // Held-out observations follow each training split solely to
        // accumulate predictions. Their target values are never supplied.
        auto left = [&](int i) { return value(i, feature) < cut; };
        int nl = std::partition(train, train + n, left) - train;
        int ml = std::partition(test, test + m, left) - test;
        grow(depth + 1, train, nl, test, ml);
        grow(depth + 1, train + nl, n - nl, test + ml, m - ml);
    }

    void fit(int rounds) {
        double total = std::accumulate(y, y + n_train, 0.0);
        float start = static_cast<float>(total / n_train);
        std::fill(prediction, prediction + n_train + n_test, start);
        cuts();
        Rows train, test;
        std::iota(train.begin(), train.begin() + n_train, 0);
        std::iota(test.begin(), test.begin() + n_test, n_train);
        for (int k = 0; k < rounds; ++k) {
            for (int i = 0; i < n_train; ++i) residual[i] = y[i] - prediction[i];
            grow(0, train.data(), n_train, test.data(), n_test);
        }
    }
};
} // namespace

extern "C" int dense_fit(int n, int m, int d, int depth, int rounds, double eta,
                         const float *x, const float *y, float *prediction) {
    if (n < 1 || m < 1 || n > MAX_ROWS || m > MAX_ROWS || n + m > MAX_ROWS ||
        d < 1 || d > MAX_FEATURES || depth < 1 || depth > 6 ||
        rounds < 1 || rounds > 200 || !(eta > 0 && eta <= 1)) return 1;
    DenseBoost model{n, m, d, depth, static_cast<float>(eta), x, y, prediction};
    model.fit(rounds);
    return 0;
}
