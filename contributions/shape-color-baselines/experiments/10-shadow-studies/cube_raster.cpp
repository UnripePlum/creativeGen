#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(_WIN32)
#define PUBLIC extern "C" __declspec(dllexport)
#else
#define PUBLIC extern "C"
#endif

PUBLIC void cube_raster(const double* vertices, const std::int32_t* indices,
                        int count, int width, int height, std::int64_t* nearest) {
    const std::int64_t stride = count + 1;
    const double epsilon = 1e-9;
    std::fill(nearest, nearest + static_cast<std::size_t>(width) * height,
              std::numeric_limits<std::int64_t>::max());
    for (int j = 0; j < count; ++j) {
        const double* a = vertices + 3 * indices[3 * j];
        const double* b = vertices + 3 * indices[3 * j + 1];
        const double* c = vertices + 3 * indices[3 * j + 2];
        const double x1 = b[0] - a[0], y1 = b[1] - a[1], z1 = b[2] - a[2];
        const double x2 = c[0] - a[0], y2 = c[1] - a[1], z2 = c[2] - a[2];
        const double det = x1 * y2 - y1 * x2;
        if (std::abs(det) <= epsilon) continue;
        const int left = std::max(0, int(std::ceil(std::min({a[0], b[0], c[0]}) - epsilon)));
        const int right = std::min(width - 1, int(std::floor(std::max({a[0], b[0], c[0]}) + epsilon)));
        const int top = std::max(0, int(std::ceil(std::min({a[1], b[1], c[1]}) - epsilon)));
        const int bottom = std::min(height - 1, int(std::floor(std::max({a[1], b[1], c[1]}) + epsilon)));
        for (int y = top; y <= bottom; ++y) {
            const double dy = y - a[1];
            auto* line = nearest + y * width;
            for (int x = left; x <= right; ++x) {
                const double dx = x - a[0];
                const double u = (dx * y2 - dy * x2) / det;
                const double v = (dy * x1 - dx * y1) / det;
                if (u < -epsilon || v < -epsilon || u + v > 1.0 + epsilon) continue;
                const double z = a[2] + u * z1 + v * z2;
                auto packed = static_cast<std::int64_t>(std::nearbyint(z * 1000000.0)) * stride + j;
                if (packed < line[x]) line[x] = packed;
            }
        }
    }
}
