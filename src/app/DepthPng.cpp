#include "app/DepthPng.h"

#include "core/PngWrite.h"

#include <cstdio>
#include <vector>

namespace app {

namespace {
bool save_png16(const std::string& path, const uint16_t* data, int width, int height,
                int channels, png::Colour colour) {
    const std::vector<uint8_t> bytes =
        png::encode(data, width, height, channels, 16, MZ_DEFAULT_LEVEL, colour);
    if (bytes.empty()) return false;
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (std::fclose(f) != 0) ok = false;
    if (!ok) std::remove(path.c_str());
    return ok;
}
}  // namespace

bool save_depth_png16(const std::string& path, const uint16_t* data, int width, int height) {
    return save_png16(path, data, width, height, 1, png::Colour::Unmarked);
}

bool save_rgb_png16(const std::string& path, const uint16_t* data, int width, int height) {
    return save_png16(path, data, width, height, 3, png::Colour::LinearRec709);
}

}  // namespace app
