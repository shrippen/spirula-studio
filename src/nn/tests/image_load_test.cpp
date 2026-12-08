// nn::load_image on a 16-bit scene-linear PNG: the sRGB copy the models see is
// encoded from the 16-bit samples, so shadows below one 8-bit linear step keep
// their codes instead of going black.

#include "core/ColorSpace.h"
#include "core/PngWrite.h"
#include "nn/io/Image.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main() {
    const fs::path dir = fs::temp_directory_path() / "ss_image_load_test";
    fs::create_directories(dir);
    const std::string path = (dir / "linear.png").string();
    // Linear 0.001, 0.01 and 0.18: sRGB codes 3, 25 and 118.
    const float linear[3] = {0.001f, 0.01f, 0.18f};
    std::vector<uint16_t> px;
    for (float v : linear)
        for (int c = 0; c < 3; c++) px.push_back((uint16_t)std::lround(v * 65535));
    const std::vector<uint8_t> bytes =
        png::encode(px.data(), 3, 1, 3, 16, MZ_DEFAULT_LEVEL, png::Colour::LinearRec709);
    std::ofstream(path, std::ios::binary).write((const char*)bytes.data(), (std::streamsize)bytes.size());

    const nn::Image img = nn::load_image(path, "", true);
    int failures = 0;
    for (int i = 0; i < 3; i++) {
        const int want = (int)std::lround(colorspace::linear_to_srgb(linear[i]) * 255);
        const int got = img.data.size() == 9 ? img.data[(size_t)i * 3] : -1;
        const bool ok = std::abs(got - want) <= 1;
        std::printf("%s  linear %.3f -> sRGB code %d (want %d)\n", ok ? "ok  " : "BAD ", linear[i], got, want);
        failures += !ok;
    }
    fs::remove_all(dir);
    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
