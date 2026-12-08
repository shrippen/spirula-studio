// Host image I/O -- see nn/io/Image.h.
//
// stb_image / stb_image_write are the repository's vendored copies under
// src/external (public domain, header-only), instantiated once for the whole
// tree by external/stb_image{,_write}_impl.cpp; this file takes only their
// declarations. They pull in nothing: no libpng, no libjpeg, no ffmpeg.

#include "core/ColorSpace.h"
#include "core/ImageFile.h"
#include "nn/core/Log.h"
#include "nn/core/Parallel.h"
#include "nn/io/Image.h"

#include "external/stb_image.h"
#include "external/stb_image_write.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace nn {

namespace {

// A 16-bit file that is not display sRGB already: converted from its own
// samples, since an 8-bit linear copy leaves nothing in the shadows.
Image load_wide(const std::string& path, const std::string& gamut, bool is_linear,
                const colorspace::Exposure& exposure) {
    Image img;
    int w = 0, h = 0, c = 0;
    std::unique_ptr<uint16_t, decltype(&stbi_image_free)> data(
        stbi_load_16(path.c_str(), &w, &h, &c, 3), &stbi_image_free);
    if (!data) {
        NN_LOG_ERROR("load_image: cannot read '%s': %s\n", path.c_str(),
                     stbi_failure_reason() ? stbi_failure_reason() : "unknown format");
        return img;
    }
    const size_t n = (size_t)w * h;
    const colorspace::Mat3 m = colorspace::gamut_to_rec709(gamut);
    std::vector<float> lin(n * 3);
    for (size_t i = 0; i < n; i++) {
        float v[3];
        for (int k = 0; k < 3; k++) {
            const float x = data.get()[i * 3 + k] * (1.0f / 65535.0f);
            v[k] = is_linear ? x : colorspace::srgb_to_linear(x);
        }
        colorspace::apply3x3(m, v);
        for (int k = 0; k < 3; k++) lin[i * 3 + k] = v[k];
    }
    std::vector<float> luma;
    const size_t step = colorspace::exposure_sample_step((size_t)w, (size_t)h);
    for (size_t y = 0; y < (size_t)h && exposure.automatic; y += step)
        for (size_t x = 0; x < (size_t)w; x += step) luma.push_back(colorspace::luma709(&lin[(y * w + x) * 3]));
    const float gain = colorspace::exposure_gain(exposure, luma);
    const float* thresh = colorspace::srgb8_thresholds();
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.data.resize(n * 3);
    for (size_t i = 0; i < n * 3; i++) img.data[i] = colorspace::quantize_srgb8(thresh, lin[i] * gain);
    return img;
}

}  // namespace

Image load_image(const std::string& path, const std::string& gamut,
                 std::optional<bool> is_linear, const colorspace::Exposure& exposure) {
    Image img;
    int w = 0, h = 0, c = 0;
    if (imagefile::handles(path)) {
        imagefile::Info info;
        imagefile::Options opt;
        opt.exposure = exposure;
        if (configured_parallel_threads())
            opt.threads = (int)std::min(parallel_threads(),
                                      (unsigned)std::numeric_limits<int>::max());
        const std::string err =
            imagefile::decode_srgb8(path, opt, info, img.data, gamut, is_linear);
        if (!err.empty()) {
            NN_LOG_ERROR("load_image: cannot read '%s': %s\n", path.c_str(), err.c_str());
            return Image();
        }
        img.width = info.width;
        img.height = info.height;
        img.channels = 3;
        return img;
    }
    if (!colorspace::is_identity(gamut, is_linear.value_or(false)) &&
        stbi_is_16_bit(path.c_str()))
        return load_wide(path, gamut, is_linear.value_or(false), exposure);
    std::unique_ptr<uint8_t, decltype(&stbi_image_free)> data(
        stbi_load(path.c_str(), &w, &h, &c, 3), &stbi_image_free);
    if (!data) {
        NN_LOG_ERROR("load_image: cannot read '%s': %s\n", path.c_str(),
                       stbi_failure_reason() ? stbi_failure_reason() : "unknown format");
        return img;
    }
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.data.assign(data.get(), data.get() + (size_t)w * h * 3);
    data.reset();
    colorspace::to_srgb_inplace(img.data.data(), (size_t)w * h, gamut,
                                is_linear.value_or(false));
    colorspace::expose_srgb8_inplace(
        img.data.data(), img.data.size(),
        colorspace::exposure_gain_srgb8(exposure, img.data.data(), (size_t)w, (size_t)h));
    return img;
}

namespace {

struct CheckedFile {
    std::FILE* file;
    bool ok;
};

void write_checked(void* context, void* data, int size) {
    auto* out = static_cast<CheckedFile*>(context);
    out->ok = out->ok && std::fwrite(data, 1, (size_t)size, out->file) == (size_t)size;
}

// stbi_write_png/jpg ignore the fwrite and fclose results and report success
// over a truncated file, so the file side is done here.
template <class Encode>
bool save_checked(const std::string& path, Encode encode) {
    CheckedFile out{std::fopen(path.c_str(), "wb"), true};
    if (!out.file) return false;
    const bool encoded = encode(&out) != 0;
    if (std::fclose(out.file) == 0 && out.ok && encoded) return true;
    std::remove(path.c_str());
    return false;
}

}  // namespace

bool save_image(const Image& image, const std::string& path, int quality) {
    if (image.empty() || image.width <= 0 || image.height <= 0) {
        NN_LOG_ERROR("save_image: empty image\n");
        return false;
    }
    return save_checked(path, [&](CheckedFile* out) {
        return quality >= 0 && quality <= 100
            ? stbi_write_jpg_to_func(write_checked, out, image.width, image.height,
                                     image.channels, image.data.data(), quality)
            : stbi_write_png_to_func(write_checked, out, image.width, image.height,
                                     image.channels, image.data.data(),
                                     image.width * image.channels);
    });
}

bool save_gray_png(const uint8_t* data, int width, int height,
                   const std::string& path) {
    if (!data || width <= 0 || height <= 0) {
        NN_LOG_ERROR("save_gray_png: empty image\n");
        return false;
    }
    return save_checked(path, [&](CheckedFile* out) {
        return stbi_write_png_to_func(write_checked, out, width, height, 1, data, width);
    });
}

}  // namespace nn
