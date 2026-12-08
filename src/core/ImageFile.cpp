#include "core/ImageFile.h"

#include "core/ExrImage.h"
#include "core/TiffImage.h"

#include <cstring>
#include <fstream>

namespace imagefile {

bool handles(const std::string& path) {
    return exr::is_exr(path) || tiff::is_tiff(path);
}

std::string probe(const std::string& path, Info& info) {
    if (exr::is_exr(path)) {
        exr::Info e;
        if (const std::string err = exr::probe(path, e); !err.empty()) return err;
        info = {e.width, e.height, e.channels};
        return "";
    }
    tiff::Info t;
    if (const std::string err = tiff::probe(path, t); !err.empty()) return err;
    info = {t.width, t.height, t.channels};
    return "";
}

namespace {

// A PNG's cICP chunk (ITU-T H.273 code points), read up to the first IDAT:
// Rec.709 primaries with a linear or a display transfer. Anything else is left
// undeclared rather than guessed.
bool png_declared(const std::string& path, DeclaredColor& out) {
    std::ifstream f(path, std::ios::binary);
    uint8_t sig[8];
    static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (!f.read((char*)sig, 8) || std::memcmp(sig, kSig, 8) != 0) return false;
    constexpr uint8_t kRec709 = 1, kLinear = 8, kBt709 = 1, kSrgb = 13;
    uint8_t head[8];
    while (f.read((char*)head, 8)) {
        const uint32_t len = (uint32_t)head[0] << 24 | head[1] << 16 | head[2] << 8 | head[3];
        const std::string tag((const char*)head + 4, 4);
        if (tag == "IDAT" || tag == "IEND") return false;
        if (tag != "cICP" || len != 4) {
            f.seekg((std::streamoff)len + 4, std::ios::cur);  // payload and CRC
            continue;
        }
        uint8_t c[4];
        if (!f.read((char*)c, 4) || c[0] != kRec709) return false;
        if (c[1] != kLinear && c[1] != kBt709 && c[1] != kSrgb) return false;
        out = {"PNG", "", c[1] == kLinear, true};
        return true;
    }
    return false;
}

}  // namespace

bool declared_color_space(const std::string& path, DeclaredColor& out) {
    if (exr::Info e; exr::declared_color_space(path, e)) {
        out = {"EXR", e.gamut, e.is_linear, e.gamut_known};
        return true;
    }
    if (tiff::Info t; tiff::declared_color_space(path, t)) {
        out = {"TIFF", t.gamut, t.is_linear, t.gamut_known};
        return true;
    }
    return png_declared(path, out);
}

std::string decode_srgb8(const std::string& path, const Options& opt, Info& info,
                         std::vector<uint8_t>& out, const std::string& gamut,
                         std::optional<bool> is_linear, std::vector<uint8_t>* unexposed) {
    if (exr::is_exr(path)) {
        exr::Info e;
        exr::Options o;
        o.channels = opt.channels;
        o.threads = opt.threads;
        o.exposure = opt.exposure;
        const std::string err =
            exr::decode_srgb8(path, o, e, out, gamut, is_linear, unexposed);
        info = {e.width, e.height, e.channels, e.peak, e.gain};
        return err;
    }
    tiff::Info t;
    tiff::Options o;
    o.channels = opt.channels;
    o.threads = opt.threads;
    o.exposure = opt.exposure;
    const std::string err = tiff::decode_srgb8(path, o, t, out, gamut, is_linear, unexposed);
    info = {t.width, t.height, t.channels, t.peak, t.gain};
    return err;
}

}  // namespace imagefile
