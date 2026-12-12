// log_matrix_test -- a log profile's YCbCr matrix beats the container tag.
//
// A clip coded with the BT.2020 matrix but tagged BT.709, as the Nikon Z 8
// writes N-Log, is decoded through ffmpeg_matrix_filter and without it: the
// colours come back only through the filter.

#include "app/FfmpegVideo.h"
#include "app/LogLuts.h"
#include "app/gui/Subprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kPatchSide = 32;
constexpr int kMatrixBt709 = 1, kMatrixBt2020Ncl = 9;  // H.273
constexpr int kBackTolerance = 3;                      // 8-bit levels, rounding through 10-bit YCbCr
constexpr int kTagMissLevels = 8;                      // what BT.709 reads wrongly, at least

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) g_failed++;
}

// Saturated log-like colours: the ones whose chroma the two matrices part on.
const uint8_t kPatches[][3] = {{230, 30, 30}, {30, 230, 30}, {30, 30, 230}, {220, 220, 20}};
constexpr int kPatchCount = (int)(sizeof kPatches / sizeof kPatches[0]);

// The patches as full-range 10-bit planar YCbCr, coded with the BT.2020 matrix
// by hand: ffmpeg's own RGB -> YCbCr leaves the matrix choice to the build.
void write_patches(const fs::path& file) {
    constexpr double kr = 0.2627, kb = 0.0593, kg = 1.0 - kr - kb;
    constexpr double peak = 1023.0, half = 512.0, byte = 255.0;
    std::vector<uint16_t> y, cb, cr;
    for (const auto& p : kPatches) {
        const double r = p[0] / byte, g = p[1] / byte, b = p[2] / byte;
        const double yy = kr * r + kg * g + kb * b;
        const uint16_t q[3] = {(uint16_t)std::lround(yy * peak),
                               (uint16_t)std::lround((b - yy) / (2 * (1 - kb)) * peak + half),
                               (uint16_t)std::lround((r - yy) / (2 * (1 - kr)) * peak + half)};
        y.insert(y.end(), kPatchSide, q[0]);
        cb.insert(cb.end(), kPatchSide, q[1]);
        cr.insert(cr.end(), kPatchSide, q[2]);
    }
    std::ofstream f(file, std::ios::binary);
    for (const std::vector<uint16_t>* plane : {&y, &cb, &cr})
        for (int row = 0; row < kPatchSide; row++)
            f.write((const char*)plane->data(), (std::streamsize)(plane->size() * sizeof(uint16_t)));
}

// Worst per-patch error against the patches, read at each patch's middle.
int worst_error(const std::vector<uint8_t>& px, int width, int height) {
    int worst = 0;
    for (int k = 0; k < kPatchCount; k++) {
        const size_t at = ((size_t)(height / 2) * width + (size_t)k * kPatchSide + kPatchSide / 2) * 3;
        for (int c = 0; c < 3; c++) worst = std::max(worst, std::abs((int)px[at + c] - kPatches[k][c]));
    }
    return worst;
}

int decode_error(const std::string& clip, const std::string& filter) {
    std::vector<std::string> argv{"ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", clip};
    argv.insert(argv.end(), {"-vf", filter.empty() ? "format=rgb24" : filter + ",format=rgb24"});
    app::FfmpegFrames frames;
    std::string error;
    std::vector<uint8_t> px;
    int w = 0, h = 0;
    if (!frames.open(argv, app::FfmpegFrameFormat::Rgb8, error) || !frames.next(px, w, h, error)) return -1;
    return worst_error(px, w, h);
}

}  // namespace

int main() {
    check(app::lut_ycbcr_matrix("builtin:nikon-nlog") == kMatrixBt2020Ncl, "N-Log is coded BT.2020");
    check(app::lut_ycbcr_matrix("builtin:dji-dlog-m") == -1, "D-Log M keeps the tag");
    check(app::lut_ycbcr_matrix("/some/nlog.cube") == -1, "a .cube file keeps the tag");
    check(app::lut_ycbcr_matrix("") == -1, "no LUT keeps the tag");
    check(app::ffmpeg_matrix_filter(-1).empty(), "no matrix, no filter");
    check(!app::ffmpeg_matrix_filter(kMatrixBt709).empty() && !app::ffmpeg_matrix_filter(kMatrixBt2020Ncl).empty(),
          "BT.709 and BT.2020 have a filter");

    if (!gui::command_exists("ffmpeg")) {
        std::printf("skip no ffmpeg: the decode\n");
        return g_failed ? 1 : 0;
    }
    const fs::path dir = fs::temp_directory_path() / "ss_log_matrix_test";
    fs::create_directories(dir);
    const fs::path raw = dir / "patches.yuv", clip = dir / "clip.mkv";
    write_patches(raw);
    char cmd[1024];
    std::snprintf(cmd, sizeof cmd,
                  "ffmpeg -nostdin -loglevel error -y -f rawvideo -pix_fmt yuv444p10le -s %dx%d -i '%s' "
                  "-vf setparams=range=pc:colorspace=bt709 -c:v ffv1 '%s'",
                  kPatchSide * kPatchCount, kPatchSide, raw.c_str(), clip.c_str());
    if (std::system(cmd) != 0) {
        std::printf("FAIL could not make the test clip\n");
        return 1;
    }

    const int tagged = decode_error(clip.string(), "");
    const int profile = decode_error(clip.string(), app::ffmpeg_matrix_filter(app::lut_ycbcr_matrix("builtin:nikon-nlog")));
    std::printf("      worst error, tag: %d, profile: %d levels\n", tagged, profile);
    check(tagged >= kTagMissLevels, "by the tag (BT.709) the colours are off");
    check(profile >= 0 && profile <= kBackTolerance, "by the profile (BT.2020) they come back");

    fs::remove_all(dir);
    return g_failed ? 1 : 0;
}
