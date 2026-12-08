#pragma once

// The log -> Rec.709 LUTs Spirula knows without a file: each maker's published
// log curve and gamut, then a look -- fitted by tools/fit_log_luts.py to how the
// maker's own LUT renders natural photographs, or GoPro's exact formulas --
// baked to a lattice the first time a run asks for one. docs/notes/log-luts.md.

#include "app/CubeLut.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace app {

struct BuiltinLut {
    const char* id;    // what builtin_lut_spec() and --lut name
    const char* name;  // the maker's own name for the profile, untranslated
};

const std::vector<BuiltinLut>& builtin_luts();
const BuiltinLut* find_builtin_lut(const std::string& id);
// Its lattice; false with `error` set for an unknown id.
bool bake_builtin_lut(const std::string& id, CubeLut& out, std::string& error);

// Scene-linear Rec.709 from a built-in's code values: its log curve and gamut,
// without the look. For D-Log M, whose curve DJI does not publish, a curve and
// matrix measured on one camera (docs/notes/log-luts.md, "Scene linear").
struct LinearDecode {
    std::vector<float> curve;  // [kLinearSteps]: a full-range code to linear light
    float to709[9] = {};       // the camera's gamut to linear Rec.709, row-major
};
inline constexpr int kLinearSteps = 65536;
// False with `error` set for an unknown id or a profile with no curve to trust.
bool bake_builtin_linear(const std::string& id, LinearDecode& out, std::string& error);
// The same for a LUT as a job names it (CubeLut.h): only a built-in has a curve.
bool bake_lut_linear(const std::string& spec, LinearDecode& out, std::string& error);
// One pixel, codes 0..1 as a full-range decode hands them over; not clipped.
void linear_from_code(const LinearDecode& d, const float code[3], float out[3]);
// Big-endian RGB16 samples to clip(linear, 0, 1) as host-order RGB16.
void apply_linear_rgb48be(const LinearDecode& d, const uint8_t* rgb48, uint16_t* out,
                          size_t pixels, int threads = 0);

// The built-in a clip's own metadata says it was recorded for, as a spec; ""
// when it names none -- which includes every clip that was not shot in log.
std::string detect_log_lut(const std::string& video);

}  // namespace app
