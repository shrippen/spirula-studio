// Motion blur in training: a photo is the mean of the sub-poses its exposure
// swept, each the image's pose moved along a twist learned per image. The
// image stages and the loss see that mean; the backward runs once per sub-pose.

#include "engine/Engine.h"
#include "engine/EngineCommon.h"
#include "engine/EngineInternal.h"
#include "engine/EngineState.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Pose = std::array<float, 16>;
constexpr int kTwist = 6;
// A table row: twist, first moment, second moment, visits.
constexpr int kRow = 19, kMoment1 = 6, kMoment2 = 12, kVisits = 18;
static_assert(kRow == std::tuple_size<decltype(MotionBlurState::row)>::value);
constexpr float kBeta1 = 0.9f, kBeta2 = 0.999f, kEps = 1e-8f;
constexpr float kProbe = 1e-3f;  // twist step of the central difference

// Sub-frame k's place in the exposure, in (-1/2, 1/2): the pose itself is mid-exposure.
float sub_time(int k, int sub_frames) {
    return (k + 0.5f) / (float)sub_frames - 0.5f;
}

// exp(s * twist) * base, world to camera.
Pose sub_pose(const float* twist, float s, const Pose& base) {
    const float w[3] = {s * twist[0], s * twist[1], s * twist[2]};
    const float v[3] = {s * twist[3], s * twist[4], s * twist[5]};
    const float angle = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const bool tiny = angle < 1e-4f;
    const float a = tiny ? 1.0f - angle * angle / 6 : std::sin(angle) / angle;
    const float b = tiny ? 0.5f : (1 - std::cos(angle)) / (angle * angle);
    const float c = tiny ? 1.0f / 6 : (angle - std::sin(angle)) / (angle * angle * angle);
    const float K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    float K2[9], R[9], J[9];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            K2[i * 3 + j] = 0;
            for (int n = 0; n < 3; n++) K2[i * 3 + j] += K[i * 3 + n] * K[n * 3 + j];
        }
    }
    for (int i = 0; i < 9; i++) {
        const float eye = i % 4 == 0 ? 1.0f : 0.0f;
        R[i] = eye + a * K[i] + b * K2[i];
        J[i] = eye + b * K[i] + c * K2[i];
    }
    Pose out{};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++)
            for (int n = 0; n < 3; n++) out[i * 4 + j] += R[i * 3 + n] * base[n * 4 + j];
        for (int n = 0; n < 3; n++) out[i * 4 + 3] += J[i * 3 + n] * v[n];
    }
    out[15] = 1;
    return out;
}

void put_pose(const Pose& pose) {
    backend::memcpy_sync(engine().camera.viewmats.data_ptr(), pose.data(), sizeof(Pose),
                         backend::MemcpyKind::HostToDevice);
}

// The image's row between the device table and the host.
void read_row(int image) {
    auto& mb = engine().motion_blur;
    backend::memcpy_sync(mb.row.data(), mb.table.data_ptr() + (size_t)image * kRow,
                         sizeof(mb.row), backend::MemcpyKind::DeviceToHost);
}

void write_row(int image) {
    auto& mb = engine().motion_blur;
    backend::memcpy_sync(mb.table.data_ptr() + (size_t)image * kRow, mb.row.data(),
                         sizeof(mb.row), backend::MemcpyKind::HostToDevice);
}

// The camera's image index, or -1 when the step names none.
int step_image(const TorchTensorView& cam_indices) {
    if (!_tv_valid(cam_indices)) return -1;
    int32_t image = -1;
    backend::memcpy_sync(&image, (const void*)std::get<0>(cam_indices), sizeof(image),
                         backend::MemcpyKind::Auto);
    return image;
}

// One sub-pose through projection and rasterizer, the image stages held back.
void render_sub_pose(int k, bool skip_grad_zero) {
    auto& mb = engine().motion_blur;
    put_pose(sub_pose(mb.row.data(), sub_time(k, mb.sub_frames), mb.base));
    engine().fwd.skip_depth_pending = mb.skip_depth;
    engine().fwd.tile_active = mb.tile_active;
    engine().optim.skip_grad_zero = skip_grad_zero;
    mb.hold_tail = true;
    try {
        forward_3dgs(mb.primitive, mb.sh_degree, mb.packed);
    } catch (...) {
        mb.hold_tail = false;
        throw;
    }
    mb.hold_tail = false;
}

// dst += src over n floats.
void add_into(const void* src, void* dst, int64_t n) {
    ppisp_add_into_grad((const float*)src, (float*)dst, 1.0f, (size_t)n, backend::kDefaultStream);
}

void scale(void* dst, int64_t n, float factor) {
    ppisp_add_into_grad(nullptr, (float*)dst, factor, (size_t)n, backend::kDefaultStream);
}

}  // namespace


void engine_init_motion_blur(int n_images, int sub_frames, const float* twists) {
    if (n_images <= 0 || sub_frames <= 0)
        throw std::runtime_error("motion blur: needs images and at least one sub-frame");
    auto& mb = engine().motion_blur;
    mb = MotionBlurState{};
    mb.sub_frames = sub_frames;
    mb.images = n_images;
    std::vector<float> host((size_t)n_images * kRow, 0.0f);
    if (twists != nullptr)
        for (int i = 0; i < n_images; i++)
            std::copy(twists + (size_t)i * kTwist, twists + (size_t)(i + 1) * kTwist,
                      host.begin() + (size_t)i * kRow);
    mb.table.resize(PoolSlot::EngMotionBlurState, (int64_t)host.size());
    backend::memcpy_sync(mb.table.data_ptr(), host.data(), host.size() * sizeof(float),
                         backend::MemcpyKind::HostToDevice);
}

void engine_copy_motion_twists(float* out) {
    const auto& mb = engine().motion_blur;
    std::vector<float> host((size_t)mb.images * kRow);
    backend::memcpy_sync(host.data(), mb.table.data_ptr(), host.size() * sizeof(float),
                         backend::MemcpyKind::DeviceToHost);
    for (int i = 0; i < mb.images; i++)
        std::copy(host.begin() + (size_t)i * kRow, host.begin() + (size_t)i * kRow + kTwist,
                  out + (size_t)i * kTwist);
}

void engine_motion_twist_between(const float* from, const float* to, float scale, float* twist) {
    // D = to * from^-1 = [R | t]; from is a rigid motion, so its inverse is [Rf^T | -Rf^T tf].
    float R[9], t[3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            R[i * 3 + j] = 0;
            for (int n = 0; n < 3; n++) R[i * 3 + j] += to[i * 4 + n] * from[j * 4 + n];
        }
    }
    for (int i = 0; i < 3; i++) {
        t[i] = to[i * 4 + 3];
        for (int j = 0; j < 3; j++) t[i] -= R[i * 3 + j] * from[j * 4 + 3];
    }
    const float cosine = std::clamp((R[0] + R[4] + R[8] - 1) / 2, -1.0f, 1.0f);
    const float angle = std::acos(cosine);
    const float w_scale = angle < 1e-4f ? 0.5f : angle / (2 * std::sin(angle));
    const float w[3] = {w_scale * (R[7] - R[5]), w_scale * (R[2] - R[6]), w_scale * (R[3] - R[1])};
    // v = J^-1 t, with J^-1 = I - K/2 + c K^2 for the rotation's cross matrix K.
    const float c = angle < 1e-4f
        ? 1.0f / 12
        : (1 - angle * std::sin(angle) / (2 * (1 - cosine))) / (angle * angle);
    const float wxt[3] = {w[1] * t[2] - w[2] * t[1], w[2] * t[0] - w[0] * t[2],
                          w[0] * t[1] - w[1] * t[0]};
    const float wxwxt[3] = {w[1] * wxt[2] - w[2] * wxt[1], w[2] * wxt[0] - w[0] * wxt[2],
                            w[0] * wxt[1] - w[1] * wxt[0]};
    for (int i = 0; i < 3; i++) {
        twist[i] = scale * w[i];
        twist[3 + i] = scale * (t[i] - 0.5f * wxt[i] + c * wxwxt[i]);
    }
}

bool _engine_motion_blur_forward(bool on, const std::string& primitive, int sh_degree,
                                 bool packed, int dist_type, bool normal,
                                 TorchTensorView cam_indices) {
    auto& mb = engine().motion_blur;
    mb.image = -1;
    if (!on || mb.sub_frames <= 0 || engine().camera.num != 1) return false;
    const int image = step_image(cam_indices);
    if (image < 0 || image >= mb.images) return false;
    if (dist_type != 0 || normal)
        throw std::runtime_error("motion blur: distortion and normal terms are not supported");
    // Neither path hands back a pose gradient.
    if (engine().optim.use_fused_proj_bwd_optim || engine().grad.quantize_grad)
        throw std::runtime_error("motion blur: needs use_fused_proj_bwd_optim off and "
                                 "quantization_level 0");

    mb.image = image;
    read_row(image);
    mb.primitive = primitive;
    mb.sh_degree = sh_degree;
    mb.packed = packed;
    mb.skip_depth = engine().fwd.skip_depth_pending;
    mb.tile_active = engine().fwd.tile_active;
    mb.outer_skip_grad_zero = engine().optim.skip_grad_zero;
    mb.grad.fill(0.0f);
    backend::memcpy_sync(mb.base.data(), engine().camera.viewmats.data_ptr(), sizeof(Pose),
                         backend::MemcpyKind::DeviceToHost);
    // Read and clear what the stages are armed with: the sub-poses render without them.
    engine().fwd.score_pending = false;
    const PixelFormat image_fmt = engine().fwd.image_fmt_pending;
    const bool ppisp_in_forward = engine().ppisp.forward_pending;
    const bool ppisp_after_encode = engine().ppisp.forward_pending_after_encode;
    engine().ppisp.forward_pending = false;
    engine().ppisp.forward_pending_after_encode = false;

    const int64_t H = engine().camera.height, W = engine().camera.width;
    bool has_depth = false;
    for (int k = 0; k < mb.sub_frames; k++) {
        render_sub_pose(k, mb.outer_skip_grad_zero || k > 0);
        const DeviceTensor3D<float3>& rgb = std::get<0>(engine().fwd.renders);
        const DeviceTensor3D<float>& depth = std::get<1>(engine().fwd.renders);
        if (k == 0) {
            has_depth = depth.data_ptr() != nullptr;
            mb.rgb.resize_dynamic(VramCategory::Image, "motion_blur.rgb", 1, H, W);
            mb.Ts.resize_dynamic(VramCategory::Image, "motion_blur.Ts", 1, H, W);
            mb.rgb.zero();
            mb.Ts.zero();
            mb.depth = DeviceTensor3D<float>();
            if (has_depth) {
                mb.depth.resize_dynamic(VramCategory::Image, "motion_blur.depth", 1, H, W);
                mb.depth.zero();
            }
        }
        add_into(rgb.data_ptr(), mb.rgb.data_ptr(), H * W * 3);
        add_into(engine().fwd.render_Ts.data_ptr(), mb.Ts.data_ptr(), H * W);
        if (has_depth) add_into(depth.data_ptr(), mb.depth.data_ptr(), H * W);
    }
    const float mean = 1.0f / (float)mb.sub_frames;
    if (mb.sub_frames > 1) {
        scale(mb.rgb.data_ptr(), H * W * 3, mean);
        scale(mb.Ts.data_ptr(), H * W, mean);
        if (has_depth) scale(mb.depth.data_ptr(), H * W, mean);
    }

    put_pose(mb.base);
    engine().optim.skip_grad_zero = mb.outer_skip_grad_zero;
    engine().fwd.renders = std::make_tuple(mb.rgb, mb.depth, DeviceTensor3D<float3>());
    engine().fwd.raw_rgb = mb.rgb;
    engine().fwd.raw_rgb16 = DeviceTensor3D<float3>();
    engine().fwd.render_Ts = mb.Ts;
    engine().fwd.image_fmt = image_fmt;
    engine().fwd.rgb_fmt = PixelFormat::F32;
    _engine_forward_image_tail(ppisp_in_forward, ppisp_after_encode);
    return true;
}

int _engine_motion_blur_begin_backward(TorchTensorView& v_rgb, TorchTensorView& v_depth,
                                       TorchTensorView& v_Ts) {
    auto& mb = engine().motion_blur;
    if (mb.image < 0) return 0;
    // The seeds move to buffers of their own, a sub-frame's share each: the forwards
    // below may reuse the loss's.
    const int64_t H = engine().camera.height, W = engine().camera.width;
    const float share = 1.0f / (float)mb.sub_frames;
    auto take = [&](TorchTensorView& seed, void* own, int64_t n) {
        backend::memset_sync(own, 0, (size_t)n * sizeof(float));
        add_into((const void*)std::get<0>(seed), own, n);
        scale(own, n, share);
        std::get<0>(seed) = (uint64_t)own;
    };
    mb.v_rgb.resize_dynamic(VramCategory::Image, "motion_blur.v_rgb", 1, H, W);
    take(v_rgb, mb.v_rgb.data_ptr(), H * W * 3);
    if (_tv_valid(v_Ts)) {
        mb.v_Ts.resize_dynamic(VramCategory::Image, "motion_blur.v_Ts", 1, H, W);
        take(v_Ts, mb.v_Ts.data_ptr(), H * W);
    }
    if (_tv_valid(v_depth)) {
        mb.v_depth.resize_dynamic(VramCategory::Image, "motion_blur.v_depth", 1, H, W);
        take(v_depth, mb.v_depth.data_ptr(), H * W);
    }
    mb.v_viewmats.resize_dynamic(VramCategory::Other, "motion_blur.v_viewmats", 1, 16);
    return mb.sub_frames;
}

DeviceTensor2D<float>* _engine_motion_blur_sub_forward(int k) {
    auto& mb = engine().motion_blur;
    render_sub_pose(k, true);
    engine().optim.skip_grad_zero = mb.outer_skip_grad_zero || k > 0;
    mb.v_viewmats.zero();
    return &mb.v_viewmats;
}

void _engine_motion_blur_take_grad(int k) {
    auto& mb = engine().motion_blur;
    Pose v_pose;
    backend::device_synchronize();
    backend::memcpy_sync(v_pose.data(), mb.v_viewmats.data_ptr(), sizeof(Pose),
                         backend::MemcpyKind::DeviceToHost);
    // The pose gradient onto the twist, by central differences of the sub-pose.
    const float s = sub_time(k, mb.sub_frames);
    for (int i = 0; i < kTwist; i++) {
        std::array<float, kTwist> up, down;
        std::copy(mb.row.begin(), mb.row.begin() + kTwist, up.begin());
        down = up;
        up[i] += kProbe;
        down[i] -= kProbe;
        const Pose a = sub_pose(up.data(), s, mb.base), b = sub_pose(down.data(), s, mb.base);
        for (int e = 0; e < 12; e++) mb.grad[i] += v_pose[e] * (a[e] - b[e]) / (2 * kProbe);
    }
}

void _engine_motion_blur_end_backward() {
    auto& mb = engine().motion_blur;
    put_pose(mb.base);
    engine().optim.skip_grad_zero = mb.outer_skip_grad_zero;
}

void _engine_motion_blur_update(float lr) {
    auto& mb = engine().motion_blur;
    const int image = mb.image;
    mb.image = -1;
    if (image < 0 || lr <= 0.0f) return;
    // Adam whose moments move only on a visit, so a rarely seen image keeps its own.
    auto& r = mb.row;
    const float visit = r[kVisits] += 1.0f;
    const float fix1 = 1 - std::pow(kBeta1, visit), fix2 = 1 - std::pow(kBeta2, visit);
    for (int i = 0; i < kTwist; i++) {
        const float g = mb.grad[i];
        if (!std::isfinite(g)) continue;
        r[kMoment1 + i] = kBeta1 * r[kMoment1 + i] + (1 - kBeta1) * g;
        r[kMoment2 + i] = kBeta2 * r[kMoment2 + i] + (1 - kBeta2) * g * g;
        r[i] -= lr * (r[kMoment1 + i] / fix1) / (std::sqrt(r[kMoment2 + i] / fix2) + kEps);
    }
    write_row(image);
}
