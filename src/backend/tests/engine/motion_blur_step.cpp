// A motion-blurred photo is the mean of its sub-poses: that mean meets the loss, and the twist behind it is learned back.
#include "engine/Engine.h"
#include "engine/EngineInternal.h"
#include "engine/EngineState.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <vector>

namespace {
constexpr int kSplats = 63, kWidth = 64, kHeight = 48, kSubFrames = 5;
using Twist = std::array<float, 6>;  // rotation, then translation, over the exposure
const Twist kPlanted = {0.0f, 0.0f, 0.04f, 0.12f, -0.05f, 0.0f};
const float kPose[16] = {1, 0, 0, 0.1f,  0, 1, 0, -0.05f,  0, 0, 1, 3.0f,  0, 0, 0, 1};
const float kLens[4] = {70, 70, 32, 24};

TorchTensorView view(const void* p, std::vector<int64_t> shape) {
    return TorchTensorView((uint64_t)p, 4u, std::move(shape));
}
const TorchTensorView kNone = view(nullptr, {0});

// exp(s * twist) * pose, on its own here so the engine's is checked against it.
std::array<float, 16> sub_pose(const Twist& t, float s) {
    const float w[3] = {s * t[0], s * t[1], s * t[2]}, v[3] = {s * t[3], s * t[4], s * t[5]};
    const float angle = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const float a = angle < 1e-6f ? 1.0f : std::sin(angle) / angle;
    const float b = angle < 1e-6f ? 0.5f : (1 - std::cos(angle)) / (angle * angle);
    const float c = angle < 1e-6f ? 1.0f / 6 : (angle - std::sin(angle)) / (angle * angle * angle);
    const float K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    float K2[9], R[9], J[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            K2[i * 3 + j] = 0;
            for (int k = 0; k < 3; k++) K2[i * 3 + j] += K[i * 3 + k] * K[k * 3 + j];
        }
    for (int i = 0; i < 9; i++) {
        const float eye = i % 4 == 0 ? 1.0f : 0.0f;
        R[i] = eye + a * K[i] + b * K2[i];
        J[i] = eye + b * K[i] + c * K2[i];
    }
    std::array<float, 16> out{};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 3; k++) out[i * 4 + j] += R[i * 3 + k] * kPose[k * 4 + j];
        for (int k = 0; k < 3; k++) out[i * 4 + 3] += J[i * 3 + k] * v[k];
    }
    out[15] = 1;
    return out;
}

void load_scene() {
    engine_reset();
    std::vector<float> means, quats, scales, opacities(kSplats, 2.0f), dc, sh(kSplats * 9, 0);
    for (int i = 0; i < kSplats; i++) {
        means.insert(means.end(), {0.3f * (i % 9) - 1.2f, 0.3f * (i / 9) - 0.9f, 0.2f * (i % 3)});
        quats.insert(quats.end(), {1, 0, 0, 0});
        scales.insert(scales.end(), {-2.6f, -2.4f, -2.8f});
        for (int c = 0; c < 3; c++) dc.push_back(0.9f * ((i * 7 + c * 3) % 5) - 0.6f);
    }
    set_data_3dgs(kSplats, view(means.data(), {kSplats, 3}), view(quats.data(), {kSplats, 4}),
        view(scales.data(), {kSplats, 3}), view(opacities.data(), {kSplats, 1}),
        view(dc.data(), {kSplats, 3}), view(sh.data(), {kSplats, 3, 3}), 0);
}

// The photo the planted twist would give: the mean of its sub-poses' sharp renders.
std::vector<float> blurred_photo() {
    load_scene();
    std::vector<float> photo((size_t)kHeight * kWidth * 3, 0), frame(photo.size());
    const std::vector<float> distortion(kCameraDistortionParams, 0);
    for (int k = 0; k < kSubFrames; k++) {
        const auto pose = sub_pose(kPlanted, (k + 0.5f) / kSubFrames - 0.5f);
        set_camera_params(kWidth, kHeight, "PINHOLE", "NONE", view(pose.data(), {1, 4, 4}),
            view(kLens, {1, 4}), view(distortion.data(), {1, kCameraDistortionParams}));
        forward_3dgs("3dgs", 0, false);
        engine_copy_render_to_host(view(frame.data(), {1, kHeight, kWidth, 3}), kNone, kNone,
                                   kNone, kNone);
        for (size_t i = 0; i < photo.size(); i++) photo[i] += frame[i] / kSubFrames;
    }
    return photo;
}

enum class Blur { Off, On };
struct Trained { std::vector<float> means; Twist twist{}; float first_loss = 0; };

Trained train(const std::vector<float>& photo, Blur blur, int sub_frames, Twist start,
              float splat_rate, float twist_rate, int steps) {
    load_scene();
    if (blur == Blur::On) engine_init_motion_blur(1, sub_frames, start.data());

    EngineStepConfig cfg{};
    cfg.optim.use_fused_proj_bwd_optim = false;
    cfg.optim.keep_fp32_geometry_grad = true;
    cfg.optim.sh_value_bits = 32;
    cfg.optim.sh_optim_bits = 32;
    cfg.optim.non_sh_optim_bits = 32;
    cfg.optim.lr_means = splat_rate;
    cfg.optim.lr_features_dc = 10 * splat_rate;
    cfg.loss.weights[(int)LossWeightIndex::RgbSupL1] = 1.0f;
    cfg.loss.num_loss_scales = 1;
    cfg.motion_blur.lr = twist_rate;
    cfg.densify.refine_start_iter = 1 << 20;
    cfg.densify.refine_every = 1 << 20;
    cfg.densify.max_screen_size = std::numeric_limits<float>::infinity();
    cfg.densify.max_world_size = std::numeric_limits<float>::infinity();

    const std::vector<float> distortion(kCameraDistortionParams, 0);
    const int32_t image = 0;
    Trained out;
    for (int step = 1; step <= steps; step++) {
        const auto losses = engine_train_step(step, 1000, "3dgs", 0, false, kWidth, kHeight,
            "PINHOLE", "NONE", view(kPose, {1, 4, 4}), view(kLens, {1, 4}),
            view(distortion.data(), {1, kCameraDistortionParams}),
            view(photo.data(), {1, kHeight, kWidth, 3}), kNone, kNone, kNone,
            view(&image, {1, 1}), cfg);
        // A step hands back the losses of the one before it.
        if (step == 2) out.first_loss = losses.at("rgb_loss");
    }
    backend::device_synchronize();
    out.means.resize((size_t)kSplats * 3);
    backend::memcpy_sync(out.means.data(), engine().world.means.data_ptr(),
                         out.means.size() * sizeof(float), backend::MemcpyKind::DeviceToHost);
    if (blur == Blur::On) engine_copy_motion_twists(out.twist.data());
    return out;
}

float distance(const Twist& a, const Twist& b) {
    float sum = 0;
    for (int i = 0; i < 6; i++) sum += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(sum);
}

// One sub-frame at rest is the step without the model.
bool one_frame_is_plain(const std::vector<float>& photo) {
    const Trained plain = train(photo, Blur::Off, 1, {}, 1e-3f, 0, 3);
    const Trained one = train(photo, Blur::On, 1, {}, 1e-3f, 0, 3);
    float apart = 0, moved = 0;
    const Trained rest = train(photo, Blur::Off, 1, {}, 0, 0, 1);
    for (size_t i = 0; i < plain.means.size(); i++) {
        apart = std::max(apart, std::fabs(plain.means[i] - one.means[i]));
        moved = std::max(moved, std::fabs(plain.means[i] - rest.means[i]));
    }
    const bool ok = moved > 1e-3f && apart < 1e-5f;
    std::printf("%s one sub-frame: splats moved %.4f, within %.2g of the plain step\n",
                ok ? "ok" : "FAIL", moved, apart);
    return ok;
}

// The right twist renders the blurred photo; no twist does not.
bool mean_meets_photo(const std::vector<float>& photo) {
    const float sharp = train(photo, Blur::On, kSubFrames, {}, 0, 0, 2).first_loss;
    const float blurred = train(photo, Blur::On, kSubFrames, kPlanted, 0, 0, 2).first_loss;
    const bool ok = sharp > 1e-3f && blurred < 1e-2f * sharp;
    std::printf("%s mean of sub-poses: loss %.2g with the twist, %.2g without\n",
                ok ? "ok" : "FAIL", blurred, sharp);
    return ok;
}

// From 40 % of the planted twist, with the splats held, the twist is learned back.
bool twist_is_recovered(const std::vector<float>& photo) {
    Twist start;
    for (int i = 0; i < 6; i++) start[i] = 0.4f * kPlanted[i];
    const Trained learned = train(photo, Blur::On, kSubFrames, start, 0, 2e-3f, 300);
    const float before = distance(start, kPlanted), after = distance(learned.twist, kPlanted);
    const bool ok = std::isfinite(after) && after < 0.25f * before;
    std::printf("%s twist: %.4f from the planted one, %.4f at the start\n",
                ok ? "ok" : "FAIL", after, before);
    return ok;
}

// The twist read off two poses is the one that carries the first to the second.
bool twist_between_poses() {
    const auto moved = sub_pose(kPlanted, 1.0f);
    Twist read;
    engine_motion_twist_between(kPose, moved.data(), 1.0f, read.data());
    const float apart = distance(read, kPlanted);
    const bool ok = apart < 1e-5f;
    std::printf("%s twist between poses: within %.2g of the planted one\n", ok ? "ok" : "FAIL", apart);
    return ok;
}
// A full checkpoint keeps the learned twists and their Adam moments: training on
// after a resume continues exactly where the saved run would have.
bool twists_survive_checkpoint(const std::vector<float>& photo) {
    Twist start;
    for (int i = 0; i < 6; i++) start[i] = 0.4f * kPlanted[i];
    const Trained learned = train(photo, Blur::On, kSubFrames, start, 0, 2e-3f, 20);
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "ss_motion_blur_ckpt";
    std::filesystem::remove_all(dir);
    engine_ensure_optim_state(32, 32, 32, false);
    engine_save_checkpoint(dir.string(), true, 20);

    load_scene();
    engine_ensure_optim_state(32, 32, 32, false);
    engine_init_motion_blur(1, kSubFrames, nullptr);
    const int step = engine_load_checkpoint((dir / "state.tar").string());
    Twist back{};
    engine_copy_motion_twists(back.data());
    std::filesystem::remove_all(dir);
    const float apart = distance(back, learned.twist);
    const bool ok = step == 20 && apart < 1e-7f && distance(back, start) > 1e-4f;
    std::printf("%s checkpoint: twist back within %.2g of the saved one\n", ok ? "ok" : "FAIL", apart);
    return ok;
}
}  // namespace

int main() {
    const std::vector<float> photo = blurred_photo();
    bool ok = twist_between_poses();
    ok &= one_frame_is_plain(photo);
    ok &= mean_meets_photo(photo);
    ok &= twist_is_recovered(photo);
    ok &= twists_survive_checkpoint(photo);
    engine_reset();
    if (const char* error = backend::last_error()) { std::fprintf(stderr, "%s\n", error); ok = false; }
    return ok ? 0 : 1;
}
