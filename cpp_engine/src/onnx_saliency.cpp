#include "onnx_saliency.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>

namespace neurofuzz {

namespace {

OnnxSaliencyEngine& global_saliency_engine() {
    static OnnxSaliencyEngine engine;
    return engine;
}

inline float safe_abs(float v) noexcept {
    return std::isnan(v) ? 0.0f : std::fabs(v);
}

} // namespace

OnnxSaliencyEngine::OnnxSaliencyEngine()
    : env_(ORT_LOGGING_LEVEL_WARNING, "neurofuzz_reflex"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      session_(nullptr) {}

int32_t OnnxSaliencyEngine::load(const char* model_path) noexcept {
    if (model_path == nullptr || model_path[0] == '\0') {
        return -1;
    }

    try {
        std::lock_guard<std::mutex> lock(mutex_);

        Ort::SessionOptions session_options;
        // Single-threaded CPU execution so inference never starves the fuzzer loop.
        session_options.SetIntraOpNumThreads(1);
        session_options.SetInterOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        auto new_session = std::make_unique<Ort::Session>(env_, model_path, session_options);
        session_ = std::move(new_session);
        return 0;
    } catch (const Ort::Exception&) {
        return -1;
    } catch (...) {
        return -1;
    }
}

int32_t OnnxSaliencyEngine::compute_top32(
    const uint8_t* input_data,
    size_t input_len,
    NfSaliencyDirective* out_directives
) noexcept {
    if (out_directives == nullptr) {
        return -1;
    }
    if (input_len > 0 && input_data == nullptr) {
        return -1;
    }

    try {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!session_) {
            return -1;
        }

        // Normalize up to 1024 input bytes into [0.0, 1.0], right-padded with 0.0f.
        std::array<float, kInputLen> input_buf{};
        const size_t copy_len = std::min(input_len, kInputLen);
        for (size_t i = 0; i < copy_len; ++i) {
            input_buf[i] = static_cast<float>(input_data[i]) / 255.0f;
        }

        const std::array<int64_t, 2> input_shape{1, static_cast<int64_t>(kInputLen)};
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_,
            input_buf.data(),
            input_buf.size(),
            input_shape.data(),
            input_shape.size()
        );

        constexpr std::array<const char*, 1> input_names{"input_bytes"};
        constexpr std::array<const char*, 1> output_names{"input_grads"};

        auto outputs = session_->Run(
            Ort::RunOptions{nullptr},
            input_names.data(),
            &input_tensor,
            input_names.size(),
            output_names.data(),
            output_names.size()
        );

        if (outputs.size() != 1 || !outputs[0].IsTensor()) {
            return -1;
        }

        const auto type_info = outputs[0].GetTensorTypeAndShapeInfo();
        if (type_info.GetElementCount() != kInputLen) {
            return -1;
        }

        const float* grads = outputs[0].GetTensorData<float>();
        if (grads == nullptr) {
            return -1;
        }

        // Restrict saliency selection strictly to real in-bounds seed bytes when input_len > 0
        // so zero-padded tail positions never crowd out valid mutation offsets.
        const size_t active_len = (copy_len > 0) ? copy_len : kInputLen;
        const size_t sort_k = std::min(kTopK, active_len);

        std::array<uint16_t, kInputLen> indices{};
        std::iota(
            indices.begin(),
            indices.begin() + static_cast<std::ptrdiff_t>(active_len),
            static_cast<uint16_t>(0)
        );

        std::partial_sort(
            indices.begin(),
            indices.begin() + static_cast<std::ptrdiff_t>(sort_k),
            indices.begin() + static_cast<std::ptrdiff_t>(active_len),
            [grads](uint16_t a, uint16_t b) {
                const float ga = safe_abs(grads[a]);
                const float gb = safe_abs(grads[b]);
                if (ga != gb) {
                    return ga > gb;
                }
                return a < b;
            }
        );

        for (size_t i = 0; i < kTopK; ++i) {
            const uint16_t offset = indices[i % sort_k];
            out_directives[i].byte_offset = offset;
            out_directives[i].direction = (grads[offset] >= 0.0f) ? int8_t{1} : int8_t{-1};
            out_directives[i].reserved = 0;
        }

        return static_cast<int32_t>(kTopK);
    } catch (const Ort::Exception&) {
        return -1;
    } catch (...) {
        return -1;
    }
}

void OnnxSaliencyEngine::unload() noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        session_.reset();
    } catch (...) {
        // Never allow exceptions to unwind across extern "C".
    }
}

} // namespace neurofuzz

extern "C" {

int32_t nf_onnx_load(const char* model_path) {
    return neurofuzz::global_saliency_engine().load(model_path);
}

int32_t nf_onnx_top32_saliency(
    const uint8_t* input_data,
    size_t input_len,
    NfSaliencyDirective* out_directives
) {
    return neurofuzz::global_saliency_engine().compute_top32(
        input_data,
        input_len,
        out_directives
    );
}

void nf_onnx_unload(void) {
    neurofuzz::global_saliency_engine().unload();
}

} // extern "C"
