#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include <onnxruntime_cxx_api.h>

#include "neurofuzz_ffi.h"

namespace neurofuzz {

class OnnxSaliencyEngine {
public:
    static constexpr size_t kInputLen = 1024;
    static constexpr size_t kTopK = 32;

    OnnxSaliencyEngine();
    ~OnnxSaliencyEngine() = default;

    OnnxSaliencyEngine(const OnnxSaliencyEngine&) = delete;
    OnnxSaliencyEngine& operator=(const OnnxSaliencyEngine&) = delete;

    // Loads a combined forward+gradient reflex.onnx model for single-threaded CPU inference.
    // Returns 0 on success, -1 on failure (never throws).
    int32_t load(const char* model_path) noexcept;

    // Runs inference on up to 1024 bytes and writes top-32 saliency directives sorted by
    // descending |grad|. Returns 32 on success, -1 on error (never throws).
    int32_t compute_top32(
        const uint8_t* input_data,
        size_t input_len,
        NfSaliencyDirective* out_directives
    ) noexcept;

    // Releases the active Ort::Session cleanly (never throws).
    void unload() noexcept;

private:
    std::mutex mutex_;
    // Declaration order guarantees session_ is destroyed before memory_info_ and env_.
    Ort::Env env_;
    Ort::MemoryInfo memory_info_;
    std::unique_ptr<Ort::Session> session_;
};

} // namespace neurofuzz
