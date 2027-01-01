#include <cstddef>
#include <cstdint>

extern "C" {

int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);
__attribute__((weak)) int LLVMFuzzerInitialize(int* argc, char*** argv);

int nf_target_fuzz_one(const uint8_t* data, size_t len) {
    static bool initialized = false;
    if (!initialized) {
        initialized = true;
        if (LLVMFuzzerInitialize != nullptr) {
            int argc = 1;
            static char prog[] = "neurofuzz";
            char* argv_arr[2] = {prog, nullptr};
            char** argv = argv_arr;
            LLVMFuzzerInitialize(&argc, &argv);
        }
    }
    return LLVMFuzzerTestOneInput(data, len);
}

} // extern "C"
