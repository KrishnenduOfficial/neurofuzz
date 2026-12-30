#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "vendor/png.h"

namespace {

constexpr png_uint_32 kMaxDimension = 256;
constexpr size_t kMaxRowBytes = 65536;

struct MemReader {
    const uint8_t* data;
    size_t len;
    size_t offset;
};

void nf_png_read_from_mem(png_structp png_ptr, png_bytep out, png_size_t count) {
    auto* reader = static_cast<MemReader*>(png_get_io_ptr(png_ptr));
    if (reader == nullptr || count > reader->len - reader->offset) {
        png_error(png_ptr, "unexpected EOF");
        return;
    }
    std::memcpy(out, reader->data + reader->offset, count);
    reader->offset += count;
}

void nf_png_silent_error(png_structp png_ptr, png_const_charp /*msg*/) {
    png_longjmp(png_ptr, 1);
}

void nf_png_silent_warning(png_structp /*png_ptr*/, png_const_charp /*msg*/) {
    // Suppress stderr warning flood during high-throughput fuzzing.
}

} // namespace

extern "C" int nf_target_fuzz_one(const uint8_t* data, size_t len) {
    if (data == nullptr || len < 8) {
        return 0;
    }
    if (png_sig_cmp(data, 0, 8) != 0) {
        return 0;
    }

    png_structp png_ptr = png_create_read_struct(
        PNG_LIBPNG_VER_STRING,
        nullptr,
        nf_png_silent_error,
        nf_png_silent_warning
    );
    if (png_ptr == nullptr) {
        return 0;
    }

    png_infop info_ptr = png_create_info_struct(png_ptr);
    if (info_ptr == nullptr) {
        png_destroy_read_struct(&png_ptr, nullptr, nullptr);
        return 0;
    }

    // Install setjmp error handler so malformed PNG streams return cleanly instead of abort().
    if (setjmp(png_jmpbuf(png_ptr)) != 0) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        return 0;
    }

    // Cap dimensions and memory inside libpng to stay well under the 2 GB laptop RAM budget.
    png_set_user_limits(png_ptr, kMaxDimension, kMaxDimension);

    MemReader reader{data, len, 8};
    png_set_read_fn(png_ptr, &reader, nf_png_read_from_mem);
    png_set_sig_bytes(png_ptr, 8);

    png_read_info(png_ptr, info_ptr);

    png_uint_32 width = 0;
    png_uint_32 height = 0;
    int bit_depth = 0;
    int color_type = 0;
    png_get_IHDR(
        png_ptr,
        info_ptr,
        &width,
        &height,
        &bit_depth,
        &color_type,
        nullptr,
        nullptr,
        nullptr
    );

    if (width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension) {
        png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
        return 0;
    }

    if (color_type == PNG_COLOR_TYPE_PALETTE) {
        png_set_palette_to_rgb(png_ptr);
    }
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) {
        png_set_expand_gray_1_2_4_to_8(png_ptr);
    }
    if (png_get_valid(png_ptr, info_ptr, PNG_INFO_tRNS) != 0) {
        png_set_tRNS_to_alpha(png_ptr);
    }

    const int passes = png_set_interlace_handling(png_ptr);
    png_read_update_info(png_ptr, info_ptr);

    const size_t rowbytes = png_get_rowbytes(png_ptr, info_ptr);
    if (rowbytes > 0 && rowbytes <= kMaxRowBytes) {
        // Static row buffer avoids heap allocations that longjmp could leak.
        static png_byte row_buf[kMaxRowBytes];
        for (int p = 0; p < passes; ++p) {
            for (png_uint_32 y = 0; y < height; ++y) {
                png_read_row(png_ptr, row_buf, nullptr);
            }
        }
        png_read_end(png_ptr, nullptr);
    }

    png_destroy_read_struct(&png_ptr, &info_ptr, nullptr);
    return 0;
}
