#include "strata/core/native_head.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>

#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>

#include <cstdlib>


#include <thread>

namespace {

bool env_non_zero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0' && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0;
}

int parse_head_dec_quant(const char* v) {
    if (v == nullptr || v[0] == '\0') return -1;
    if (std::strcmp(v, "q4_0") == 0 || std::strcmp(v, "Q4_0") == 0 || std::strcmp(v, "2") == 0) return 2;
    if (std::strcmp(v, "q5_0") == 0 || std::strcmp(v, "Q5_0") == 0 || std::strcmp(v, "6") == 0) return 6;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "none") == 0 || std::strcmp(v, "off") == 0) return 0;
    return -1;
}

int head_dec_target_type() {
    if (!env_non_zero("STRATA_DENSE_DEC_HEAD")) return 0;
    const int hq = parse_head_dec_quant(std::getenv("STRATA_HEAD_DEC_QUANT"));
    if (hq >= 0) return hq;
    const int dq = parse_head_dec_quant(std::getenv("STRATA_DENSE_DEC_QUANT"));
    if (dq >= 0) return dq;
    return 2;   // default Q4_0 when STRATA_DENSE_DEC_HEAD=1 is enabled without a quant override
}

uint16_t head_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

inline void head_write_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) ((v >> 8) & 0xffu);
}

inline void head_write_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) ((v >> 8) & 0xffu);
    p[2] = (uint8_t) ((v >> 16) & 0xffu);
    p[3] = (uint8_t) ((v >> 24) & 0xffu);
}

void quantize_head_row_q4_0(const float* x, uint8_t* out, int64_t ne0) {
    const int64_t nb = ne0 / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j], av = std::fabs(v);
            if (amax < av) { amax = av; max = v; }
        }
        const float d = max / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out + b * 18;
        head_write_le16(o, head_half_bits(d));
        uint8_t* qs = o + 2;
        for (int j = 0; j < 16; ++j) {
            const int xi0 = (std::max)(0, (std::min)(15, (int) (xb[j] * id + 8.5f)));
            const int xi1 = (std::max)(0, (std::min)(15, (int) (xb[j + 16] * id + 8.5f)));
            qs[j] = (uint8_t) (xi0 | (xi1 << 4));
        }
    }
}

void quantize_head_row_q5_0(const float* x, uint8_t* out, int64_t ne0) {
    const int64_t nb = ne0 / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = xb[j], av = std::fabs(v);
            if (amax < av) { amax = av; max = v; }
        }
        const float d = max / -16.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out + b * 22;
        head_write_le16(o, head_half_bits(d));
        uint32_t qh = 0;
        uint8_t* qs = o + 6;
        for (int j = 0; j < 16; ++j) {
            const int xi0 = (std::max)(0, (std::min)(31, (int) (xb[j] * id + 16.5f)));
            const int xi1 = (std::max)(0, (std::min)(31, (int) (xb[j + 16] * id + 16.5f)));
            qs[j] = (uint8_t) ((xi0 & 0x0f) | ((xi1 & 0x0f) << 4));
            qh |= ((uint32_t) (xi0 & 0x10) >> 4) << j;
            qh |= ((uint32_t) (xi1 & 0x10) >> 4) << (j + 16);
        }
        head_write_le32(o + 2, qh);
    }
}

std::vector<uint8_t> quantize_head_for_decode(const void* src, int src_type, int dec_type,
                                              int64_t ne0, int64_t ne1) {
    const uint64_t dst_row_bytes = (uint64_t) (ne0 / 32) * (uint64_t) (dec_type == 2 ? 18 : 22);
    const uint64_t src_row_bytes = (uint64_t) strata::kernels::native_mmvq_weight_bytes(src_type, (int) ne0, 1);
    std::vector<uint8_t> out((size_t) (dst_row_bytes * (uint64_t) ne1));
    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    auto work = [&](int64_t r0, int64_t r1) {
        std::vector<float> row_f32((size_t) ne0);
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t* srow = src_bytes + (size_t) r * (size_t) src_row_bytes;
            if (src_type == 8) {
                const int64_t nb = ne0 / 32;
                for (int64_t b = 0; b < nb; ++b) strata::dequantize_q8_0(srow + b * 34, row_f32.data() + b * 32);
            } else if (src_type == 12) {
                const int64_t nsb = ne0 / 256;
                for (int64_t sb = 0; sb < nsb; ++sb) strata::dequantize_q4_K(srow + sb * 144, row_f32.data() + sb * 256);
            } else if (src_type == 13) {
                const int64_t nsb = ne0 / 256;
                for (int64_t sb = 0; sb < nsb; ++sb) strata::dequantize_q5_K(srow + sb * 176, row_f32.data() + sb * 256);
            } else {
                const int64_t nsb = ne0 / 256;
                for (int64_t sb = 0; sb < nsb; ++sb) strata::dequantize_q6_K(srow + sb * 210, row_f32.data() + sb * 256);
            }
            uint8_t* drow = out.data() + (size_t) r * (size_t) dst_row_bytes;
            if (dec_type == 2) quantize_head_row_q4_0(row_f32.data(), drow, ne0);
            else quantize_head_row_q5_0(row_f32.data(), drow, ne0);
        }
    };
    const unsigned nt = (std::min)(16u, (std::max)(1u, std::thread::hardware_concurrency()));
    if (nt <= 1 || ne1 < 16) {
        work(0, ne1);
        return out;
    }
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (unsigned i = 0; i < nt; ++i) {
        const int64_t r0 = ne1 * (int64_t) i / (int64_t) nt;
        const int64_t r1 = ne1 * (int64_t) (i + 1) / (int64_t) nt;
        if (r0 < r1) pool.emplace_back(work, r0, r1);
    }
    for (auto& th : pool) th.join();
    return out;
}

}  // namespace





namespace strata::core {

NativeHead::~NativeHead() {
    unload();
}

void NativeHead::unload() {
    if (weights_) strata::kernels::native_q6_k_unpack(weights_);
    if (dec_weights_) cudaFree(dec_weights_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
    scratch_ = nullptr;
    weights_ = nullptr;
    dec_weights_ = nullptr;
    dec_bytes_ = 0;
    dec_type_ = -1;
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const strata::GgufModel model(shards);
        err = strata::check_engine_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const strata::TensorInfo* tensor = model.find("output.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!tensor || !strata::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = strata::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, strata::kernels::native_q8_1_bytes((int) n_in, 1));
        strata::platform::advise_willneed(gguf.tensor_data(*tensor), bytes);
        if (status == cudaSuccess)
            status = cudaMemcpy(weights, gguf.tensor_data(*tensor), bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        weights_ = weights;
        { int d = -1; if (cudaGetDevice(&d) == cudaSuccess) device_ = d; }
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        const int dec_target = head_dec_target_type();
        if (dec_target != 0 && (type_ == 14 || type_ == 13 || type_ == 12 || type_ == 8)) {
            const uint64_t dec_bytes = strata::kernels::native_mmvq_weight_bytes(dec_target, n_in_, n_out_);
            const std::vector<uint8_t> dec_host =
                quantize_head_for_decode(gguf.tensor_data(*tensor), type_, dec_target, n_in_, n_out_);
            void* dec_weights = nullptr;
            cudaError_t dec_status = cudaMalloc(&dec_weights, dec_bytes);
            if (dec_status == cudaSuccess)
                dec_status = cudaMemcpy(dec_weights, dec_host.data(), dec_bytes, cudaMemcpyHostToDevice);
            if (dec_status != cudaSuccess) {
                if (dec_weights) cudaFree(dec_weights);
                unload();
                err = std::string("native head decode quant upload: ") + cudaGetErrorString(dec_status);
                return false;
            }
            dec_weights_ = dec_weights;
            dec_bytes_ = dec_bytes;
            dec_type_ = dec_target;
            std::fprintf(stderr, "native head: STRATA_DENSE_DEC_HEAD=1 quantized decode head to %s (%.1f MiB, replaces %.1f MiB read)\n",
                         dec_target == 2 ? "q4_0" : "q5_0", dec_bytes / 1048576.0, bytes / 1048576.0);
        }
        if (!dec_weights_ && type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
            strata::kernels::native_q6_k_pack(weights_, n_in_, n_out_, "output head");
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (type_ == 13) {
            strata::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            strata::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            strata::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ plan v0.3 P6: THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err) {
    try {
        const strata::GgufModel model(shards);
        // --embd-gguf's one-tensor file (tools/embd_bf16_pack.py) says "strata-embd": only its tensor is checked
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        err = arch != nullptr && arch->s == "strata-embd" ? std::string() : strata::check_engine_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const strata::TensorInfo* t = model.find("token_embd.weight", &at);
        const strata::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !strata::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = strata::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || strata::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        strata::platform::advise_willneed(gguf.tensor_data(*t), bytes_);   // copied out of the mapping below
        cudaError_t host_err = cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable);
        if (host_err != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (d) cudaFree(d);
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB: " +
                      cudaGetErrorString(host_err) + ", nor place it in VRAM";
                return false;
            }
            std::fprintf(stderr, "strata: native embedding: cannot pin %llu MiB, kept in VRAM instead\n",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            std::memcpy(host_, gguf.tensor_data(*t), bytes_);
            void* d = nullptr;
#if defined(STRATA_USE_HIP)
            // #325: the Windows HIP stack can refuse the device alias of a mapped allocation (and, when it gives
            // one, it is the host address itself - unified addressing; kernels read it correctly there, a
            // device-to-device copy into it does not land: tests/hip/mapped_alias). The table is only gathered from,
            // so without an alias it goes into VRAM like the unpinnable case above, instead of failing the start.
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess || d == nullptr) {
                cudaGetLastError();
                d = nullptr;
                if (cudaMalloc(&d, bytes_) != cudaSuccess ||
                    cudaMemcpy(d, gguf.tensor_data(*t), bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
                    if (d) cudaFree(d);
                    cudaGetLastError();
                    err = "native embedding: no device alias for the mapped table, and no VRAM to copy it into";
                    return false;
                }
                cudaFreeHost(host_);   // the destructor frees dev_ when host_ is null
                host_ = nullptr;
                std::fprintf(stderr, "strata: native embedding: no device alias for the mapped table, kept in VRAM\n");
            }
#else
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
#endif
            dev_ = d;
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    strata::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    strata::kernels::iq_dequant_f32(type_, (const uint8_t*) dev_ + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace strata::core
