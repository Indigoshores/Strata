// src/core/dflash.cpp - opt-in DFlash 2 parallel diffusion drafter.
#include "strata/core/dflash.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifndef cudaStreamCaptureModeGlobal
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#endif

namespace strata::core {
namespace {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    if (exp == 0) {
        if (mant == 0) {
            float f = 0.0f;
            std::memcpy(&f, &sign, 4);
            return f;
        }
        while (!(mant & 0x0400)) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400;
    } else if (exp == 31) {
        exp = 255;
    } else {
        exp = exp + (127 - 15);
    }
    uint32_t u = sign | (exp << 23) | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

DFlashDrafter::~DFlashDrafter() {
    unload();
}

void DFlashDrafter::unload() {
    OnDevice od(device_);
    for (void* p : owned_allocs_) {
        if (p) cudaFree(p);
    }
    owned_allocs_.clear();
    ring_k_.clear();
    ring_v_.clear();
    layers_.clear();

    w_fc_ = nullptr;
    w_fc_norm_ = nullptr;
    w_out_norm_ = nullptr;
    w_sel_hidden_ = nullptr;
    w_sel_pred_ = nullptr;
    w_sel_succ_ = nullptr;

    d_prefill_feat_ = nullptr;
    d_verify_feat_ = nullptr;
    d_inject_h_ = nullptr;
    d_inject_norm_ = nullptr;
    d_inject_k_ = nullptr;
    d_inject_v_ = nullptr;
    d_q8_scratch_ = nullptr;

    d_tokens_ = nullptr;
    d_hidden_ = nullptr;
    d_normed_ = nullptr;
    d_conv_coeff_ = nullptr;
    d_conv_out_ = nullptr;
    d_q_ = nullptr;
    d_k_ = nullptr;
    d_v_ = nullptr;
    d_attn_out_ = nullptr;
    d_proj_out_ = nullptr;
    d_gate_ = nullptr;
    d_up_ = nullptr;
    d_sel_h_ = nullptr;
    d_logits_ = nullptr;
    d_part_scores_ = nullptr;
    d_part_ids_ = nullptr;
    d_uniforms_ = nullptr;
    d_out_tokens_ = nullptr;
    d_out_conf_ = nullptr;

    if (graph_exec_) {
        cudaGraphExecDestroy((cudaGraphExec_t) graph_exec_);
        graph_exec_ = nullptr;
    }
    graph_captured_ = false;
    graph_block_count_ = 0;

    if (h_params_pinned_) {
        cudaFreeHost(h_params_pinned_);
        h_params_pinned_ = nullptr;
    }
    d_params_ = nullptr;

    if (sync_ev_) {
        cudaEventDestroy((cudaEvent_t) sync_ev_);
        sync_ev_ = nullptr;
    }
    if (stream_) {
        cudaStreamDestroy((cudaStream_t) stream_);
        stream_ = nullptr;
    }

    loaded_ = false;
    vram_bytes_ = 0;
    valid_begin_ = 0;
    valid_end_ = 0;
    prompt_end_ = 0;
}

uint64_t DFlashDrafter::bind_bytes(int64_t n_vocab) const {
    return (uint64_t) kernels::native_q8_1_bytes(n_embd_, max_t_) + (uint64_t) max_t_ * n_vocab * sizeof(float);
}

bool DFlashDrafter::load(const std::string& gguf_path, const ModelGeometry& g, int max_t, std::string& err) {
    if (loaded_) {
        err = "dflash drafter is already loaded";
        return false;
    }
    cudaGetDevice(&device_);
    OnDevice od(device_);

    try {
        GgufFile reader(gguf_path);
        const auto* arch_meta = reader.get("general.architecture");
        if (!arch_meta || arch_meta->s != "dflash") {
            err = "dflash: expected general.architecture == 'dflash'";
            return false;
        }

        auto get_u32 = [&](const std::string& k, uint32_t def_val) -> uint32_t {
            const auto* m = reader.get(k);
            if (!m) return def_val;
            return (uint32_t) m->u;
        };
        auto get_f32 = [&](const std::string& k, float def_val) -> float {
            const auto* m = reader.get(k);
            if (!m) return def_val;
            return (float) m->num();
        };

        n_embd_ = (int) get_u32("dflash.embedding_length", 2560);
        n_ff_ = (int) get_u32("dflash.feed_forward_length", 7680);
        n_q_heads_ = (int) get_u32("dflash.attention.head_count", 32);
        n_kv_heads_ = (int) get_u32("dflash.attention.head_count_kv", 8);
        head_dim_ = (int) get_u32("dflash.attention.key_length", 128);
        n_layers_ = (int) get_u32("dflash.block_count", 5);
        block_size_ = (int) get_u32("dflash.block_size", 8);
        conv_kernel_ = (int) get_u32("dflash.conv_kernel_size", 2);
        conv_group_ = (int) get_u32("dflash.conv_group_size", 16);
        selector_rank_ = (int) get_u32("dflash.selector_rank", 256);
        selector_top_k_ = (int) get_u32("dflash.selector_top_k", 16);
        sliding_window_ = (int) get_u32("dflash.attention.sliding_window", 2048);
        if (const char* env_sw = std::getenv("STRATA_DFLASH_WINDOW")) {
            int sw = std::atoi(env_sw);
            if (sw > 0) sliding_window_ = sw;
        }
        mask_token_id_ = (int32_t) get_u32("tokenizer.ggml.mask_token_id", 248077);
        rope_theta_ = get_f32("dflash.rope.freq_base", 10000.0f);

        const auto* rot_meta = reader.get("dflash.rope.dimension_count");
        if (rot_meta) {
            rotary_dim_ = (int) rot_meta->u;
        } else {
            const auto* sec_meta = reader.get("dflash.rope.dimension_sections");
            if (sec_meta && !sec_meta->items.empty()) {
                rotary_dim_ = (int) (sec_meta->items[0].u * 2);
            } else {
                rotary_dim_ = head_dim_;
            }
        }

        const auto* tl_meta = reader.get("dflash.target_layers");
        if (!tl_meta || tl_meta->items.empty()) {
            err = "dflash: missing or empty 'dflash.target_layers'";
            return false;
        }
        target_layers_.clear();
        for (const auto& item : tl_meta->items) {
            uint64_t v = item.u;
            if (v == 0) {
                err = "dflash: target layer index must be >= 1";
                return false;
            }
            target_layers_.push_back((int)(v - 1));
        }

        const auto* pred_info = reader.find("selector_predecessor.weight");
        if (pred_info) {
            vocab_size_ = (int) (pred_info->elements() / selector_rank_);
        }

        max_t_ = max_t > 0 ? std::min(max_t, block_size_) : block_size_;

        if (cudaStreamCreate((cudaStream_t*) &stream_) != cudaSuccess) {
            err = "dflash: failed to create stream";
            return false;
        }
        if (cudaEventCreateWithFlags((cudaEvent_t*) &sync_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash: failed to create event";
            return false;
        }

        auto upload_matrix = [&](const std::string& name, void** dev_ptr, int* type_out) -> bool {
            const auto* info = reader.find(name);
            if (!info) {
                err = "dflash: missing tensor '" + name + "'";
                return false;
            }
            int elems = 1, bytes = 4;
            if (!block_geometry(info->type, elems, bytes)) {
                err = "dflash: unsupported format for '" + name + "'";
                return false;
            }
            uint64_t n_blocks = (info->elements() + elems - 1) / elems;
            uint64_t total_bytes = n_blocks * bytes;
            if (cudaMalloc(dev_ptr, total_bytes) != cudaSuccess) {
                err = "dflash: OOM allocating tensor '" + name + "'";
                return false;
            }
            owned_allocs_.push_back(*dev_ptr);
            vram_bytes_ += total_bytes;
            if (type_out) *type_out = (int) info->type;
            if (cudaMemcpyAsync(*dev_ptr, reader.tensor_data(*info), total_bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream_) != cudaSuccess) {
                err = "dflash: failed to upload '" + name + "'";
                return false;
            }
            return true;
        };

        auto upload_vector_f32 = [&](const std::string& name, void** dev_ptr) -> bool {
            const auto* info = reader.find(name);
            if (!info) {
                err = "dflash: missing vector tensor '" + name + "'";
                return false;
            }
            uint64_t total_elems = info->elements();
            uint64_t total_bytes = total_elems * sizeof(float);
            if (cudaMalloc(dev_ptr, total_bytes) != cudaSuccess) {
                err = "dflash: OOM allocating vector '" + name + "'";
                return false;
            }
            owned_allocs_.push_back(*dev_ptr);
            vram_bytes_ += total_bytes;

            if (info->type == 0) {
                if (cudaMemcpyAsync(*dev_ptr, reader.tensor_data(*info), total_bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream_) != cudaSuccess) {
                    err = "dflash: failed to upload '" + name + "'";
                    return false;
                }
            } else if (info->type == 1 || info->type == 30) {
                std::vector<float> f32(total_elems);
                const uint16_t* u16 = (const uint16_t*) reader.tensor_data(*info);
                if (info->type == 30) {
                    for (uint64_t i = 0; i < total_elems; ++i) f32[i] = bf16_to_f32(u16[i]);
                } else {
                    for (uint64_t i = 0; i < total_elems; ++i) f32[i] = f16_to_f32(u16[i]);
                }
                if (cudaMemcpyAsync(*dev_ptr, f32.data(), total_bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream_) != cudaSuccess) {
                    err = "dflash: failed to upload '" + name + "'";
                    return false;
                }
            } else {
                err = "dflash: unsupported vector format for '" + name + "'";
                return false;
            }
            return true;
        };

        if (!upload_matrix("fc.weight", &w_fc_, &w_fc_type_)) return false;
        if (!upload_vector_f32("enc.output_norm.weight", &w_fc_norm_)) return false;
        if (!upload_vector_f32("output_norm.weight", &w_out_norm_)) return false;
        if (!upload_matrix("selector_hidden.weight", &w_sel_hidden_, &w_sel_hidden_type_)) return false;
        if (!upload_matrix("selector_predecessor.weight", &w_sel_pred_, &w_sel_pred_type_)) return false;
        if (!upload_matrix("selector_successor.weight", &w_sel_succ_, &w_sel_succ_type_)) return false;

        layers_.resize(n_layers_);
        for (int i = 0; i < n_layers_; ++i) {
            std::string pfx = "blk." + std::to_string(i) + ".";
            auto& l = layers_[i];
            if (!upload_vector_f32(pfx + "attn_norm.weight", &l.attn_norm)) return false;
            if (!upload_matrix(pfx + "attn_conv_proj.weight", &l.attn_conv_proj, &l.attn_conv_proj_type)) return false;
            if (!upload_vector_f32(pfx + "attn_conv_base", &l.attn_conv_base)) return false;
            if (!upload_matrix(pfx + "attn_q.weight", &l.attn_q, &l.attn_q_type)) return false;
            if (!upload_matrix(pfx + "attn_k.weight", &l.attn_k, &l.attn_k_type)) return false;
            if (!upload_matrix(pfx + "attn_v.weight", &l.attn_v, &l.attn_v_type)) return false;
            if (!upload_matrix(pfx + "attn_output.weight", &l.attn_out, &l.attn_out_type)) return false;
            if (!upload_vector_f32(pfx + "attn_q_norm.weight", &l.attn_q_norm)) return false;
            if (!upload_vector_f32(pfx + "attn_k_norm.weight", &l.attn_k_norm)) return false;
            if (!upload_vector_f32(pfx + "ffn_norm.weight", &l.ffn_norm)) return false;
            if (!upload_matrix(pfx + "ffn_conv_proj.weight", &l.ffn_conv_proj, &l.ffn_conv_proj_type)) return false;
            if (!upload_vector_f32(pfx + "ffn_conv_base", &l.ffn_conv_base)) return false;
            if (!upload_matrix(pfx + "ffn_gate.weight", &l.ffn_gate, &l.ffn_gate_type)) return false;
            if (!upload_matrix(pfx + "ffn_up.weight", &l.ffn_up, &l.ffn_up_type)) return false;
            if (!upload_matrix(pfx + "ffn_down.weight", &l.ffn_down, &l.ffn_down_type)) return false;
        }

        ring_k_.resize(n_layers_, nullptr);
        ring_v_.resize(n_layers_, nullptr);
        const uint64_t kv_dim = (uint64_t) n_kv_heads_ * head_dim_;
        const uint64_t q_dim = (uint64_t) n_q_heads_ * head_dim_;
        const uint64_t ring_bytes = (uint64_t) sliding_window_ * kv_dim * sizeof(float);
        for (int i = 0; i < n_layers_; ++i) {
            if (cudaMalloc((void**) &ring_k_[i], ring_bytes) != cudaSuccess ||
                cudaMalloc((void**) &ring_v_[i], ring_bytes) != cudaSuccess) {
                err = "dflash: OOM allocating Ring KV cache";
                return false;
            }
            owned_allocs_.push_back(ring_k_[i]);
            owned_allocs_.push_back(ring_v_[i]);
            vram_bytes_ += 2 * ring_bytes;
        }

        auto alloc_dev = [&](auto*& ptr, size_t count) -> bool {
            size_t bytes = count * sizeof(*ptr);
            if (cudaMalloc((void**) &ptr, bytes) != cudaSuccess) {
                err = "dflash: OOM allocating scratch buffer";
                return false;
            }
            owned_allocs_.push_back(ptr);
            vram_bytes_ += bytes;
            return true;
        };

        const int f_dim = feature_dim();
        if (!alloc_dev(d_prefill_feat_, (size_t) sliding_window_ * f_dim)) return false;
        if (!alloc_dev(d_verify_feat_, (size_t) std::max(max_t_, 8) * f_dim)) return false;
        if (!alloc_dev(d_inject_h_, (size_t) sliding_window_ * n_embd_)) return false;
        if (!alloc_dev(d_inject_norm_, (size_t) sliding_window_ * n_embd_)) return false;
        if (!alloc_dev(d_inject_k_, (size_t) sliding_window_ * kv_dim)) return false;
        if (!alloc_dev(d_inject_v_, (size_t) sliding_window_ * kv_dim)) return false;

        size_t max_q8_in = std::max({(size_t) f_dim, (size_t) n_ff_, (size_t) n_embd_, (size_t) (n_q_heads_ * head_dim_)});
        size_t q8_bytes = (size_t) sliding_window_ * (max_q8_in / 32) * 36;
        if (cudaMalloc(&d_q8_scratch_, q8_bytes) != cudaSuccess) {
            err = "dflash: OOM allocating Q8 scratch";
            return false;
        }
        owned_allocs_.push_back(d_q8_scratch_);
        vram_bytes_ += q8_bytes;

        const size_t B = 8;
        const size_t dyn_dim = (size_t) (2 * conv_kernel_ * (n_embd_ / conv_group_));
        if (!alloc_dev(d_tokens_, B)) return false;
        if (!alloc_dev(d_hidden_, B * n_embd_)) return false;
        if (!alloc_dev(d_normed_, B * n_embd_)) return false;
        if (!alloc_dev(d_conv_coeff_, B * dyn_dim)) return false;
        if (!alloc_dev(d_conv_out_, B * n_embd_)) return false;
        if (!alloc_dev(d_q_, B * n_q_heads_ * head_dim_)) return false;
        if (!alloc_dev(d_k_, B * kv_dim)) return false;
        if (!alloc_dev(d_v_, B * kv_dim)) return false;
        if (!alloc_dev(d_attn_out_, B * n_q_heads_ * head_dim_)) return false;
        if (!alloc_dev(d_proj_out_, B * std::max(n_embd_, n_ff_))) return false;
        if (!alloc_dev(d_gate_, B * n_ff_)) return false;
        if (!alloc_dev(d_up_, B * n_ff_)) return false;
        if (!alloc_dev(d_sel_h_, B * selector_rank_)) return false;
        if (!alloc_dev(d_logits_, B * vocab_size_)) return false;

        const int part_cnt = kernels::dflash_selector_partial_count(vocab_size_);
        if (!alloc_dev(d_part_scores_, B * part_cnt * selector_top_k_)) return false;
        if (!alloc_dev(d_part_ids_, B * part_cnt * selector_top_k_)) return false;
        if (!alloc_dev(d_uniforms_, B)) return false;
        if (!alloc_dev(d_out_tokens_, B)) return false;
        if (!alloc_dev(d_out_conf_, B)) return false;

        cudaMallocHost((void**) &h_params_pinned_, sizeof(kernels::DFlashDevParams));
        if (cudaMalloc((void**) &d_params_, sizeof(kernels::DFlashDevParams)) != cudaSuccess) {
            err = "dflash: OOM allocating d_params_";
            return false;
        }
        owned_allocs_.push_back(d_params_);
        vram_bytes_ += sizeof(kernels::DFlashDevParams);

        // Pre-create fused Q4_0 weights: attn_kv_fused, attn_qkv_fused, ffn_gu_fused
        auto row_bytes_fn = [this](int type) -> size_t {
            if (type == 2) return (size_t) (n_embd_ / 32) * 18;
            if (type == 8) return (size_t) (n_embd_ / 32) * 34;
            return 0;
        };
        for (int i = 0; i < n_layers_; ++i) {
            auto& l = layers_[i];
            if (l.attn_k && l.attn_v && l.attn_k_type == l.attn_v_type && (l.attn_k_type == 2 || l.attn_k_type == 8)) {
                const size_t q4_row_bytes = row_bytes_fn(l.attn_k_type);
                l.attn_kv_fused_type = l.attn_k_type;
                const size_t bytes_k = (size_t) kv_dim * q4_row_bytes;
                const size_t bytes_v = (size_t) kv_dim * q4_row_bytes;
                const size_t total_bytes = bytes_k + bytes_v;
                if (cudaMalloc(&l.attn_kv_fused, total_bytes) == cudaSuccess) {
                    owned_allocs_.push_back(l.attn_kv_fused);
                    vram_bytes_ += total_bytes;
                    cudaMemcpyAsync(l.attn_kv_fused, l.attn_k, bytes_k, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                    cudaMemcpyAsync((char*) l.attn_kv_fused + bytes_k, l.attn_v, bytes_v, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                }
            }
            if (l.attn_q && l.attn_k && l.attn_v && l.attn_q_type == l.attn_k_type && l.attn_k_type == l.attn_v_type && (l.attn_q_type == 2 || l.attn_q_type == 8)) {
                const size_t q4_row_bytes = row_bytes_fn(l.attn_q_type);
                l.attn_qkv_fused_type = l.attn_q_type;
                const size_t bytes_q = (size_t) q_dim * q4_row_bytes;
                const size_t bytes_k = (size_t) kv_dim * q4_row_bytes;
                const size_t bytes_v = (size_t) kv_dim * q4_row_bytes;
                const size_t total_bytes = bytes_q + bytes_k + bytes_v;
                if (cudaMalloc(&l.attn_qkv_fused, total_bytes) == cudaSuccess) {
                    owned_allocs_.push_back(l.attn_qkv_fused);
                    vram_bytes_ += total_bytes;
                    cudaMemcpyAsync(l.attn_qkv_fused, l.attn_q, bytes_q, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                    cudaMemcpyAsync((char*) l.attn_qkv_fused + bytes_q, l.attn_k, bytes_k, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                    cudaMemcpyAsync((char*) l.attn_qkv_fused + bytes_q + bytes_k, l.attn_v, bytes_v, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                }
            }
            if (l.ffn_gate && l.ffn_up && l.ffn_gate_type == l.ffn_up_type && (l.ffn_gate_type == 2 || l.ffn_gate_type == 8)) {
                const size_t q4_row_bytes = row_bytes_fn(l.ffn_gate_type);
                l.ffn_gu_fused_type = l.ffn_gate_type;
                const size_t bytes_g = (size_t) n_ff_ * q4_row_bytes;
                const size_t bytes_u = (size_t) n_ff_ * q4_row_bytes;
                const size_t total_bytes = bytes_g + bytes_u;
                if (cudaMalloc(&l.ffn_gu_fused, total_bytes) == cudaSuccess) {
                    owned_allocs_.push_back(l.ffn_gu_fused);
                    vram_bytes_ += total_bytes;
                    cudaMemcpyAsync(l.ffn_gu_fused, l.ffn_gate, bytes_g, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                    cudaMemcpyAsync((char*) l.ffn_gu_fused + bytes_g, l.ffn_up, bytes_u, cudaMemcpyDeviceToDevice, (cudaStream_t) stream_);
                }
            }
        }

        if (cudaStreamSynchronize((cudaStream_t) stream_) != cudaSuccess) {
            err = "dflash: stream synchronization failed";
            return false;
        }

        loaded_ = true;
        return true;
    } catch (const std::exception& e) {
        err = "dflash: " + std::string(e.what());
        unload();
        return false;
    }
}

bool DFlashDrafter::bind(const NativeHead* head, std::string& err) {
    if (!head || !head->loaded()) {
        err = "dflash: native output head must be loaded before bind";
        return false;
    }
    head_ = head;
    return true;
}

void DFlashDrafter::project_rows(int type, const void* w, const float* x, float* y, int n_in, int n_out, int n_rows) {
    if (n_rows <= 0 || n_in <= 0 || n_out <= 0 || !w) return;
    if (type == 2) {
        kernels::dflash_quantize_q8_1_many(x, d_q8_scratch_, n_in, n_rows, stream_);
        kernels::dflash_q4_0_gemm_many(w, d_q8_scratch_, y, n_in, n_out, n_rows, stream_);
    } else if (type == 8) {
        kernels::dflash_quantize_q8_1_many(x, d_q8_scratch_, n_in, n_rows, stream_);
        kernels::dflash_q8_0_gemm_many(w, d_q8_scratch_, y, n_in, n_out, n_rows, stream_);
    } else {
        kernels::native_quantize_q8_1(x, d_q8_scratch_, n_in, n_rows, stream_);
        kernels::native_mmvq(type, w, d_q8_scratch_, y, n_in, n_out, n_rows, stream_);
    }
}

void DFlashDrafter::begin_prompt(int64_t read_from, int64_t prompt_end) {
    prompt_end_ = prompt_end;
    if (read_from == 0) {
        valid_begin_ = 0;
        valid_end_ = 0;
    } else {
        valid_end_ = std::min(valid_end_, read_from);
        valid_begin_ = std::min(valid_begin_, valid_end_);
    }
}

bool DFlashDrafter::on_prefill_chunk(int64_t pos0, int64_t T, void* prefill_stream, std::string& err) {
    if (!loaded_) return true;
    OnDevice od(device_);

    const int64_t win_start = std::max((int64_t) 0, prompt_end_ - sliding_window_);
    const int64_t overlap_start = std::max(pos0, win_start);
    const int64_t overlap_end = std::min(pos0 + T, prompt_end_);
    if (overlap_end <= overlap_start) return true;

    const int n_rows = (int) (overlap_end - overlap_start);
    const int64_t feat_offset = overlap_start - win_start;
    const float* chunk_feat = d_prefill_feat_ + feat_offset * feature_dim();

    if (prefill_stream != stream_) {
        cudaEventRecord((cudaEvent_t) sync_ev_, (cudaStream_t) prefill_stream);
        cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) sync_ev_, 0);
    }

    if (!inject_features(chunk_feat, n_rows, overlap_start, err)) return false;

    if (prefill_stream != stream_) {
        cudaEventRecord((cudaEvent_t) sync_ev_, (cudaStream_t) stream_);
        cudaStreamWaitEvent((cudaStream_t) prefill_stream, (cudaEvent_t) sync_ev_, 0);
    }
    return true;
}

bool DFlashDrafter::inject_verify_rows(int n_keep, int64_t pos0, void* verify_stream, std::string& err) {
    if (!loaded_ || n_keep <= 0) return true;
    OnDevice od(device_);

    if (verify_stream != stream_) {
        cudaEventRecord((cudaEvent_t) sync_ev_, (cudaStream_t) verify_stream);
        cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) sync_ev_, 0);
    }

    if (!inject_features(d_verify_feat_, n_keep, pos0, err)) return false;

    if (verify_stream != stream_) {
        cudaEventRecord((cudaEvent_t) sync_ev_, (cudaStream_t) stream_);
        cudaStreamWaitEvent((cudaStream_t) verify_stream, (cudaEvent_t) sync_ev_, 0);
    }
    return true;
}

bool DFlashDrafter::inject_features(const float* d_feat, int n_rows, int64_t pos0, std::string& err) {
    (void) err;
    if (n_rows <= 0) return true;
    const auto t0 = Clock::now();

    const int kv_dim = n_kv_heads_ * head_dim_;
    project_rows(w_fc_type_, w_fc_, d_feat, d_inject_h_, feature_dim(), n_embd_, n_rows);

    kernels::dflash_rmsnorm(d_inject_h_, (const float*) w_fc_norm_, d_inject_norm_, n_rows, n_embd_, rms_eps_, stream_);

    // Pre-quantize d_inject_norm_ once across all layers!
    kernels::dflash_quantize_q8_1_many(d_inject_norm_, d_q8_scratch_, n_embd_, n_rows, stream_);

    for (int l = 0; l < n_layers_; ++l) {
        auto& layer = layers_[l];
        if (layer.attn_kv_fused && n_rows <= 8) {
            if (layer.attn_kv_fused_type == 8) {
                kernels::dflash_q8_0_gemv_small_split2(layer.attn_kv_fused, d_q8_scratch_,
                                                      d_inject_k_, kv_dim, d_inject_v_, kv_dim,
                                                      n_embd_, n_rows, stream_);
            } else
            kernels::dflash_q4_0_gemv_small_split2(layer.attn_kv_fused, d_q8_scratch_,
                                                  d_inject_k_, kv_dim, d_inject_v_, kv_dim,
                                                  n_embd_, n_rows, stream_);
        } else {
            if (layer.attn_k_type == 8) {
                kernels::dflash_q8_0_gemm_many(layer.attn_k, d_q8_scratch_, d_inject_k_, n_embd_, kv_dim, n_rows, stream_);
                kernels::dflash_q8_0_gemm_many(layer.attn_v, d_q8_scratch_, d_inject_v_, n_embd_, kv_dim, n_rows, stream_);
            } else {
                kernels::dflash_q4_0_gemm_many(layer.attn_k, d_q8_scratch_, d_inject_k_, n_embd_, kv_dim, n_rows, stream_);
                kernels::dflash_q4_0_gemm_many(layer.attn_v, d_q8_scratch_, d_inject_v_, n_embd_, kv_dim, n_rows, stream_);
            }
        }

        kernels::dflash_knorm_rope_ring_write(d_inject_k_, d_inject_v_, (const float*) layer.attn_k_norm,
                                              ring_k_[l], ring_v_[l], n_rows, pos0, sliding_window_,
                                              n_kv_heads_, head_dim_, rotary_dim_, rope_theta_, rms_eps_, stream_);
    }

    valid_end_ = std::max(valid_end_, pos0 + n_rows);
    if (valid_end_ - valid_begin_ > sliding_window_) {
        valid_begin_ = valid_end_ - sliding_window_;
    }

    ms_inject += ms_since(t0);
    return true;
}

bool DFlashDrafter::draft(int max_t, int32_t anchor_token, int64_t anchor_pos, int32_t* out_drafts, float* out_probs,
                         float min_p, std::string& err) {
    if (!loaded_) {
        err = "dflash drafter is not loaded";
        return false;
    }
    if (!head_ || !head_->loaded()) {
        err = "dflash drafter output head is not bound";
        return false;
    }
    OnDevice od(device_);
    const auto t0 = Clock::now();

    int n_proposals = std::min(max_t - 1, max_t_ - 1);
    if (n_proposals <= 0) return true;

    int block_count = n_proposals + 1;

    const NativeEmbed* ne = native_embed();
    if (!ne) {
        err = "dflash: native_embed is null (requires --native)";
        return false;
    }

    const int kv_dim = n_kv_heads_ * head_dim_;
    const int q_dim = n_q_heads_ * head_dim_;
    const int dyn_dim = 2 * conv_kernel_ * (n_embd_ / conv_group_);
    const float scale = 1.0f / std::sqrt((float) head_dim_);

    const char* c_dflash = std::getenv("STRATA_DFLASH_COUPLED");
    const bool dflash_off = c_dflash && (std::strcmp(c_dflash, "0") == 0 || std::strcmp(c_dflash, "false") == 0 || std::strcmp(c_dflash, "OFF") == 0);
    const char* c_gumbel = std::getenv("STRATA_SPEC_GUMBEL");
    const bool gumbel_on = c_gumbel && *c_gumbel != '\0' && std::strcmp(c_gumbel, "0") != 0;
    const bool dflash_force = c_dflash && (std::strcmp(c_dflash, "1") == 0 || std::strcmp(c_dflash, "true") == 0);
    const bool coupled_env = !dflash_off && (dflash_force || coupled_draft_env()) && gumbel_on && !sp_.greedy && sp_.temperature > 0.0f;

    if (h_params_pinned_) {
        h_params_pinned_->anchor_token = anchor_token;
        h_params_pinned_->n_proposals = n_proposals;
        h_params_pinned_->block_count = block_count;
        h_params_pinned_->anchor_pos = anchor_pos;
        h_params_pinned_->valid_begin = valid_begin_;
        h_params_pinned_->valid_end = valid_end_;
        h_params_pinned_->seed = sp_.seed;
        h_params_pinned_->temperature = sp_.temperature;
        h_params_pinned_->top_p = sp_.top_p;
        h_params_pinned_->min_p = sp_.min_p;
        h_params_pinned_->coupled_gumbel = coupled_env ? 1 : 0;

        if (cudaMemcpyAsync(d_params_, h_params_pinned_, sizeof(kernels::DFlashDevParams),
                            cudaMemcpyHostToDevice, (cudaStream_t) stream_) != cudaSuccess) {
            err = "dflash: failed to copy params to device";
            return false;
        }
    }

    auto run_draft_pipeline = [&]() {
        kernels::dflash_init_tokens(d_tokens_, d_params_, mask_token_id_, stream_);
        ne->gather_dev(d_tokens_, block_count, d_hidden_, stream_);
        if (embed_scale_ != 1.0f) {
            kernels::dflash_scale_inplace(d_hidden_, embed_scale_, block_count * n_embd_, stream_);
        }

        for (int l = 0; l < n_layers_; ++l) {
            const auto& layer = layers_[l];

            kernels::dflash_rmsnorm(d_hidden_, (const float*) layer.attn_norm, d_normed_, block_count, n_embd_, rms_eps_, stream_);

            project_rows(layer.attn_conv_proj_type, layer.attn_conv_proj, d_normed_, d_conv_coeff_, n_embd_, dyn_dim, block_count);

            kernels::dflash_grouped_dynamic_conv(d_normed_, d_conv_coeff_, (const float*) layer.attn_conv_base, d_conv_out_,
                                                 block_count, n_embd_, conv_kernel_, conv_group_, 0, stream_);

            if (layer.attn_qkv_fused) {
                kernels::dflash_quantize_q8_1_many(d_conv_out_, d_q8_scratch_, n_embd_, block_count, stream_);
                if (layer.attn_qkv_fused_type == 8) {
                    kernels::dflash_q8_0_gemv_small_split3(layer.attn_qkv_fused, d_q8_scratch_,
                                                          d_q_, q_dim, d_k_, kv_dim, d_v_, kv_dim,
                                                          n_embd_, block_count, stream_);
                } else
                kernels::dflash_q4_0_gemv_small_split3(layer.attn_qkv_fused, d_q8_scratch_,
                                                      d_q_, q_dim, d_k_, kv_dim, d_v_, kv_dim,
                                                      n_embd_, block_count, stream_);
            } else {
                project_rows(layer.attn_q_type, layer.attn_q, d_conv_out_, d_q_, n_embd_, q_dim, block_count);
                project_rows(layer.attn_k_type, layer.attn_k, d_conv_out_, d_k_, n_embd_, kv_dim, block_count);
                project_rows(layer.attn_v_type, layer.attn_v, d_conv_out_, d_v_, n_embd_, kv_dim, block_count);
            }

            kernels::dflash_qknorm_rope(d_q_, d_k_, (const float*) layer.attn_q_norm, (const float*) layer.attn_k_norm,
                                       block_count, anchor_pos, n_q_heads_, n_kv_heads_, head_dim_, rotary_dim_, rope_theta_,
                                       rms_eps_, stream_, d_params_);

            kernels::dflash_noncausal_attention(d_q_, ring_k_[l], ring_v_[l], d_k_, d_v_, d_attn_out_,
                                               anchor_pos, valid_begin_, valid_end_, block_count, sliding_window_,
                                               n_q_heads_, n_kv_heads_, head_dim_, scale, sliding_window_, stream_, d_params_);

            project_rows(layer.attn_out_type, layer.attn_out, d_attn_out_, d_proj_out_, q_dim, n_embd_, block_count);

            kernels::dflash_grouped_dynamic_conv(d_proj_out_, d_conv_coeff_, (const float*) layer.attn_conv_base, d_conv_out_,
                                                 block_count, n_embd_, conv_kernel_, conv_group_, 1, stream_);

            kernels::dflash_residual_add(d_hidden_, d_conv_out_, d_hidden_, block_count * n_embd_, stream_);

            kernels::dflash_rmsnorm(d_hidden_, (const float*) layer.ffn_norm, d_normed_, block_count, n_embd_, rms_eps_, stream_);

            project_rows(layer.ffn_conv_proj_type, layer.ffn_conv_proj, d_normed_, d_conv_coeff_, n_embd_, dyn_dim, block_count);

            kernels::dflash_grouped_dynamic_conv(d_normed_, d_conv_coeff_, (const float*) layer.ffn_conv_base, d_conv_out_,
                                                 block_count, n_embd_, conv_kernel_, conv_group_, 0, stream_);

            if (layer.ffn_gu_fused) {
                kernels::dflash_quantize_q8_1_many(d_conv_out_, d_q8_scratch_, n_embd_, block_count, stream_);
                if (layer.ffn_gu_fused_type == 8) {
                    kernels::dflash_q8_0_gemv_small_split2(layer.ffn_gu_fused, d_q8_scratch_,
                                                          d_gate_, n_ff_, d_up_, n_ff_,
                                                          n_embd_, block_count, stream_);
                } else
                kernels::dflash_q4_0_gemv_small_split2(layer.ffn_gu_fused, d_q8_scratch_,
                                                      d_gate_, n_ff_, d_up_, n_ff_,
                                                      n_embd_, block_count, stream_);
            } else {
                project_rows(layer.ffn_gate_type, layer.ffn_gate, d_conv_out_, d_gate_, n_embd_, n_ff_, block_count);
                project_rows(layer.ffn_up_type, layer.ffn_up, d_conv_out_, d_up_, n_embd_, n_ff_, block_count);
            }

            kernels::dflash_silu_mul(d_gate_, d_up_, block_count * n_ff_, stream_);

            project_rows(layer.ffn_down_type, layer.ffn_down, d_gate_, d_proj_out_, n_ff_, n_embd_, block_count);

            kernels::dflash_grouped_dynamic_conv(d_proj_out_, d_conv_coeff_, (const float*) layer.ffn_conv_base, d_conv_out_,
                                                 block_count, n_embd_, conv_kernel_, conv_group_, 1, stream_);

            kernels::dflash_residual_add(d_hidden_, d_conv_out_, d_hidden_, block_count * n_embd_, stream_);
        }

        kernels::dflash_rmsnorm(d_hidden_, (const float*) w_out_norm_, d_normed_, block_count, n_embd_, rms_eps_, stream_);

        float* prop_normed = d_normed_ + n_embd_;

        kernels::native_quantize_q8_1(prop_normed, d_q8_scratch_, n_embd_, n_proposals, stream_);
        if (w_sel_hidden_type_ == 8) {
            kernels::dflash_q8_0_gemv_small(w_sel_hidden_, d_q8_scratch_, d_sel_h_, n_embd_, selector_rank_, n_proposals, stream_);
        } else if (w_sel_hidden_type_ == 2) {
            kernels::dflash_q4_0_gemv_small(w_sel_hidden_, d_q8_scratch_, d_sel_h_, n_embd_, selector_rank_, n_proposals, stream_);
        } else {
            kernels::native_mmvq(w_sel_hidden_type_, w_sel_hidden_, d_q8_scratch_, d_sel_h_, n_embd_, selector_rank_, n_proposals, stream_);
        }

        kernels::native_mmvq(head_->type(), head_->weights(), d_q8_scratch_, d_logits_, n_embd_, vocab_size_, n_proposals, stream_);

        kernels::dflash_selector_run(d_logits_, d_sel_h_, w_sel_pred_, w_sel_pred_type_, w_sel_succ_, w_sel_succ_type_,
                                    anchor_token, n_proposals, 0.0f, nullptr, d_part_scores_, d_part_ids_,
                                    d_out_tokens_, d_out_conf_, vocab_size_, selector_rank_, selector_top_k_, stream_, d_params_);
    };

    bool use_graph = true;
    const char* cg = std::getenv("STRATA_DFLASH_GRAPH");
    if (cg && (std::strcmp(cg, "0") == 0 || std::strcmp(cg, "OFF") == 0 || std::strcmp(cg, "false") == 0)) {
        use_graph = false;
    }

    if (use_graph) {
        if (!graph_captured_ || graph_block_count_ != block_count) {
            if (graph_exec_) {
                cudaGraphExecDestroy((cudaGraphExec_t) graph_exec_);
                graph_exec_ = nullptr;
                graph_captured_ = false;
            }
            if (cudaStreamBeginCapture((cudaStream_t) stream_, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                run_draft_pipeline();
                cudaGraph_t graph = nullptr;
                cudaError_t cap_err = cudaStreamEndCapture((cudaStream_t) stream_, &graph);
                if (cap_err == cudaSuccess && graph != nullptr) {
                    cudaGraphExec_t exec = nullptr;
                    cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                    cudaGraphDestroy(graph);
                    if (inst_err == cudaSuccess) {
                        graph_exec_ = exec;
                        graph_captured_ = true;
                        graph_block_count_ = block_count;
                    }
                }
            }
        }
        if (graph_captured_ && graph_exec_) {
            cudaGraphLaunch((cudaGraphExec_t) graph_exec_, (cudaStream_t) stream_);
        } else {
            run_draft_pipeline();
        }
    } else {
        run_draft_pipeline();
    }

    if (cudaMemcpyAsync(out_drafts, d_out_tokens_, n_proposals * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) stream_) != cudaSuccess) {
        err = "dflash: failed to copy draft tokens to host";
        return false;
    }
    if (out_probs) {
        if (cudaMemcpyAsync(out_probs, d_out_conf_, n_proposals * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) stream_) != cudaSuccess) {
            err = "dflash: failed to copy draft confidences to host";
            return false;
        }
    }

    if (cudaStreamSynchronize((cudaStream_t) stream_) != cudaSuccess) {
        err = "dflash: block synchronization failed";
        return false;
    }

    (void) min_p;
    ms_draft += ms_since(t0);
    rounds++;
    return true;
}

}  // namespace strata::core
