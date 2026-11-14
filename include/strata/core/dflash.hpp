// include/strata/core/dflash.hpp - opt-in DFlash 2 parallel diffusion block drafter on GPU.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/native_head.hpp"
#include "strata/kernels/sampler.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

struct DFlashDevParams {
    int32_t anchor_token;
    int32_t n_proposals;
    int32_t block_count;
    int64_t anchor_pos;
    int64_t valid_begin;
    int64_t valid_end;
    uint64_t seed;
    float temperature;
    float top_p;
    float min_p;
    int32_t coupled_gumbel;
};

void dflash_init_tokens(int32_t* tokens, const DFlashDevParams* params, int32_t mask_token_id, void* stream);

void dflash_q4_0_gemv_small(const void* weights_q4_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                            void* stream);

void dflash_q4_0_gemv_small_split2(const void* weights_q4_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, int n_in, int n_rows, void* stream);

void dflash_q4_0_gemv_small_split3(const void* weights_q4_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, float* y2, int n_out2, int n_in, int n_rows, void* stream);

void dflash_q8_0_gemv_small(const void* weights_q8_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                            void* stream);

void dflash_q8_0_gemv_small_split2(const void* weights_q8_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, int n_in, int n_rows, void* stream);

void dflash_q8_0_gemv_small_split3(const void* weights_q8_0, const void* x_q8_1, float* y0, int n_out0,
                                   float* y1, int n_out1, float* y2, int n_out2, int n_in, int n_rows, void* stream);

void dflash_knorm_rope_ring_write(const float* k_src, const float* v_src, const float* k_norm_w,
                                  float* ring_k, float* ring_v, int n_rows, int64_t pos0, int ring_cap,
                                  int n_kv_heads, int head_dim, int rotary_dim, float rope_theta, float eps,
                                  void* stream);

void dflash_tap_hc_mean(const float* R_src, float* feat_dst, int row_offset, int n_rows, int slot_idx, int n_slots,
                        int n_embd, int hc, void* stream);

void dflash_rmsnorm(const float* x, const float* w, float* y, int n_rows, int dim, float eps, void* stream);

void dflash_qknorm_rope(float* q, float* k, const float* q_norm_w, const float* k_norm_w, int n_rows, int64_t pos0,
                        int n_q_heads, int n_kv_heads, int head_dim, int rotary_dim, float rope_theta, float eps,
                        void* stream, const DFlashDevParams* dev_params = nullptr);

void dflash_ring_kv_write(const float* k_src, const float* v_src, float* ring_k, float* ring_v, int n_rows,
                          int64_t pos0, int ring_cap, int kv_dim, void* stream);

void dflash_q4_0_gemm_many(const void* weights_q4_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                           void* stream);

void dflash_q8_0_gemm_many(const void* weights_q8_0, const void* x_q8_1, float* y, int n_in, int n_out, int n_rows,
                           void* stream);

void dflash_quantize_q8_1_many(const float* x, void* x_q8_1, int n_in, int n_rows, void* stream);

void dflash_scale_inplace(float* x, float scale, int total_elems, void* stream);

void dflash_grouped_dynamic_conv(const float* input, const float* dyn_coeff, const float* base_kernel, float* output,
                                 int n_rows, int hidden_size, int kernel_size, int group_size, int side, void* stream);

void dflash_silu_mul(float* gate, const float* up, int total_elems, void* stream);

void dflash_residual_add(const float* a, const float* b, float* out, int total_elems, void* stream);

void dflash_noncausal_attention(const float* q, const float* ring_k, const float* ring_v, const float* block_k,
                                const float* block_v, float* out, int64_t current_pos, int64_t valid_begin,
                                int64_t valid_end, int block_count, int sliding_window, int n_q_heads, int n_kv_heads,
                                int head_dim, float scale, int ring_cap, void* stream,
                                const DFlashDevParams* dev_params = nullptr);

int dflash_selector_partial_count(int vocab_size);

void dflash_selector_run(const float* logits, const float* proj_hidden, const void* pred_weights, int pred_type,
                         const void* succ_weights, int succ_type, int32_t anchor_token, int n_proposals,
                         float temperature, const float* uniforms, float* partial_scores, int32_t* partial_ids,
                         int32_t* out_tokens, float* out_confidences, int vocab_size, int selector_rank,
                         int selector_top_k, void* stream, const DFlashDevParams* dev_params = nullptr);

}  // namespace strata::kernels

namespace strata::core {

class DFlashDrafter {
public:
    DFlashDrafter() = default;
    ~DFlashDrafter();
    DFlashDrafter(const DFlashDrafter&) = delete;
    DFlashDrafter& operator=(const DFlashDrafter&) = delete;

    bool load(const std::string& gguf_path, const ModelGeometry& g, int max_t, std::string& err);
    bool bind(const NativeHead* head, std::string& err);
    void unload();

    bool loaded() const { return loaded_; }
    int device() const { return device_; }
    int max_t() const { return max_t_; }
    int sliding_window() const { return sliding_window_; }
    int n_target_layers() const { return (int) target_layers_.size(); }
    int feature_dim() const { return n_embd_ * (int) target_layers_.size(); }
    uint64_t vram_bytes() const { return vram_bytes_; }
    uint64_t bind_bytes(int64_t n_vocab) const;
    void* stream() const { return stream_; }

    /// Returns slot 0..(K-1) if completed 0-based `layer_idx` is tapped by DFlash 2, else -1.
    int target_slot(int64_t layer_idx) const {
        for (size_t i = 0; i < target_layers_.size(); ++i) {
            if (target_layers_[i] == (int) layer_idx) return (int) i;
        }
        return -1;
    }

    float* prefill_feat_buf() const { return d_prefill_feat_; }
    float* verify_feat_buf() const { return d_verify_feat_; }
    int64_t prompt_end() const { return prompt_end_; }

    /// Marks the start of a prompt read [read_from, prompt_end). Preserves valid ring prefix when resuming.
    void begin_prompt(int64_t read_from, int64_t prompt_end);

    /// Called by Prefill after tapping the trailing `n_cap` tokens of chunk [pos0, pos0 + T) into `d_prefill_feat_`.
    bool on_prefill_chunk(int64_t pos0, int64_t T, void* prefill_stream, std::string& err);

    /// Injects `n_keep` verified rows [pos0, pos0 + n_keep) from `d_verify_feat_` into the DFlash 2 ring KV.
    bool inject_verify_rows(int n_keep, int64_t pos0, void* verify_stream, std::string& err);

    /// Proposes up to `max_t - 1` draft tokens starting from `anchor_token` at `anchor_pos`.
    bool draft(int max_t, int32_t anchor_token, int64_t anchor_pos, int32_t* out_drafts, float* out_probs,
               float min_p, std::string& err);

    void set_sampling(const strata::kernels::SamplerParams& sp) { sp_ = sp; }

    double ms_draft = 0.0;
    double ms_inject = 0.0;
    int64_t rounds = 0;

private:
    struct LayerWeights {
        void* attn_norm = nullptr;      // F32 [n_embd]
        void* attn_conv_proj = nullptr; // Q4_0 [n_embd -> 2*conv_k*n_groups]
        int attn_conv_proj_type = 2;
        void* attn_conv_base = nullptr; // F32 [2 * conv_k * n_embd]
        void* attn_q = nullptr;         // Q4_0 [n_embd -> n_q_heads * head_dim]
        int attn_q_type = 2;
        void* attn_k = nullptr;         // Q4_0 [n_embd -> n_kv_heads * head_dim]
        int attn_k_type = 2;
        void* attn_v = nullptr;         // Q4_0 [n_embd -> n_kv_heads * head_dim]
        int attn_v_type = 2;
        void* attn_out = nullptr;       // Q4_0 [n_q_heads * head_dim -> n_embd]
        int attn_out_type = 2;
        void* attn_q_norm = nullptr;    // F32 [head_dim]
        void* attn_k_norm = nullptr;    // F32 [head_dim]
        void* ffn_norm = nullptr;       // F32 [n_embd]
        void* ffn_conv_proj = nullptr;  // Q4_0 [n_embd -> 2*conv_k*n_groups]
        int ffn_conv_proj_type = 2;
        void* ffn_conv_base = nullptr;  // F32 [2 * conv_k * n_embd]
        void* ffn_gate = nullptr;       // Q4_0 [n_embd -> n_ff]
        int ffn_gate_type = 2;
        void* ffn_up = nullptr;         // Q4_0 [n_embd -> n_ff]
        int ffn_up_type = 2;
        void* ffn_down = nullptr;       // Q4_0 [n_ff -> n_embd]
        int ffn_down_type = 2;
        void* attn_kv_fused = nullptr;    // Q4_0 / Q8_0 [n_embd -> 2 * kv_dim]
        int attn_kv_fused_type = 2;
        void* attn_qkv_fused = nullptr;   // Q4_0 / Q8_0 [n_embd -> q_dim + 2 * kv_dim]
        int attn_qkv_fused_type = 2;
        void* ffn_gu_fused = nullptr;     // Q4_0 / Q8_0 [n_embd -> 2 * n_ff]
        int ffn_gu_fused_type = 2;
    };

    bool inject_features(const float* d_feat, int n_rows, int64_t pos0, std::string& err);
    void project_rows(int type, const void* w, const float* x, float* y, int n_in, int n_out, int n_rows);

    bool loaded_ = false;
    int device_ = -1;
    int max_t_ = 8;
    int block_size_ = 8;
    int n_layers_ = 5;
    int n_embd_ = 2560;
    int n_ff_ = 7680;
    int n_q_heads_ = 32;
    int n_kv_heads_ = 8;
    int head_dim_ = 128;
    int rotary_dim_ = 128;
    int sliding_window_ = 2048;
    int conv_kernel_ = 2;
    int conv_group_ = 16;
    int selector_rank_ = 256;
    int selector_top_k_ = 16;
    int32_t mask_token_id_ = 248077;
    float rope_theta_ = 10000.0f;
    float rms_eps_ = 1e-6f;
    float embed_scale_ = 1.0f;
    int vocab_size_ = 248320;
    std::vector<int> target_layers_; // 0-based completed target layer indices

    const NativeHead* head_ = nullptr;
    void* stream_ = nullptr;
    void* sync_ev_ = nullptr;
    uint64_t vram_bytes_ = 0;

    // Model weights on device
    std::vector<void*> owned_allocs_;
    void* w_fc_ = nullptr;
    int w_fc_type_ = 2;
    void* w_fc_norm_ = nullptr;
    void* w_out_norm_ = nullptr;
    void* w_sel_hidden_ = nullptr;
    int w_sel_hidden_type_ = 2;
    void* w_sel_pred_ = nullptr;
    int w_sel_pred_type_ = 2;
    void* w_sel_succ_ = nullptr;
    int w_sel_succ_type_ = 2;
    std::vector<LayerWeights> layers_;

    // Ring KV cache per layer (sliding_window_ * n_kv_heads_ * head_dim_ floats)
    std::vector<float*> ring_k_;
    std::vector<float*> ring_v_;
    int64_t valid_begin_ = 0;
    int64_t valid_end_ = 0;
    int64_t prompt_end_ = 0;

    // Feature capture & scratch buffers
    float* d_prefill_feat_ = nullptr; // [sliding_window_, feature_dim()]
    float* d_verify_feat_ = nullptr;  // [8, feature_dim()]
    float* d_inject_h_ = nullptr;     // [sliding_window_, n_embd_]
    float* d_inject_norm_ = nullptr;  // [sliding_window_, n_embd_]
    float* d_inject_k_ = nullptr;     // [sliding_window_, kv_dim]
    float* d_inject_v_ = nullptr;     // [sliding_window_, kv_dim]
    void* d_q8_scratch_ = nullptr;    // Q8_1 scratch up to sliding_window_ * feature_dim()

    // Draft block buffers (up to 8 tokens)
    int32_t* d_tokens_ = nullptr;     // [8]
    float* d_hidden_ = nullptr;       // [8, n_embd_]
    float* d_normed_ = nullptr;       // [8, n_embd_]
    float* d_conv_coeff_ = nullptr;   // [8, 2 * conv_kernel_ * (n_embd_ / conv_group_)]
    float* d_conv_out_ = nullptr;     // [8, n_embd_]
    float* d_q_ = nullptr;            // [8, n_q_heads_ * head_dim_]
    float* d_k_ = nullptr;            // [8, n_kv_heads_ * head_dim_]
    float* d_v_ = nullptr;            // [8, n_kv_heads_ * head_dim_]
    float* d_attn_out_ = nullptr;     // [8, n_q_heads_ * head_dim_]
    float* d_proj_out_ = nullptr;     // [8, n_embd_]
    float* d_gate_ = nullptr;         // [8, n_ff_]
    float* d_up_ = nullptr;           // [8, n_ff_]
    float* d_sel_h_ = nullptr;        // [8, selector_rank_]
    float* d_logits_ = nullptr;       // [8, vocab_size_]
    float* d_part_scores_ = nullptr;  // [8 * partial_count * selector_top_k_]
    int32_t* d_part_ids_ = nullptr;   // [8 * partial_count * selector_top_k_]
    float* d_uniforms_ = nullptr;     // [8]
    int32_t* d_out_tokens_ = nullptr; // [8]
    float* d_out_conf_ = nullptr;     // [8]

    kernels::DFlashDevParams* h_params_pinned_ = nullptr;
    kernels::DFlashDevParams* d_params_ = nullptr;
    void* graph_exec_ = nullptr;
    bool graph_captured_ = false;
    int graph_block_count_ = 0;

    strata::kernels::SamplerParams sp_{};
    uint64_t rng_state_ = 0x9E3779B97F4A7C15ull;
};

}  // namespace strata::core
