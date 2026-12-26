#include "src/kern_compat/ops.h"

namespace fp4::qsa {
cudaError_t set_layers_sm89(int n);
}

extern "C" __attribute__((visibility("default"))) const fp4::compat::KernOps* nibbler_kern_ops() {
    static const fp4::compat::KernOps ops = [] {
        fp4::compat::KernOps o{};
        o.name = "sm89_ada";
        o.target_cc = 89;
        o.hc_workspace_bytes = &fp4::hc::workspace_bytes;
        o.hc_chunk_workspace_bytes = &fp4::hc::chunk_workspace_bytes;
        o.hc_setup = &fp4::hc::setup;
        o.hc_convert_e4m3 = &fp4::hc::convert_e4m3;
        o.hc_read = &fp4::hc::read;
        o.hc_read_window = &fp4::hc::read_window;
        o.hc_read_chunk = &fp4::hc::read_chunk;
        o.ple_workspace_bytes = &fp4::ple::workspace_bytes;
        o.ple_setup = &fp4::ple::setup;
        o.ple_gather_rows = &fp4::ple::gather_rows;
        o.ple_gather_grid = &fp4::ple::gather_grid;
        o.ple_mix_rows = &fp4::ple::mix_rows;
        o.prod = &fp4::kern::prod;
        o.prod_rows = &fp4::kern::prod_rows;
        o.prod_rows_gated = &fp4::kern::prod_rows_gated;
        o.prod_rows_mid = &fp4::kern::prod_rows_mid;
        o.prod_round_rows = &fp4::kern::prod_round_rows;
        o.prod_round_rows_bh = &fp4::kern::prod_round_rows_bh;
        o.prod8 = &fp4::kern::prod8;
        o.prod8_rows = &fp4::kern::prod8_rows;
        o.prod8_quantize = &fp4::kern::prod8_quantize;
        o.prod8g = &fp4::kern::prod8g;
        o.prod8g_rows = &fp4::kern::prod8g_rows;
        o.prod8g_quantize = &fp4::kern::prod8g_quantize;
        o.prod8g_quantize_gated = &fp4::kern::prod8g_quantize_gated;
        o.sc5_encode = &fp4::kern::sc5_encode;
        o.gdn_prep = &fp4::gdn::prep;
        o.gdn_prep_wide = &fp4::gdn::prep_wide;
        o.gdn_window = &fp4::gdn::window;
        o.gdn_chunk = &fp4::gdn::chunk;
        o.gdn_chunk_wy = &fp4::gdn::chunk_wy;
        o.qsa_prep = &fp4::qsa::prep;
        o.qsa_forward = &fp4::qsa::forward;
        o.qsa_prompt = &fp4::qsa::prompt;
        o.qsa_commit = &fp4::qsa::commit;
        o.qsa_set_layers = &fp4::qsa::set_layers_sm89;
        o.moe = &fp4::kern::moe;
        o.moe_prompt_f32 = static_cast<decltype(o.moe_prompt_f32)>(&fp4::kern::moe_prompt);
        o.moe_prompt_x16 = static_cast<decltype(o.moe_prompt_x16)>(&fp4::kern::moe_prompt);
        o.head = &fp4::kern::head;
        o.head2_convert = &fp4::kern::head2_convert;
        o.head2 = &fp4::kern::head2;
        o.head2_full = &fp4::kern::head2_full;
        o.head2_screen_rows = &fp4::kern::head2_screen_rows;
        o.load_convert = &fp4::load::enqueue_convert;
        o.relayout_experts = &fp4::engine::relayout_experts;
        o.interleave_shared = &fp4::engine::interleave_shared;
        o.copy_words = &fp4::engine::copy_words;
        o.tap_rows_f32 = static_cast<decltype(o.tap_rows_f32)>(&fp4::engine::tap_rows);
        o.tap_rows_f16 = static_cast<decltype(o.tap_rows_f16)>(&fp4::engine::tap_rows);
        o.snapshot_tail = &fp4::engine::snapshot_tail;
        return o;
    }();
    return &ops;
}
