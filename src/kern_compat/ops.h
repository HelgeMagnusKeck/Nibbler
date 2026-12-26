#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

#include "src/engine/kernels.h"
#include "src/kern/gdn/gdn.h"
#include "src/kern/hc/hc.h"
#include "src/kern/head/head.h"
#include "src/kern/head/head2.h"
#include "src/kern/moe/moe.h"
#include "src/kern/ple/ple.h"
#include "src/kern/prod/k8.h"
#include "src/kern/prod/prod.h"
#include "src/kern/qsa/qsa.h"
#include "src/load/convert.h"

namespace fp4::compat {

struct KernOps {
    const char* name = nullptr;
    int target_cc = 0;

    // hc
    decltype(&fp4::hc::workspace_bytes) hc_workspace_bytes = nullptr;
    decltype(&fp4::hc::chunk_workspace_bytes) hc_chunk_workspace_bytes = nullptr;
    decltype(&fp4::hc::setup) hc_setup = nullptr;
    decltype(&fp4::hc::convert_e4m3) hc_convert_e4m3 = nullptr;
    decltype(&fp4::hc::read) hc_read = nullptr;
    decltype(&fp4::hc::read_window) hc_read_window = nullptr;
    decltype(&fp4::hc::read_chunk) hc_read_chunk = nullptr;

    // ple
    decltype(&fp4::ple::workspace_bytes) ple_workspace_bytes = nullptr;
    decltype(&fp4::ple::setup) ple_setup = nullptr;
    decltype(&fp4::ple::gather_rows) ple_gather_rows = nullptr;
    decltype(&fp4::ple::gather_grid) ple_gather_grid = nullptr;
    decltype(&fp4::ple::mix_rows) ple_mix_rows = nullptr;

    // prod / k8
    decltype(&fp4::kern::prod) prod = nullptr;
    decltype(&fp4::kern::prod_rows) prod_rows = nullptr;
    decltype(&fp4::kern::prod_rows_gated) prod_rows_gated = nullptr;
    decltype(&fp4::kern::prod_rows_mid) prod_rows_mid = nullptr;
    decltype(&fp4::kern::prod_round_rows) prod_round_rows = nullptr;
    decltype(&fp4::kern::prod_round_rows_bh) prod_round_rows_bh = nullptr;
    decltype(&fp4::kern::prod8) prod8 = nullptr;
    decltype(&fp4::kern::prod8_rows) prod8_rows = nullptr;
    decltype(&fp4::kern::prod8_quantize) prod8_quantize = nullptr;
    decltype(&fp4::kern::prod8g) prod8g = nullptr;
    decltype(&fp4::kern::prod8g_rows) prod8g_rows = nullptr;
    decltype(&fp4::kern::prod8g_quantize) prod8g_quantize = nullptr;
    decltype(&fp4::kern::prod8g_quantize_gated) prod8g_quantize_gated = nullptr;
    decltype(&fp4::kern::sc5_encode) sc5_encode = nullptr;

    // gdn
    decltype(&fp4::gdn::prep) gdn_prep = nullptr;
    decltype(&fp4::gdn::prep_wide) gdn_prep_wide = nullptr;
    decltype(&fp4::gdn::window) gdn_window = nullptr;
    decltype(&fp4::gdn::chunk) gdn_chunk = nullptr;
    decltype(&fp4::gdn::chunk_wy) gdn_chunk_wy = nullptr;

    // qsa
    decltype(&fp4::qsa::prep) qsa_prep = nullptr;
    decltype(&fp4::qsa::forward) qsa_forward = nullptr;
    decltype(&fp4::qsa::prompt) qsa_prompt = nullptr;
    decltype(&fp4::qsa::commit) qsa_commit = nullptr;
    cudaError_t (*qsa_set_layers)(int) = nullptr;

    // moe
    decltype(&fp4::kern::moe) moe = nullptr;
    cudaError_t (*moe_prompt_f32)(const kern::MoeLayer&, const float*, int, float*, int, int, const int*, const kern::MoePromptScratch&, cudaStream_t, bool) = nullptr;
    cudaError_t (*moe_prompt_x16)(const kern::MoeLayer&, const uint16_t*, const uint16_t*, int, float*, int, int, const int*, const kern::MoePromptScratch&, cudaStream_t, bool) = nullptr;

    // head
    decltype(&fp4::kern::head) head = nullptr;
    decltype(&fp4::kern::head2_convert) head2_convert = nullptr;
    decltype(&fp4::kern::head2) head2 = nullptr;
    decltype(&fp4::kern::head2_full) head2_full = nullptr;
    decltype(&fp4::kern::head2_screen_rows) head2_screen_rows = nullptr;

    // load / engine helpers
    decltype(&fp4::load::enqueue_convert) load_convert = nullptr;
    decltype(&fp4::engine::relayout_experts) relayout_experts = nullptr;
    decltype(&fp4::engine::interleave_shared) interleave_shared = nullptr;
    decltype(&fp4::engine::copy_words) copy_words = nullptr;
    cudaError_t (*tap_rows_f32)(const float*, float*, int, const int32_t*, int, const int32_t*, int, cudaStream_t) = nullptr;
    cudaError_t (*tap_rows_f16)(const float*, uint16_t*, int, const int32_t*, int, const int32_t*, int, cudaStream_t) = nullptr;
    decltype(&fp4::engine::snapshot_tail) snapshot_tail = nullptr;
};

using PluginInitFn = const KernOps* (*)();

// Runtime plugin loader (dlopen RTLD_LOCAL | RTLD_NOW)
const KernOps* load_plugin(const char* so_path, std::string* err = nullptr);

}  // namespace fp4::compat
