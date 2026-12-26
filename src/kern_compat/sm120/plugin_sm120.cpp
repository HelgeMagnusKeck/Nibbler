#include "src/kern_compat/ops.h"

extern "C" __attribute__((visibility("default"))) const fp4::compat::KernOps* nibbler_kern_ops() {
    static const fp4::compat::KernOps ops = [] {
        fp4::compat::KernOps o{};
        o.name = "sm120_compat";
        o.target_cc = 120;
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
        o.moe = &fp4::kern::moe;
        o.moe_prompt_f32 = static_cast<decltype(o.moe_prompt_f32)>(&fp4::kern::moe_prompt);
        o.moe_prompt_x16 = static_cast<decltype(o.moe_prompt_x16)>(&fp4::kern::moe_prompt);
        return o;
    }();
    return &ops;
}
