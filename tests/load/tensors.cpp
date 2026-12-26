// tensors.cpp - design F5 closing test: after a full load, every tensor of docs/spec/tensors-main.tsv and
// tensors-drafter.tsv is in the index with its dtype, shape, bytes, file and offset, and is placed (or skipped:
// vision, MTP); and the loaded bytes equal the file bytes, read through an independent path (memory-mapped
// files and the Windows file cache):
//   - every dense tensor, the embedding, the drafter and its codebooks: all bytes
//   - the n-gram table: each of the 128 shards at its place (numeric order): first and last 64 KiB, 64 random rows
//   - every expert scalar (weight_scale_2, input_scale): all 61,440
//   - every expert matrix (30,720): one random 16-row tile of codes and scales, un-permuted on the CPU
//   - 6 experts per layer (0, 255, 3 random, plus layer 9 expert 215 and layer 12 expert 97, the subnormal-scale
//     blocks of S05 3.3): every byte, un-permuted on the CPU
// The un-permutation is written here from design F1's formula, not from src/load/fragment.h.
// --ngram-bits 5|4: the same load with the n-gram table converted (LoadOptions::ngram_bits); its rows (every row at a
// read block's border, the shards' ends, 64 random ones) are decoded here: every code must be the nearest to the file's
// value, and nearly every block have the best of all 256 scale bytes; everything else must still equal the files.
// Also the conversion kernel's speed (what the disk could deliver before the load waits for it).
//
// usage: load_tensors [--quick] [--ngram-bits 5|4]   (--quick: 1 sampled expert per layer, tiles of every 8th matrix)
#include <cstring>
#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <string_view>
#include <unordered_map>

#include "src/load/convert.h"
#include "tests/load/common.h"

using namespace fp4;
using test::kGiB;

namespace {

struct TsvRow {
    std::string name, dtype, shape, file;
    uint64_t bytes = 0, offset = 0;
};

std::vector<TsvRow> read_tsv(const std::filesystem::path& path) {
    std::vector<TsvRow> rows;
#ifdef _MSC_VER
    std::FILE* f = _wfopen(path.c_str(), L"rb");
#else
    std::FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return rows;
    std::string text;
    char buf[1 << 16];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    size_t pos = text.find('\n') + 1;   // header line
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) end = text.size();
        std::string_view line(text.data() + pos, end - pos);
        pos = end + 1;
        if (line.empty()) continue;
        std::string_view col[6];
        for (int i = 0; i < 6; ++i) {
            const size_t tab = line.find('\t');
            col[i] = line.substr(0, tab);
            line = tab == std::string_view::npos ? std::string_view() : line.substr(tab + 1);
        }
        rows.push_back({std::string(col[0]), std::string(col[1]), std::string(col[2]), std::string(col[4]),
                        std::stoull(std::string(col[3])), std::stoull(std::string(col[5]))});
    }
    return rows;
}

// Expected fragment-order unit of lane l, tile, step s (design F1): {a0, a1, a2, a3} from rows r0+g and r0+g+8.
void expected_code_unit(const uint8_t* rows, uint32_t row_bytes, uint32_t tile, uint32_t s, uint32_t l, uint8_t out[16]) {
    const uint32_t g = l >> 2, t = l & 3, r0 = tile * 16;
    const uint8_t* ra = rows + static_cast<size_t>(r0 + g) * row_bytes;
    const uint8_t* rb = rows + static_cast<size_t>(r0 + g + 8) * row_bytes;
    std::memcpy(out + 0, ra + 32 * s + 4 * t, 4);
    std::memcpy(out + 4, rb + 32 * s + 4 * t, 4);
    std::memcpy(out + 8, ra + 32 * s + 16 + 4 * t, 4);
    std::memcpy(out + 12, rb + 32 * s + 16 + 4 * t, 4);
}

// Compares tiles [t0, t1) of one matrix: `codes`/`scales` hold the device bytes of exactly those tiles,
// `file_codes`/`file_scales` the stored rows from row 16 t0 on.
bool check_tiles(const uint8_t* codes, const uint8_t* scales, const uint8_t* file_codes, const uint8_t* file_scales,
                 uint32_t K, uint32_t t0, uint32_t t1) {
    const uint32_t steps = K / 64, quads = K / 256, row_bytes = K / 2, scale_row = K / 16;
    uint8_t want[16];
    for (uint32_t tile = t0; tile < t1; ++tile) {
        const uint8_t* rows = file_codes + static_cast<size_t>(tile - t0) * 16 * row_bytes;
        for (uint32_t s = 0; s < steps; ++s)
            for (uint32_t l = 0; l < 32; ++l) {
                expected_code_unit(rows - static_cast<size_t>(tile) * 16 * row_bytes, row_bytes, tile, s, l, want);
                const uint8_t* got = codes + ((static_cast<size_t>(tile - t0) * steps + s) * 32 + l) * 16;
                if (std::memcmp(got, want, 16)) return false;
            }
        const uint8_t* srows = file_scales + static_cast<size_t>(tile - t0) * 16 * scale_row;
        for (uint32_t s = 0; s < steps; ++s)
            for (uint32_t g = 0; g < 8; ++g)
                for (uint32_t lo = 0; lo < 2; ++lo) {
                    const uint8_t* a = srows + static_cast<size_t>(g) * scale_row;
                    const uint8_t* b = srows + static_cast<size_t>(g + 8) * scale_row;
                    const uint8_t w4[4] = {a[4 * s + lo], a[4 * s + 2 + lo], b[4 * s + lo], b[4 * s + 2 + lo]};
                    const uint8_t* got = scales + ((static_cast<size_t>(tile - t0) * quads + s / 4) * 16 + 2 * g + lo) * 16 + 4 * (s % 4);
                    if (std::memcmp(got, w4, 4)) return false;
                }
    }
    return true;
}

// The converted n-gram table, written here from its description (src/load/README): what one row decodes to, in units of
// weight_scale, and the least squared error any scale and sign could give each of its 8 blocks.
struct NgramCheck {
    int bits, heads, group;                   // scale bytes of a row, values per scale byte
    double value[256];                        // of an E4M3 byte
    std::vector<double> least;                // [scale byte][256]: squared distance to the nearest code
    double err = 0, energy = 0, best = 0;     // over all rows checked
    size_t rows = 0, blocks = 0, beaten = 0;  // beaten: blocks for which another scale is nearer (by more than 0.01 %)

    explicit NgramCheck(int bits) : bits(bits), heads(bits == 5 ? 4 : 8), group(128 / heads), least(256 * 256) {
        for (int b = 0; b < 256; ++b) {
            const int e = b >> 3 & 15, m = b & 7;
            value[b] = (b & 128 ? -1 : 1) * (e ? std::ldexp(8 + m, e - 10) : std::ldexp(m, -9));
        }
        for (int s = 0; s < 256; ++s)
            for (int b = 0; b < 256; ++b) {
                double d = 1e300;
                for (int n = 0; n < 1 << bits; ++n) d = std::min(d, std::pow(load::ngram_code_value(bits, s, n) - value[b], 2));
                least[s * 256 + b] = d;
            }
    }
    // false: a code is not the nearest of its scale
    bool row(const uint8_t* got, const uint8_t* file) {
        bool ok = true;
        for (int blk = 0; blk < heads; ++blk) {
            double d = 0, nearest = 0, any = 1e300;
            for (int s = 0; s < 256; ++s) {
                double sum = 0;
                for (int i = 0; i < group; ++i) sum += least[s * 256 + file[group * blk + i]];
                any = std::min(any, sum);
                if (s == got[blk]) nearest = sum;
            }
            for (int i = 0; i < group; ++i) {
                const int k = group * blk + i;
                const int n = (got[heads + k / 2] >> (4 * (k & 1)) & 15) + (bits == 5 ? (got[heads + 64 + k / 8] >> (k & 7) & 1) * 16 : 0);
                const double x = value[file[k]];
                d += std::pow(load::ngram_code_value(bits, got[blk], n) - x, 2), energy += x * x;
            }
            ok = ok && d <= nearest * 1.0001 + 1e-9;
            beaten += d > any * 1.0001;
            err += d, best += any, ++blocks;
        }
        ++rows;
        return ok;
    }
};

}  // namespace

int main(int argc, char** argv) {
    const auto t_start = test::Clock::now();
    bool quick = false;
    load::LoadOptions options;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--ngram-bits") && i + 1 < argc) options.ngram_bits = std::atoi(argv[++i]);
    auto loaded = test::load_all(options);
    if (!loaded) return test::die(loaded.error());
    const load::Weights& w = *loaded->weights;
    const load::LoadPlan& plan = w.plan();
    test::Checks ck;

    // ---- 1. the tensor lists
    auto t = test::Clock::now();
    const std::filesystem::path spec = std::filesystem::path(FP4_REPO_DIR) / "docs" / "spec";
    size_t placed = 0, skipped = 0;
    for (int which = 0; which < 2; ++which) {
        const auto rows = read_tsv(spec / (which == 0 ? "tensors-main.tsv" : "tensors-drafter.tsv"));
        const model::TensorIndex& idx = which == 0 ? plan.main : plan.drafter;
        ck.expect(rows.size() == idx.tensors().size(), "%s: tsv lists %zu tensors, the index has %zu",
                  which == 0 ? "main" : "drafter", rows.size(), idx.tensors().size());
        for (const TsvRow& r : rows) {
            const model::TensorInfo* ti = idx.find(r.name);
            if (!ck.expect(ti != nullptr, "%s not in the index", r.name.c_str())) continue;
            ck.expect(model::dtype_name(ti->dtype) == r.dtype && ti->shape_text() == r.shape && ti->bytes == r.bytes &&
                          ti->offset == r.offset && idx.files()[ti->file].filename().string() == r.file,
                      "%s: index says %s %s %llu bytes at %llu, tsv %s %s %llu at %llu", r.name.c_str(),
                      std::string(model::dtype_name(ti->dtype)).c_str(), ti->shape_text().c_str(),
                      (unsigned long long)ti->bytes, (unsigned long long)ti->offset, r.dtype.c_str(), r.shape.c_str(),
                      (unsigned long long)r.bytes, (unsigned long long)r.offset);
            const load::WeightRef* ref = which == 0 ? w.find(r.name) : w.find_drafter(r.name);
            const bool skip = which == 0 && (r.name.starts_with("model.visual.") || r.name.starts_with("mtp."));
            if (ck.expect(ref && (ref->where == load::Where::skip) == skip && (skip || ref->ptr),
                          "%s: placement %d, expected %s", r.name.c_str(), ref ? (int)ref->where : -1, skip ? "skipped" : "placed"))
                (skip ? skipped : placed)++;
        }
    }
    std::printf("\n1. tensor lists: %zu placed, %zu skipped (vision, MTP) - %.2f s\n", placed, skipped, test::since(t));

    // file views
    std::vector<std::unique_ptr<test::FileView>> main_files, drafter_files;
    for (const auto& f : plan.main.files()) main_files.push_back(std::make_unique<test::FileView>(f));
    for (const auto& f : plan.drafter.files()) drafter_files.push_back(std::make_unique<test::FileView>(f));
    for (auto& v : main_files) ck.expect(v->data() != nullptr, "cannot map a main checkpoint file");
    for (auto& v : drafter_files) ck.expect(v->data() != nullptr, "cannot map the drafter file");
    auto file_bytes = [&](const model::TensorInfo& ti, bool drafter) {
        return (drafter ? drafter_files : main_files)[ti.file]->data() + ti.offset;
    };

    // ---- 2. dense tensors, embedding, drafter: every byte
    t = test::Clock::now();
    std::vector<uint8_t> buf;
    uint64_t dense_bytes = 0;
    size_t dense_count = 0, kinds_bf16 = 0;
    for (int which = 0; which < 2; ++which) {
        const model::TensorIndex& idx = which == 0 ? plan.main : plan.drafter;
        for (const model::TensorInfo& ti : idx.tensors()) {
            const load::WeightRef* ref = which == 0 ? w.find(ti.name) : w.find_drafter(ti.name);
            if (!ref || ref->where == load::Where::skip || ref->layout != load::Layout::as_stored) continue;
            if (ti.name.find(".mlp.experts.") != std::string::npos || ti.name.find("ngram_embedding.shard_") != std::string::npos)
                continue;
            const uint8_t* got = static_cast<const uint8_t*>(ref->host);
            if (ref->where == load::Where::device) {
                buf.resize(ti.bytes);
                if (cudaMemcpy(buf.data(), ref->ptr, ti.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return test::die({"cudaMemcpy failed"});
                got = buf.data();
            }
            ck.expect(std::memcmp(got, file_bytes(ti, which == 1), ti.bytes) == 0, "%s: loaded bytes differ from the file", ti.name.c_str());
            if (ref->host && ref->where == load::Where::device)   // a host-copied constant: compare that copy too
                ck.expect(std::memcmp(ref->host, file_bytes(ti, which == 1), ti.bytes) == 0, "%s: host copy differs", ti.name.c_str());
            dense_bytes += ti.bytes;
            ++dense_count;
            kinds_bf16 += ti.dtype == model::DType::bf16;
        }
    }
    std::printf("2. dense, embedding, drafter: %zu tensors (%zu BF16), %.2f GB compared byte for byte - %.2f s\n", dense_count,
                kinds_bf16, dense_bytes / 1e9, test::since(t));

    // ---- 3. n-gram table
    t = test::Clock::now();
    std::mt19937_64 rng(20261208);
    const load::Region& ngram = plan.regions[plan.ngram_region];
    size_t shards = 0;
    std::unordered_map<uint64_t, std::vector<uint64_t>> borders;   // --ngram-bits: shard offset in the table -> rows where a piece begins
    const bool coded = options.ngram_bits < 8;
    const uint64_t row_bytes = options.ngram_bits == 5 ? 84 : 72;   // coded
    if (coded)
        for (const load::Piece& pc : plan.pieces)
            if (pc.layout == load::Layout::ngram_codes) borders[pc.dst_offset].push_back(pc.tofs / 128);
    NgramCheck codes(options.ngram_bits);
    for (const model::TensorInfo& ti : plan.main.tensors()) {
        const auto pos = ti.name.find("ngram_embedding.shard_");
        if (pos == std::string::npos) continue;
        const int k = std::atoi(ti.name.c_str() + pos + 22);
        if (coded) {
            const uint64_t rows = ti.bytes / 128, at = static_cast<uint64_t>(k) * rows * row_bytes;
            const uint8_t* table = static_cast<const uint8_t*>(ngram.host) + at;
            const uint8_t* file = file_bytes(ti, false);
            const load::WeightRef* ref = w.find(ti.name);
            ck.expect(ref && ref->host == table, "%s: reference does not point to shard %d of the table", ti.name.c_str(), k);
            std::vector<uint64_t> check = {0, rows - 1};
            for (uint64_t r : borders[at])
                if (r) check.push_back(r - 1), check.push_back(r);
            for (int r = 0; r < 64; ++r) check.push_back(rng() % rows);
            bool ok = true;
            for (uint64_t r : check) ok = codes.row(table + r * row_bytes, file + r * 128) && ok;
            ck.expect(ok, "%s: a converted row of shard %d is not the nearest to the file's", ti.name.c_str(), k);
            ++shards;
            continue;
        }
        const uint8_t* table = static_cast<const uint8_t*>(ngram.host) + static_cast<size_t>(k) * ti.bytes;
        const uint8_t* file = file_bytes(ti, false);
        const load::WeightRef* ref = w.find(ti.name);
        ck.expect(ref && ref->host == table, "%s: reference does not point to shard %d of the table", ti.name.c_str(), k);
        bool ok = std::memcmp(table, file, 65536) == 0 && std::memcmp(table + ti.bytes - 65536, file + ti.bytes - 65536, 65536) == 0;
        const uint64_t rows = ti.bytes / 128;
        for (int r = 0; r < 64 && ok; ++r) {
            const uint64_t row = rng() % rows;
            ok = std::memcmp(table + row * 128, file + row * 128, 128) == 0;
        }
        ck.expect(ok, "%s: n-gram shard %d differs from the file", ti.name.c_str(), k);
        ++shards;
    }
    if (coded) {
        std::printf("3. n-gram table in %d bits: %zu shards, %zu rows (ends, every block border, 64 random each): squared error %.5f of "
                    "the rows' energy (best of all scales %.5f; %zu of %zu blocks have a nearer one) - %.2f s\n",
                    options.ngram_bits, shards, codes.rows, codes.err / codes.energy, codes.best / codes.energy, codes.beaten, codes.blocks,
                    test::since(t));
        ck.expect(codes.err / codes.energy < (options.ngram_bits == 5 ? 0.0009 : 0.0036) && codes.beaten < codes.blocks / 200, "converted n-gram table: the error is too large");
        // the kernel alone, on one 4 MiB block of pinned memory (shard 0) into rows of pinned memory, as in a load
        constexpr uint32_t kBlock = 4u << 20;
        load::NgramSearch h;
        load::ngram_search(options.ngram_bits, &h);
        void *search = nullptr, *pin = nullptr, *out = nullptr;
        cudaEvent_t a = nullptr, b = nullptr;
        float ms = 0;
        const model::TensorInfo* s0 = plan.main.find("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
        const cudaStream_t s = loaded->stream.get();
        if (ck.expect(s0 && cudaMalloc(&search, sizeof h) == cudaSuccess &&
                          cudaMemcpyAsync(search, &h, sizeof h, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess &&
                          cudaHostAlloc(&pin, kBlock + 4096, cudaHostAllocMapped) == cudaSuccess &&
                          cudaHostAlloc(&out, kBlock, cudaHostAllocMapped) == cudaSuccess && cudaEventCreate(&a) == cudaSuccess &&
                          cudaEventCreate(&b) == cudaSuccess,
                      "conversion speed: no memory")) {
            std::memcpy(pin, file_bytes(*s0, false), kBlock);
            auto* piece = reinterpret_cast<load::GpuPiece*>(static_cast<uint8_t*>(pin) + kBlock);
            *piece = {reinterpret_cast<uint64_t>(out), 0, 0, kBlock, load::kNgramCodes, 0};
            for (int rep = 0; rep < 2; ++rep) {
                cudaEventRecord(a, s);
                for (int i = 0; i < 64; ++i) load::enqueue_ngram_codes(options.ngram_bits, piece, 1, static_cast<uint8_t*>(pin), static_cast<load::NgramSearch*>(search), s);
                cudaEventRecord(b, s);
                cudaEventSynchronize(b);
            }
            cudaEventElapsedTime(&ms, a, b);
            size_t differ = 0, first = 0, wrong_load = 0, wrong_here = 0;
            NgramCheck in_load(options.ngram_bits), here(options.ngram_bits);
            for (size_t r = kBlock / 128; r-- > 0;) {
                const uint8_t *x = static_cast<const uint8_t*>(ngram.host) + r * row_bytes, *y = static_cast<uint8_t*>(out) + r * row_bytes;
                if (!std::memcmp(x, y, row_bytes)) continue;
                ++differ, first = r;
                wrong_load += !in_load.row(x, file_bytes(*s0, false) + r * 128), wrong_here += !here.row(y, file_bytes(*s0, false) + r * 128);
            }
            ck.expect(ms > 0 && differ == 0, "conversion kernel: %zu of %u rows are not the load's (the first: row %zu; not the nearest codes: %zu in the load, %zu here)",
                      differ, kBlock / 128, first, wrong_load, wrong_here);
            std::printf("   conversion kernel: %.0f us per 4 MiB block, %.1f GB/s\n", 1e3 * ms / 64, 64.0 * kBlock / (ms * 1e6));
        }
        cudaEventDestroy(a), cudaEventDestroy(b), cudaFree(search), cudaFreeHost(pin), cudaFreeHost(out);
    } else {
        std::printf("3. n-gram table: %zu shards, ends + 64 random rows each - %.2f s\n", shards, test::since(t));
    }

    // ---- 4. expert scalars, 5. one tile of every expert matrix, 6. whole sampled experts
    t = test::Clock::now();
    const model::TextConfig& c = plan.config;
    const int H = c.hidden, I = c.moe_intermediate;
    size_t scalars = 0, tiles = 0, full = 0;
    double t_tiles = 0, t_full = 0;
    std::vector<uint8_t> dcodes, dscales;
    const char* proj_name[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int L = 0; L < c.layers; ++L) {
        const load::ExpertLayer x = w.experts(L);
        std::vector<int> sample = {0, c.experts - 1, static_cast<int>(rng() % c.experts)};
        if (!quick) sample.push_back(static_cast<int>(rng() % c.experts)), sample.push_back(static_cast<int>(rng() % c.experts));
        if (quick) sample = {static_cast<int>(rng() % c.experts)};
        if (L == 9) sample.push_back(215);
        if (L == 12) sample.push_back(97);
        for (int e = 0; e < c.experts; ++e) {
            const std::string prefix = std::format("model.language_model.layers.{}.mlp.experts.{}.", L, e);
            for (int m = 0; m < 3; ++m) {
                const std::string base = prefix + proj_name[m] + ".";
                const model::TensorInfo* tw = plan.main.find(base + "weight");
                const model::TensorInfo* ts = plan.main.find(base + "weight_scale");
                const model::TensorInfo* t2 = plan.main.find(base + "weight_scale_2");
                const model::TensorInfo* ti = plan.main.find(base + "input_scale");
                if (!ck.expect(tw && ts && t2 && ti, "%s*: missing", base.c_str())) continue;
                ck.expect(std::memcmp(&x.scale2_host[e * 3 + m], file_bytes(*t2, false), 4) == 0 &&
                              std::memcmp(&x.input_scale_host[e * 3 + m], file_bytes(*ti, false), 4) == 0,
                          "%s: scalars differ", base.c_str());
                scalars += 2;
                // the matrix description points where the layer view says
                const model::MatrixDesc md = w.matrix(base + "weight");
                const uint64_t code_off = e * x.code_stride + (m == 2 ? x.down_codes : static_cast<uint64_t>(m) * I * H / 2);
                const uint64_t scale_off = e * x.scale_stride + (m == 2 ? x.down_scales : static_cast<uint64_t>(m) * I * H / 16);
                const uint32_t R = m == 2 ? H : I, K = m == 2 ? I : H;
                ck.expect(md.fmt == model::Format::nvfp4_frag && md.rows == (int)R && md.cols == (int)K &&
                              md.w == x.codes + code_off && md.scale == x.scales + scale_off && md.scale2 == x.scale2_host[e * 3 + m],
                          "%s: matrix description is wrong", base.c_str());
                // one random tile of every matrix (every 8th matrix with --quick)
                if (!quick || (e * 3 + m) % 8 == 0) {
                    const auto a = test::Clock::now();
                    const uint32_t tile = static_cast<uint32_t>(rng() % (R / 16));
                    const size_t tile_codes = static_cast<size_t>(K / 64) * 512, tile_scales = static_cast<size_t>(K / 256) * 256;
                    dcodes.resize(tile_codes);
                    dscales.resize(tile_scales);
                    cudaMemcpy(dcodes.data(), x.codes + code_off + tile * tile_codes, tile_codes, cudaMemcpyDeviceToHost);
                    cudaMemcpy(dscales.data(), x.scales + scale_off + tile * tile_scales, tile_scales, cudaMemcpyDeviceToHost);
                    ck.expect(check_tiles(dcodes.data(), dscales.data(), file_bytes(*tw, false) + tile * 16ull * (K / 2),
                                          file_bytes(*ts, false) + tile * 16ull * (K / 16), K, tile, tile + 1),
                              "%s: tile %u differs from the file after un-permuting", base.c_str(), tile);
                    ++tiles;
                    t_tiles += test::since(a);
                }
            }
            // whole sampled experts
            if (std::find(sample.begin(), sample.end(), e) == sample.end()) continue;
            const auto a = test::Clock::now();
            dcodes.resize(x.code_stride);
            dscales.resize(x.scale_stride);
            cudaMemcpy(dcodes.data(), x.codes + e * x.code_stride, x.code_stride, cudaMemcpyDeviceToHost);
            cudaMemcpy(dscales.data(), x.scales + e * x.scale_stride, x.scale_stride, cudaMemcpyDeviceToHost);
            for (int m = 0; m < 3; ++m) {
                const std::string base = prefix + proj_name[m] + ".";
                const uint32_t R = m == 2 ? H : I, K = m == 2 ? I : H;
                const uint64_t co = m == 2 ? x.down_codes : static_cast<uint64_t>(m) * I * H / 2;
                const uint64_t so = m == 2 ? x.down_scales : static_cast<uint64_t>(m) * I * H / 16;
                ck.expect(check_tiles(dcodes.data() + co, dscales.data() + so, file_bytes(*plan.main.find(base + "weight"), false),
                                      file_bytes(*plan.main.find(base + "weight_scale"), false), K, 0, R / 16),
                          "%s: whole matrix differs from the file after un-permuting", base.c_str());
            }
            ++full;
            t_full += test::since(a);
        }
    }
    std::printf("4-6. experts: %zu scalars, %zu random tiles (%.2f s), %zu whole experts incl. L9 E215 and L12 E97 (%.2f s) - %.2f s\n",
                scalars, tiles, t_tiles, full, t_full, test::since(t));

    // a negative control: the check must see a one-nibble change
    {
        const load::ExpertLayer x = w.experts(0);
        dcodes.resize(x.code_stride);
        dscales.resize(x.scale_stride);
        cudaMemcpy(dcodes.data(), x.codes, x.code_stride, cudaMemcpyDeviceToHost);
        cudaMemcpy(dscales.data(), x.scales, x.scale_stride, cudaMemcpyDeviceToHost);
        dcodes[777] ^= 0x10;
        const model::TensorInfo* tw = plan.main.find("model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
        const model::TensorInfo* ts = plan.main.find("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale");
        ck.expect(!check_tiles(dcodes.data(), dscales.data(), file_bytes(*tw, false), file_bytes(*ts, false), H, 0, I / 16),
                  "negative control: a flipped nibble went unnoticed");
    }

    std::printf("\n%d checks passed, %d failed; %.1f s until here (freeing the memory at exit follows)\n", ck.passed, ck.failed,
                test::since(t_start));
    std::printf("RESULT %s\n", ck.failed ? "FAIL" : "PASS");
    std::fflush(stdout);
    return ck.failed ? 1 : 0;
}
