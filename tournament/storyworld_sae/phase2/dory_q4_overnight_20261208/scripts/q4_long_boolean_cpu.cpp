#include "ggml-backend.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using nlohmann::json;
using slots = std::map<std::string, std::vector<float>>;
using tensors = std::map<std::string, slots>;

struct observation {
    std::map<std::string, int> positions;
    tensors writes, captured;
    std::set<std::string> verified;
    bool capture = false, observe = false;
    std::string error;
};

static bool is_source_tensor(const std::string &name) {
    const auto prefix = name.substr(0, 11);
    return (prefix == "dory_src_k-" || prefix == "dory_src_v-") && name.size() > prefix.size() &&
           std::all_of(name.begin() + prefix.size(), name.end(), [](char c) { return c >= '0' && c <= '9'; });
}

static bool observe_source(ggml_tensor *tensor, bool ask, void *opaque) {
    auto &run = *static_cast<observation *>(opaque);
    const std::string name = ggml_get_name(tensor);
    const auto patch = run.writes.find(name);
    const bool wanted = is_source_tensor(name) && (run.observe || patch != run.writes.end());
    if (ask || !wanted) {
        return wanted || !ask;
    }
    if (tensor->type != GGML_TYPE_F32 || tensor->ne[0] != 256 || tensor->ne[1] != 4 ||
        tensor->ne[3] != 1 || tensor->nb[0] != sizeof(float)) {
        run.error = "Unexpected tensor layout at " + name;
        return false;
    }
    for (const auto &[role, position] : run.positions) {
        const auto requested = patch == run.writes.end() ? slots::const_iterator{} : patch->second.find(role);
        const bool write = patch != run.writes.end() && requested != patch->second.end();
        if (!run.capture && !write) {
            continue;
        }
        if (position < 0 || position >= tensor->ne[2] || (write && requested->second.size() != 1024)) {
            run.error = "Invalid tensor position or write shape at " + name + "/" + role;
            return false;
        }
        std::vector<float> result(1024);
        for (int head = 0; head < 4; ++head) {
            const auto offset = position * tensor->nb[2] + head * tensor->nb[1];
            if (write) {
                ggml_backend_tensor_set(tensor, requested->second.data() + head * 256, offset, 256 * sizeof(float));
            }
            ggml_backend_tensor_get(tensor, result.data() + head * 256, offset, 256 * sizeof(float));
        }
        if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }) ||
            (write && result != requested->second)) {
            run.error = "Non-finite values or inexact writeback at " + name + "/" + role;
            return false;
        }
        if (write) {
            run.verified.insert(name + "/" + role);
        }
        if (run.capture) {
            run.captured[name][role] = std::move(result);
        }
    }
    return true;
}

static std::string piece(const llama_vocab *vocab, llama_token token) {
    char buffer[1024];
    const int count = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
    if (count < 0) {
        throw std::runtime_error("Token piece exceeds buffer");
    }
    return std::string(buffer, count);
}

static std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text, unsigned capacity) {
    std::vector<llama_token> tokens(capacity);
    const int count = llama_tokenize(vocab, text.data(), static_cast<int32_t>(text.size()),
                                     tokens.data(), static_cast<int32_t>(tokens.size()), false, true);
    if (count < 1) {
        throw std::runtime_error("Prompt exceeds context or is empty");
    }
    tokens.resize(count);
    return tokens;
}

static std::map<std::string, int> locate(const llama_vocab *vocab, const std::string &prompt,
                                       const std::vector<llama_token> &tokens,
                                       const std::map<std::string, int> &offsets) {
    if (offsets.empty()) {
        return {};
    }
    std::string reconstructed;
    std::map<std::string, int> positions;
    for (int position = 0; position < static_cast<int>(tokens.size()); ++position) {
        const auto bytes = piece(vocab, tokens[position]);
        for (const auto &[role, offset] : offsets) {
            if (offset >= static_cast<int>(reconstructed.size()) &&
                offset < static_cast<int>(reconstructed.size() + bytes.size())) {
                positions[role] = position;
            }
        }
        reconstructed += bytes;
    }
    if (reconstructed != prompt || positions.size() != offsets.size() ||
        std::any_of(positions.begin(), positions.end(), [&](const auto &mark) {
            return mark.second >= static_cast<int>(tokens.size()) - 1;
        })) {
        throw std::runtime_error("Source position reconstruction failed");
    }
    return positions;
}

static std::string fingerprint(const float *logits, int count) {
    uint64_t hash = 14695981039346656037ull;
    for (int i = 0; i < count; ++i) {
        uint32_t bits;
        static_assert(sizeof(bits) == sizeof(float));
        std::memcpy(&bits, logits + i, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 255u;
            hash *= 1099511628211ull;
        }
    }
    return std::to_string(hash);
}

static const float *get_logits(llama_context *ctx, int count) {
    const float *values = llama_get_logits_ith(ctx, -1);
    if (values == nullptr || !std::all_of(values, values + count, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("Missing or non-finite logits");
    }
    return values;
}

int main(int argc, char **argv) {
    try {
        if (argc < 5 || argc > 6) {
            throw std::runtime_error("Usage: source_kv MODEL LOOPS GPU_LAYERS INPUT_JSONL [CONTEXT]");
        }
        const int loops = std::stoi(argv[2]);
        const int capacity = argc == 6 ? std::stoi(argv[5]) : 512;
        if (loops < 1 || loops > 4 || capacity < 128 || capacity > 4096) {
            throw std::runtime_error("Unsupported loop count or context");
        }
        std::ifstream file;
        std::istream *input = &std::cin;
        if (std::string(argv[4]) != "-") {
            file.open(argv[4]);
            if (!file) {
                throw std::runtime_error("Cannot read prompt input");
            }
            input = &file;
        }
        ggml_backend_load_all();
        llama_backend_init();
        llama_model_kv_override overrides[2]{};
        std::strcpy(overrides[0].key, "dory.num_loops");
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        overrides[0].val_i64 = loops;
        auto mp = llama_model_default_params();
        mp.kv_overrides = overrides;
        mp.n_gpu_layers = std::stoi(argv[3]);
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        if (!model) {
            throw std::runtime_error("Failed to load model");
        }
        observation run;
        auto cp = llama_context_default_params();
        cp.n_ctx = capacity;
        cp.n_batch = capacity;
        int prefill_ubatch = 512;
        if (const char * setting = std::getenv("DORY_CPU_PREFILL_UBATCH")) {
            if (mp.n_gpu_layers != 0 || std::string(setting) != "256") {
                throw std::runtime_error("Unsupported Dory CPU prefill microbatch");
            }
            prefill_ubatch = 256;
        }
        cp.n_ubatch = std::min(prefill_ubatch, capacity);
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.cb_eval = observe_source;
        cp.cb_eval_user_data = &run;
        std::unique_ptr<llama_context, decltype(&llama_free)> context(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!context) {
            throw std::runtime_error("Failed to create model context");
        }
        const llama_vocab *vocab = llama_model_get_vocab(model.get());
        const int count = llama_vocab_n_tokens(vocab);
        const auto memory = llama_get_memory(context.get());
        char sliding_window[32]{};
        const int window_length = llama_model_meta_val_str(model.get(), "dory.attention.sliding_window",
                                                            sliding_window, sizeof(sliding_window));
        const int reuse_window = window_length > 0 && window_length < static_cast<int>(sizeof(sliding_window))
                               ? std::atoi(sliding_window) : 0;
        std::vector<llama_token> cached_prompt;
        llama_pos cached_positions = 0;
        size_t cached_alignment = 0;
        for (std::string line; std::getline(*input, line);) {
            const json row = json::parse(line);
            const std::string op = row.value("op", std::string());
            if (op == "set_cpu_threads") {
                const int decode = row.at("decode");
                const int prefill = row.at("prefill");
                if (mp.n_gpu_layers != 0 || decode < 1 || decode > 12 || prefill < 1 || prefill > 12) {
                    throw std::runtime_error("Invalid Dory CPU thread configuration");
                }
                llama_set_n_threads(context.get(), decode, prefill);
                std::cout << json({{"decode", llama_n_threads(context.get())},
                                  {"prefill", llama_n_threads_batch(context.get())}}).dump() << std::endl;
                continue;
            }
            if (op == "model_info") {
                const char * tmpl = llama_model_chat_template(model.get(), nullptr);
                if (tmpl == nullptr || std::strlen(tmpl) == 0) {
                    throw std::runtime_error("Checkpoint has no chat template");
                }
                std::cout << json({{"template", tmpl}, {"context_limit", capacity}, {"batch_limit", cp.n_batch},
                                  {"loops", loops}, {"prefill_ubatch", cp.n_ubatch}, {"sliding_window", reuse_window}}).dump() << std::endl;
                continue;
            }
            const std::string prompt = row.at("rendered");
            auto tokens = tokenize(vocab, prompt, capacity + 1);
            if (op == "tokenize") {
                std::cout << json({{"token_ids", tokens}, {"batch_limit", cp.n_batch}}).dump() << std::endl;
                continue;
            }
            const int generate = row.value("generate", 1);
            const auto resume_ids = row.value("resume_ids", std::vector<llama_token>{});
            if (tokens.size() > cp.n_batch || generate < 0 || (generate == 0 && resume_ids.empty()) || tokens.size() + resume_ids.size() + generate > static_cast<size_t>(capacity)) {
                throw std::runtime_error("Prompt plus continuation exceeds context or one prefill batch");
            }
            run = {};
            run.capture = row.value("capture_kv", false);
            run.observe = run.capture || row.value("observe_kv", false);
            run.writes = row.value("writes", tensors{});
            run.positions = locate(vocab, prompt, tokens, row.value("offsets", std::map<std::string, int>{}));
            std::set<std::string> wanted;
            for (const auto &[site, writes] : run.writes) {
                for (const auto &[role, values] : writes) {
                    if (!is_source_tensor(site) || !run.positions.count(role) ||
                        !std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); })) {
                        throw std::runtime_error("Invalid edit specification: " + site + "/" + role);
                    }
                    wanted.insert(site + "/" + role);
                }
            }
            const bool reuse = row.value("reuse_prefix", false) && row.contains("generate") && !row.contains("options") &&
                               !run.observe && run.writes.empty() && run.positions.empty();
            const bool request_alignment = row.contains("prefill_alignment");
            const auto alignment = row.value("prefill_alignment", cp.n_ubatch);
            if (request_alignment && (!reuse || mp.n_gpu_layers != 0 || alignment != 256 || cp.n_ubatch < alignment)) {
                throw std::runtime_error("Unsupported per-request Dory CPU prefill alignment");
            }
            const auto prefill_start = std::chrono::steady_clock::now();
            size_t reused = 0;
            // A previous decode beyond the window may have evicted old local-attention positions.
            if (reuse && cached_alignment == alignment && cached_positions > 0 && cached_positions <= reuse_window &&
                llama_memory_seq_pos_min(memory, 0) == 0 && llama_memory_seq_pos_max(memory, 0) + 1 == cached_positions) {
                const auto shared = static_cast<size_t>(std::mismatch(tokens.begin(), tokens.end(), cached_prompt.begin(), cached_prompt.end())
                                                       .first - tokens.begin());
                // Split at a cold-prefill boundary so both arms use the same microbatch shapes.
                // Full matches use the ordinary prefill path as well.
                if (shared < std::min(tokens.size(), cached_prompt.size())) {
                    reused = shared - shared % alignment;
                }
                if (reused > 0 && (!llama_memory_seq_rm(memory, 0, static_cast<llama_pos>(reused), -1) ||
                    llama_memory_seq_pos_max(memory, 0) + 1 != static_cast<llama_pos>(reused))) {
                    reused = 0;
                }
            }
            if (reused == 0) {
                llama_memory_clear(memory, true);
            }
            size_t start = reused;
            while (start < tokens.size()) {
                const auto remaining = tokens.size() - start;
                const auto chunk_count = request_alignment ? std::min<size_t>(remaining, alignment) : remaining;
                if (llama_decode(context.get(), llama_batch_get_one(tokens.data() + start, chunk_count)) != 0) {
                    throw std::runtime_error("Prefill decode failed");
                }
                start += chunk_count;
            }
            if (!run.error.empty() || wanted != run.verified ||
                (run.capture && (run.captured.size() != static_cast<size_t>(loops * 40) || run.positions.empty()))) {
                throw std::runtime_error("Incomplete prefill or exact KV coverage: " + run.error);
            }
            const auto prefill_time = std::chrono::steady_clock::now() - prefill_start;
            const float *logits = get_logits(context.get(), count);
            std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(nullptr, llama_sampler_free);
            if (row.contains("sample_seed")) {
                sampler.reset(llama_sampler_chain_init(llama_sampler_chain_default_params()));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(48));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_penalties(count, 64, 1.14f, 0.0f, 0.0f));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(0.82f));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(0.94f, 1));
                llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(row.at("sample_seed")));
            }
            llama_token best = sampler ? llama_sampler_sample(sampler.get(), context.get(), -1)
                                       : std::max_element(logits, logits + count) - logits;
            const std::string top = piece(vocab, best);
            json options = json::object();
            for (const auto &option : row.value("options", std::vector<std::string>{})) {
                const auto test = tokenize(vocab, prompt + " " + option, capacity + 1);
                if (test.size() != tokens.size() + 1 || !std::equal(tokens.begin(), tokens.end(), test.begin())) {
                    throw std::runtime_error("Candidate token does not align: " + option);
                }
                options[option] = {{"token", test.back()}, {"logit", logits[test.back()]}};
            }
            json output = {{"id", row.at("id")}, {"loops", loops}, {"text", top}, {"token_id", best},
                           {"full_head_fingerprint", fingerprint(logits, count)}, {"options", options},
                           {"prompt_ids", tokens}, {"positions", run.positions}, {"written", run.verified},
                           {"kv", run.captured}};
            if (row.contains("generate")) {
                std::string completion;
                std::vector<llama_token> generated;
                if (sampler && !resume_ids.empty()) throw std::runtime_error("Resume supports greedy decoding only");
                for (const auto saved : resume_ids) {
                    if (llama_vocab_is_eog(vocab, best) || best != saved) throw std::runtime_error("Resume prefix diverged from greedy decoding");
                    completion += piece(vocab, best);
                    generated.push_back(best);
                    if (llama_decode(context.get(), llama_batch_get_one(&best, 1)) != 0) throw std::runtime_error("Resume replay decode failed");
                    logits = get_logits(context.get(), count);
                    best = std::max_element(logits, logits + count) - logits;
                }
                const char * journal_path = std::getenv("Q4_TOKEN_JOURNAL");
                if (!journal_path) throw std::runtime_error("Token journal path is required");
                std::ofstream journal(journal_path, std::ios::app);
                if (!journal) throw std::runtime_error("Unable to open token journal");
                const bool fingerprint_decode = row.value("fingerprint_decode", false);
                if (fingerprint_decode) {
                    output["continuation_head_fingerprints"] = {output.at("full_head_fingerprint")};
                }
                run = {};
                for (int step = 0; step < generate && !llama_vocab_is_eog(vocab, best); ++step) {
                    completion += piece(vocab, best);
                    generated.push_back(best);
                    journal << json({{"index", generated.size()}, {"token", best}}).dump() << std::endl;
                    if (!journal) throw std::runtime_error("Token journal write failed");
                    if (step + 1 < generate) {
                        if (llama_decode(context.get(), llama_batch_get_one(&best, 1)) != 0) {
                            throw std::runtime_error("Continuation decode failed");
                        }
                        logits = get_logits(context.get(), count);
                        if (fingerprint_decode) {
                            output["continuation_head_fingerprints"].push_back(fingerprint(logits, count));
                        }
                        best = sampler ? llama_sampler_sample(sampler.get(), context.get(), -1)
                                       : std::max_element(logits, logits + count) - logits;
                    }
                }
                output["completion"] = completion;
                output["generated_ids"] = generated;
            }
            cached_positions = reuse ? llama_memory_seq_pos_max(memory, 0) + 1 : 0;
            cached_alignment = reuse ? alignment : 0;
            if (reuse) {
                cached_prompt = std::move(tokens);
            } else {
                cached_prompt.clear();
            }
            if (row.contains("reuse_prefix")) {
                output["prefill_reused_tokens"] = reused;
                output["prefill_seconds"] = std::chrono::duration<double>(prefill_time).count();
            }
            std::cout << output.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
