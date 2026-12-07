"""Derive a token-journalled CPU probe from the existing native runtime source."""
from pathlib import Path
root=Path(__file__).resolve().parent
source=Path(r'C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\campaign_dec06\four_seats_native_cpu.cpp')
code=source.read_text(encoding='utf8')
def replace(a,b):
    global code
    if code.count(a)!=1: raise ValueError('unexpected native source: '+a)
    code=code.replace(a,b)
replace('        cp.n_threads = 6;\n        cp.n_threads_batch = 6;',
        '        cp.n_threads = 2;\n        cp.n_threads_batch = 2;')
replace('            if (tokens.size() > cp.n_batch || generate < 1 || tokens.size() + generate > static_cast<size_t>(capacity)) {',
        '            const auto resume_ids = row.value("resume_ids", std::vector<llama_token>{});\n            if (tokens.size() > cp.n_batch || generate < 0 || (generate == 0 && resume_ids.empty()) || tokens.size() + resume_ids.size() + generate > static_cast<size_t>(capacity)) {')
replace('                std::vector<llama_token> generated;\n                const bool fingerprint_decode',
'''                std::vector<llama_token> generated;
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
                const bool fingerprint_decode''')
replace('                    generated.push_back(best);\n                    if (step + 1 < generate) {',
'''                    generated.push_back(best);
                    journal << json({{"index", generated.size()}, {"token", best}}).dump() << std::endl;
                    if (!journal) throw std::runtime_error("Token journal write failed");
                    if (step + 1 < generate) {''')
path=root/'q4_long_boolean_cpu.cpp'; path.write_text(code,encoding='utf8',newline='\n')
print('Prepared token-journalled greedy CPU runtime source.')
