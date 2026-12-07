#include "llama.h"
#include "nlohmann/json.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
using nlohmann::json;
static std::vector<llama_token> tokens(const llama_vocab *v,const std::string &s) {
    std::vector<llama_token> out(s.size()+16);
    int n=llama_tokenize(v,s.data(),static_cast<int32_t>(s.size()),out.data(),static_cast<int32_t>(out.size()),false,true);
    if(n<1) throw std::runtime_error("tokenization failed");
    out.resize(n); return out;
}
int main(int argc,char **argv) {
    try {
        if(argc!=3) throw std::runtime_error("usage: tokenizer MODEL INPUT_JSONL");
        llama_backend_init();
        auto p=llama_model_default_params(); p.vocab_only=true; p.n_gpu_layers=0;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],p),llama_model_free);
        if(!model) throw std::runtime_error("vocabulary load failed");
        auto *v=llama_model_get_vocab(model.get()); std::ifstream f(argv[2]);
        if(!f) throw std::runtime_error("missing inputs");
        for(std::string line;std::getline(f,line);) {
            auto row=json::parse(line); std::string prompt=row.at("rendered"); auto base=tokens(v,prompt);
            json options=json::object(); bool aligned=true;
            for(const std::string tag:row.at("options").get<std::vector<std::string>>()) {
                auto t=tokens(v,prompt+" "+tag);
                if(t.size()!=base.size()+1 || !std::equal(base.begin(),base.end(),t.begin())) { aligned=false; options[tag]=nullptr; }
                else options[tag]=t.back();
            }
            std::cout<<json({{"id",row.at("id")},{"prompt_tokens",base.size()},{"aligned",aligned},{"option_ids",options}}).dump()<<std::endl;
        }
        return 0;
    } catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
