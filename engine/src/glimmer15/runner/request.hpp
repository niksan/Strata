#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace glimmer {
struct Options {
    bool stream=false, feedback=false, reuse=true;
    // Muse Glimmer 1.5 generation_config.json. Explicit zero selects greedy.
    double temperature=1.0, top_p=0.95, min_p=0;
    int top_k=64, image_rows=0;
    std::vector<uint16_t> image;
    std::mt19937_64 rng;
    int sample(const std::vector<float>& logits);
};
bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options=nullptr);
}
