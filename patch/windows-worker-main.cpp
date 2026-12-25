#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>
#include "parallel.h"
#include "worker.h"
#include "voice-file.h"

namespace irodori {
Values flag_values(const CommandLine & o, const Options & options, bool defaults) {
    Values values;
    for (const auto & [name, text] : o.flags) {
        if (!options.known(name)) throw std::runtime_error("unknown option " + name);
        if (defaults && name == "original_text") throw std::runtime_error("original_text belongs in a request");
        const JsonScalar v = text.empty() && options.boolean(name) ? JsonScalar(true) : options.parse(name, text);
        options.check(name, v);
        values[name] = v;
    }
    return values;
}
}
static std::string utf8(const wchar_t * arg) {
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, nullptr, 0, nullptr, nullptr);
    if (!n) throw std::runtime_error("invalid Unicode argument");
    std::string s(static_cast<size_t>(n), '\0');
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, arg, -1, s.data(), n, nullptr, nullptr))
        throw std::runtime_error("Unicode argument conversion failed");
    s.pop_back();
    return s;
}
int wmain(int argc, wchar_t **argv) {
    try {
        std::vector<std::string> a;
        for (int i=0; i<argc; ++i) a.push_back(utf8(argv[i]));
        if (a.size() == 2 && a[1] == "--help") {
            std::puts("irodori-cpu-worker worker MODEL.gguf [--low-memory] [--threads N] [--precision P] [--add-voice NAME=FILE]");
            return 0;
        }
        if (a.size() >= 2 && a[1] == "voice") {
            if (a.size() != 5) throw std::runtime_error("usage: irodori-cpu-worker voice MODEL.gguf REF.wav OUT.voice.gguf");
            const irodori::Gguf file(a[2]);
            irodori::VoiceRecipe recipe{{a[3]}, std::nullopt};
            recipe.lufs = irodori::model_lufs(file);
            const auto kernels = irodori::select_kernels(irodori::Precisions{});
            irodori::make_voice_file(file, kernels, recipe, a[4]);
            std::fprintf(stderr, "wrote %s\n", a[4].c_str());
            return 0;
        }
        if (a.size() < 3 || a[1] != "worker") throw std::runtime_error("expected worker MODEL.gguf");
        irodori::CommandLine o;
        o.model = a[2];
        for (size_t i=3; i<a.size(); ++i) {
            const auto key = a[i];
            if (key == "--low-memory") { o.low_memory = true; continue; }
            if (key != "--threads" && key != "--precision" && key != "--add-voice") throw std::runtime_error("unknown flag " + key);
            if (++i == a.size()) throw std::runtime_error("missing value for " + key);
            if (key == "--add-voice") {
                const auto eq = a[i].find('=');
                if (eq == std::string::npos || eq == 0) throw std::runtime_error("invalid --add-voice, expected NAME=FILE");
                o.voices[a[i].substr(0, eq)] = a[i].substr(eq + 1);
            }
            else if (key == "--precision") o.precision = irodori::parse_precisions(a[i]);
            else {
                size_t used = 0;
                o.threads = std::stoi(a[i], &used);
                if (used != a[i].size() || o.threads < 1 || o.threads > 64) throw std::runtime_error("invalid thread count");
            }
        }
        if (o.low_memory) irodori::configure_low_memory_allocator();
        if (o.threads) irodori::set_threads(o.threads);
        const char *why = nullptr;
        const auto kernels = irodori::select_kernels(o.precision, &why);
        std::fprintf(stderr, "kernels: %s (%s)\n", kernels.name, why);
        const irodori::Gguf model(o.model);
        irodori::Synthesizer synth(model, kernels, o.precision, o.low_memory);
        const irodori::Options options(model, synth);
        return irodori::worker(o, synth, options, model);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
