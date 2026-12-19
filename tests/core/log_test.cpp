// include/stralith/log.hpp: the line each level renders. The writes themselves are one call each to stderr.
#include "stralith/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got == want;
    std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using stralith::log::Level;
    using stralith::log::render;
    is(render(Level::info, "stralith generate", "session is up (engine %s)", "1.2"),
       "stralith generate: session is up (engine 1.2)\n", "info keeps the tag and has no marker");
    is(render(Level::warning, "stralith serve", "RAM %d MiB low", 512), "stralith serve: warning: RAM 512 MiB low\n",
       "warning marker after the tag");
    is(render(Level::error, "stralith generate", "cannot open %s", "x.basalt"),
       "stralith generate: error: cannot open x.basalt\n", "error marker after the tag");
    is(render(Level::error, "stralith", "kernel: %s", "bad"), "stralith: error: kernel: bad\n", "a line of no area");
    is(render(Level::warning, "stralith-bench", "NVML is unavailable"), "stralith-bench: warning: NVML is unavailable\n",
       "a tool's own tag");
    is(render(Level::info, "stralith load", "plan %s%s %llu", "copy ", "cuda1", 4096ull),
       "stralith load: plan copy cuda1 4096\n", "a parsed progress line is unchanged");
    is(render(Level::info, "stralith serve", "%.0f%% of %lld", 12.0, 7ll), "stralith serve: 12% of 7\n", "percent signs");
    is(render(Level::info, "stralith", "%s", ""), "stralith: \n", "an empty message");
    const std::string longer(1500, 'x');
    is(render(Level::error, "stralith generate", "%s", longer.c_str()), "stralith generate: error: " + longer + "\n",
       "a message longer than the first buffer");
    is(render(Level::info, "stralith serve", "two\nlines"), "stralith serve: two\nlines\n", "an inner newline is kept");
    is(stralith::log::line(Level::warning, "stralith mtp", "text"), "stralith mtp: warning: text", "line() has no newline");

    // parse() reads back what render() wrote, and the older forms
    const auto parsed = [](const std::string& l) {
        stralith::log::Parsed p;
        if (!stralith::log::parse(l, p)) return std::string("not a log line");
        return std::string(p.level == Level::error ? "error" : p.level == Level::warning ? "warning" : "info") + "|" +
               p.tag + "|" + p.text;
    };
    is(parsed("stralith generate: error: no GPU"), "error|stralith generate|no GPU", "parse: error");
    is(parsed("stralith serve: warning: low RAM"), "warning|stralith serve|low RAM", "parse: warning");
    is(parsed("stralith load: cuda0 1 2"), "info|stralith load|cuda0 1 2", "parse: info");
    is(parsed("stralith: error: kernel: bad"), "error|stralith|kernel: bad", "parse: no area");
    is(parsed("stralith-bench: warning: NVML"), "warning|stralith-bench|NVML", "parse: a tool's tag");
    is(parsed("stralith error: old form"), "error|stralith|old form", "parse: older error form");
    is(parsed("stralith warning: old form"), "warning|stralith|old form", "parse: older warning form");
    is(parsed("stralith serve: no error here"), "info|stralith serve|no error here", "parse: the word error is no marker");
    is(parsed("CUDA error: out of memory"), "not a log line", "parse: a line of another writer");
    is(parsed("stralith (ms/window): x"), "not a log line", "parse: odd characters in the tag");
    return failures == 0 ? 0 : 1;
}
