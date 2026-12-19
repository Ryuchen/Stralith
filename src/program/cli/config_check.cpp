// src/program/cli/config_check.cpp - `stralith config check FILE`: the server's own reader of a --config file (serve/config.py),
// run by serve/config_check.py without starting the server.
#include "doctor.hpp"

#include "stralith/log.hpp"
#include "stralith/platform/file.hpp"
#include "stralith/platform/process.hpp"
#include "stralith/platform/system.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace stralith::program::cli {

int config_subcommand(int argc, char** argv) {
    constexpr const char* kTag = "stralith config";
    const char* usage = "usage: stralith config check FILE [--json] [--python PY]";
    if (argc < 4 || std::strcmp(argv[2], "check") != 0) {
        stralith::log::error(kTag, "%s", usage);
        return 2;
    }
    std::string file, python;
    bool json = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json") json = true;
        else if (a == "--python" && i + 1 < argc) python = argv[++i];
        else if (!a.empty() && a[0] != '-' && file.empty()) file = a;
        else {
            stralith::log::error(kTag, "%s", usage);
            return 2;
        }
    }
    if (file.empty()) {
        stralith::log::error(kTag, "%s", usage);
        return 2;
    }
    // the working directory changes below: the file's path must not depend on it
    std::string real;
    if (!stralith::platform::absolute_path(file, real)) {
        stralith::log::error(kTag, "the path '%s' cannot be made absolute: give the path of a stralith_config.json", file.c_str());
        return 2;
    }
    const std::string exe = stralith::platform::module_path();
    const std::string root = stralith::platform::install_root();
    if (exe.empty() || root.empty()) {
        stralith::log::error(kTag, "cannot find this binary and the directory above it");
        return 2;
    }
    if (python.empty()) python = stralith::platform::python_interpreter(root);
    if (stralith::platform::set_working_dir(root) != 0) {
        stralith::log::error(kTag, "cannot enter %s", root.c_str());
        return 2;
    }
    std::vector<std::string> py = {python, "-m", "serve.config_check", real, "--engine-bin", exe};
    if (json) py.push_back("--json");
    const int code = stralith::platform::spawn_and_wait(py);
    if (code == -1) {
        stralith::log::error(kTag, "Python (%s) was not found: run `uv sync` in %s, or name an interpreter with --python",
                           python.c_str(), root.c_str());
        return 2;
    }
    if (code != 0 && code != 1) {
        stralith::log::error(kTag, "%s did not run serve/config_check.py (exit code %d): run `uv sync` in %s, or name an interpreter with --python",
                           python.c_str(), code, root.c_str());
        return 2;
    }
    return code;
}

}  // namespace stralith::program::cli
