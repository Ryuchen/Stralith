// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "stralith/model/adapter.hpp"

namespace stralith::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, stralith::core::ModelFile& file, const stralith::model::ModelAdapter& adapter,
                stralith::model::Started& started);

}  // namespace stralith::program::serve
