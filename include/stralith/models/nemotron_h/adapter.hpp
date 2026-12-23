// include/stralith/models/nemotron_h/adapter.hpp - the Nemotron-H adapter factory the composition root registers.
#pragma once

#include "stralith/model/adapter.hpp"

#include <memory>

namespace stralith::models::nemotron_h {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// The dry run of a start (--gpu-plan's memory section): memory_plan.cpp.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

}  // namespace stralith::models::nemotron_h
