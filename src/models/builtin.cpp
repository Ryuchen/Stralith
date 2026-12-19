#include "stralith/models/builtin.hpp"

#include "stralith/model/adapter.hpp"

#include <memory>

// One STRALITH_BUILT_MODEL(<arch>) line per model in STRALITH_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is stralith::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace stralith::models {
#define STRALITH_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef STRALITH_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define STRALITH_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef STRALITH_BUILT_MODEL
}

}  // namespace stralith::models
