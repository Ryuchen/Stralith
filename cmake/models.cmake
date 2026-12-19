# The models a build contains. Adding a model is one word in STRALITH_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace stralith::models::<arch>, with make_adapter()), gated by
# `if(STRALITH_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(STRALITH_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next)

# STRALITH_MODELS defaults to "all", which follows STRALITH_BUILTIN_MODELS, so a build folder picks up a model added later. The
# cache keeps the word, not the list: a list would stay in the folder and leave every newer model out. A folder that
# already holds a value keeps it.
set(STRALITH_MODELS all CACHE STRING
    "Models to build: all (the default), or a semicolon list from: ${STRALITH_BUILTIN_MODELS}")
string(REPLACE ";" ", " _stralith_valid "${STRALITH_BUILTIN_MODELS}")
if(NOT STRALITH_MODELS)
  message(FATAL_ERROR "STRALITH_MODELS is empty: leave it out to build every model, or give a semicolon list from: "
                      "${_stralith_valid} (quote the list, as in \"-DSTRALITH_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(STRALITH_MODELS STREQUAL "all")
  set(STRALITH_MODELS ${STRALITH_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES STRALITH_MODELS)
foreach(_m IN LISTS STRALITH_MODELS)
  if(NOT _m IN_LIST STRALITH_BUILTIN_MODELS)
    message(FATAL_ERROR "STRALITH_MODELS names '${_m}', which is not a Stralith model. Valid: all, ${_stralith_valid}")
  endif()
endforeach()

foreach(_m IN LISTS STRALITH_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST STRALITH_MODELS)
    set(STRALITH_MODEL_${_up} ON)
  else()
    set(STRALITH_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "stralith: models ${STRALITH_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_stralith_registrations "")
foreach(_m IN LISTS STRALITH_MODELS)
  string(APPEND _stralith_registrations "STRALITH_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_stralith_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _stralith_known "${STRALITH_BUILTIN_MODELS}")
string(REPLACE ";" "," _stralith_built "${STRALITH_MODELS}")
