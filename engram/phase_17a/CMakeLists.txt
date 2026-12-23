cmake_minimum_required(VERSION 3.18)
project(muse_v17a LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(BASE "${CMAKE_CURRENT_SOURCE_DIR}/../phase_a")
add_subdirectory("${BASE}" v3 EXCLUDE_FROM_ALL)
find_package(Threads REQUIRED)
# Instrument the B1 generator in this build tree only. Refuse drift.
set(src "${CMAKE_CURRENT_SOURCE_DIR}/../phase_b/generate.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
file(READ "${src}" body)
function(inject anchor code)
    string(FIND "${body}" "${anchor}" pos)
    string(FIND "${body}" "${anchor}" last REVERSE)
    if(pos LESS 0 OR NOT pos EQUAL last)
        message(FATAL_ERROR "Unexpected generator source at ${anchor}")
    endif()
    string(REPLACE "${anchor}" "${code}" body "${body}")
    set(body "${body}" PARENT_SCOPE)
endfunction()
inject([=[true,cfg.at("chat"))]=] [=[true,job.at("chat"))]=])
inject([=[if (cfg.at("chat").get<bool>())]=] [=[if (job.at("chat").get<bool>())]=])
inject("const auto id=llama_sampler_sample" [=[
        audit.observe(llama_get_logits_ith(ctx.get(),-1));
        const auto id=llama_sampler_sample]=])
inject("auto data=generate(model.get(),prompt,cfg,s,donor,a);" [=[
            audit.begin(a, cfg.at("max_tokens").get<int>());
            auto data=generate(model.get(),prompt,cfg,s,donor,a);
            data["audit"]=audit.finish(data.at("ids").get<std::vector<int>>(),data.at("eog_id").get<int>());
            data["audit"]["tau"]=s.tau;
            data["audit"]["smallops"]=std::stoi(std::getenv("SMALLOPS") ? std::getenv("SMALLOPS") : "15");]=])
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audit.cpp" "#include \"audit.hpp\"\n${body}")
add_executable(muse-audit "${CMAKE_CURRENT_BINARY_DIR}/audit.cpp")
target_include_directories(muse-audit PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${BASE}" "${MUSE_ROOT}/vendor")
target_link_libraries(muse-audit PRIVATE llama ggml ggml-base pcre2-8 Threads::Threads)
