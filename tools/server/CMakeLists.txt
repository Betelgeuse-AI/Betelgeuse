include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

set(BETELGEUSE_DASHBOARD_FILE ${CMAKE_CURRENT_SOURCE_DIR}/betelgeuse-dashboard.html)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${BETELGEUSE_DASHBOARD_FILE} ${CMAKE_CURRENT_SOURCE_DIR}/betelgeuse-dashboard-embed.h.in)
file(READ ${BETELGEUSE_DASHBOARD_FILE} BETELGEUSE_DASHBOARD_HEX HEX)
string(LENGTH "${BETELGEUSE_DASHBOARD_HEX}" BETELGEUSE_DASHBOARD_HEX_LENGTH)
set(BETELGEUSE_DASHBOARD_HTML_LITERALS "")
set(BETELGEUSE_DASHBOARD_OFFSET 0)
while(BETELGEUSE_DASHBOARD_OFFSET LESS BETELGEUSE_DASHBOARD_HEX_LENGTH)
    math(EXPR BETELGEUSE_DASHBOARD_REMAINING "${BETELGEUSE_DASHBOARD_HEX_LENGTH} - ${BETELGEUSE_DASHBOARD_OFFSET}")
    if(BETELGEUSE_DASHBOARD_REMAINING GREATER 4096)
        set(BETELGEUSE_DASHBOARD_CHUNK_LENGTH 4096)
    else()
        set(BETELGEUSE_DASHBOARD_CHUNK_LENGTH ${BETELGEUSE_DASHBOARD_REMAINING})
    endif()
    string(SUBSTRING "${BETELGEUSE_DASHBOARD_HEX}" ${BETELGEUSE_DASHBOARD_OFFSET} ${BETELGEUSE_DASHBOARD_CHUNK_LENGTH} BETELGEUSE_DASHBOARD_CHUNK)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "\\\\x\\1" BETELGEUSE_DASHBOARD_CHUNK_ESCAPED "${BETELGEUSE_DASHBOARD_CHUNK}")
    string(APPEND BETELGEUSE_DASHBOARD_HTML_LITERALS "\"${BETELGEUSE_DASHBOARD_CHUNK_ESCAPED}\"\n")
    math(EXPR BETELGEUSE_DASHBOARD_OFFSET "${BETELGEUSE_DASHBOARD_OFFSET} + ${BETELGEUSE_DASHBOARD_CHUNK_LENGTH}")
endwhile()
configure_file(betelgeuse-dashboard-embed.h.in ${CMAKE_CURRENT_BINARY_DIR}/betelgeuse-dashboard-embed.h @ONLY)

# server-context containing the core server logic, used by bel-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    betelgeuse-profile.h
    betelgeuse-dashboard-embed.h.in
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd ${CMAKE_THREAD_LIBS_INIT} ${CMAKE_DL_LIBS})
target_link_libraries(${TARGET} PRIVATE vendor::hash)
if (LLAMA_BUILD_INKLING2_ENGINE)
    target_link_libraries(${TARGET} PUBLIC ink2-engine)
    target_compile_definitions(${TARGET} PRIVATE LLAMA_BUILD_INKLING2_ENGINE)
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# bel-server executable (retain the target name for build dependencies)

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME bel-server)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
target_compile_features(${TARGET} PRIVATE cxx_std_17)
add_custom_target(bel-server ALL DEPENDS ${TARGET})

set(BEL_GLIMMER_BASINKV "" CACHE PATH "Enable the Glimmer CUDA backend with a BasinKV b57cbb9 checkout")
if (BEL_GLIMMER_BASINKV)
    add_subdirectory(glimmer)
    target_link_libraries(server-context PRIVATE bel-glimmer)
    target_compile_definitions(server-context PRIVATE BEL_GLIMMER)
endif()
