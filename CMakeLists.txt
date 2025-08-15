cmake_minimum_required(VERSION 3.30)
project(TinyML-rTPNN)

set(CMAKE_CXX_STANDARD 20)

set(SOURCES
    "main.cpp"
    "algo/TinyRTPNN.cpp"
    "algo_test/Test.cpp"
)

set(HEADERS
    "algo/include/TinyRTPNN.h"
    "algo/include/Utils.h"
    "algo_test/include/Test.h"
)

add_executable(
    TinyML-rTPNN
    ${SOURCES}
    ${HEADERS}
)

# Add include directories
target_include_directories(
    TinyML-rTPNN
    PRIVATE
    "algo/include"
    "algo_test/include"
)