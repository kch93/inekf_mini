# inekf_mini：不變量 EKF 核心 (只依賴 Eigen)
add_library(inekf_mini STATIC
    src/lie_group.cpp
    src/robot_state.cpp
    src/propagation.cpp
    src/correction.cpp
    src/contact_aided_inekf.cpp
)
target_compile_features(inekf_mini PUBLIC cxx_std_17)
set_target_properties(inekf_mini PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(inekf_mini PUBLIC Eigen3::Eigen)
target_include_directories(inekf_mini PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
