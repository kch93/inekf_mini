cmake_minimum_required(VERSION 3.8)
project(inEKF_mini)

# 沒指定就用 Release：Debug 下 Eigen 慢大約 10 倍
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)

# InEKF 核心函式庫 (只依賴 Eigen)
add_subdirectory(inekf_mini)

# Cassie 離線資料的範例
add_library(inEKF_mini_interface INTERFACE)
target_include_directories(inEKF_mini_interface INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
# 足式機器人用的高階包裝 (接觸槽管理 + 發散檢查)：應用層的範例，不屬於 inekf_mini 核心，也不安裝 / 匯出
add_library(contact_aided_inekf STATIC src/contact_aided/contact_aided_inekf.cpp)
target_include_directories(contact_aided_inekf PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/contact_aided)
target_link_libraries(contact_aided_inekf PUBLIC inekf_mini)
add_executable(cassie_inekf_app src/cassie_inekf_main.cpp)
target_link_libraries(cassie_inekf_app PRIVATE inEKF_mini_interface contact_aided_inekf pinocchio::pinocchio Eigen3::Eigen)

install(TARGETS cassie_inekf_app DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY cassie_description data DESTINATION share/${PROJECT_NAME})

# 匯出 inekf_mini 給其他 package：find_package(inEKF_mini) → inEKF_mini::inekf_mini
install(DIRECTORY inekf_mini/include/ DESTINATION include)
install(TARGETS inekf_mini EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin INCLUDES DESTINATION include)
ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_inekf_math test/test_inekf_math.cpp)
  target_link_libraries(test_inekf_math inekf_mini)
  ament_add_gtest(test_contact_aided_inekf test/test_contact_aided_inekf.cpp TIMEOUT 300)
  target_link_libraries(test_contact_aided_inekf contact_aided_inekf)
endif()

ament_package()
