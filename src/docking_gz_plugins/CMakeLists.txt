cmake_minimum_required(VERSION 3.8)
project(docking_gz_plugins)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(gz_sim_vendor REQUIRED)        # the vendor packages ship Gazebo Harmonic for Jazzy
find_package(gz-sim REQUIRED)
find_package(gz_plugin_vendor REQUIRED)
find_package(gz-plugin REQUIRED COMPONENTS register)
find_package(gz_transport_vendor REQUIRED)
find_package(gz-transport REQUIRED)
find_package(gz_msgs_vendor REQUIRED)
find_package(gz-msgs REQUIRED)

# a plugin is a shared library that Gazebo loads at run time
add_library(OrbitalDynamics SHARED src/OrbitalDynamics.cc)
target_link_libraries(OrbitalDynamics
  gz-sim::gz-sim gz-plugin::register gz-transport::gz-transport gz-msgs::gz-msgs)

install(TARGETS OrbitalDynamics DESTINATION lib/${PROJECT_NAME})

# tell Gazebo where to find the library when this workspace is sourced
ament_environment_hooks("${CMAKE_CURRENT_SOURCE_DIR}/hooks/${PROJECT_NAME}.dsv.in")
ament_package()
