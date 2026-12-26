import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    pkg = get_package_share_directory("docking_bringup")     
    world = os.path.join(pkg, "worlds", "orbit.sdf")
    bridge_cfg = os.path.join(pkg, "config", "bridge.yaml")

    # Gazebo itself, started through ros_gz_sim's own launch file; "-r" = start running, not paused
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
        launch_arguments={"gz_args": f"-r {world}"}.items(),
    )

    # the bridge, reading the topic list above; use_sim_time so its stamps follow /clock
    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge",
        parameters=[{"config_file": bridge_cfg, "use_sim_time": True}],
        output="screen",
    )
    return LaunchDescription([gazebo, bridge])