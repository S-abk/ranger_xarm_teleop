# Copyright 2026 Shuaib Olanrewaju
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Package setup for ranger_xarm_teleop_servo."""

from setuptools import find_packages, setup

package_name = 'ranger_xarm_teleop_servo'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test', 'test.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shuaib Olanrewaju',
    maintainer_email='117982032+S-abk@users.noreply.github.com',
    description='Teleop servo node, safety gate and command mux for the arm.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'teleop_node = ranger_xarm_teleop_servo.teleop_node:main',
            'arm_mux_node = ranger_xarm_teleop_servo.arm_mux_node:main',
            'gripper_relay_node = ranger_xarm_teleop_servo.gripper_relay_node:main',
            'reset_node = ranger_xarm_teleop_servo.reset_node:main',
            'base_node = ranger_xarm_teleop_servo.base_node:main',
            'stability_node = ranger_xarm_teleop_servo.stability_node:main',
            'reset_watchdog_node = ranger_xarm_teleop_servo.reset_watchdog_node:main',
            'keepout_tables_build = ranger_xarm_teleop_servo.keepout_build:main',
        ],
    },
)
