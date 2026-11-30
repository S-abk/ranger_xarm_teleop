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
"""Package setup for ranger_xarm_teleop_hardware."""

from glob import glob

from setuptools import find_packages, setup

package_name = 'ranger_xarm_teleop_hardware'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test', 'test.*']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shuaib Olanrewaju',
    maintainer_email='117982032+S-abk@users.noreply.github.com',
    description='The teleop stack on a real bring-up it did not start, and a hardware-shaped '
                'mock to rehearse it on.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hwmock_gripper_proxy = ranger_xarm_teleop_hardware.hwmock_gripper_proxy:main',
            'robot_states_standin = ranger_xarm_teleop_hardware.robot_states_standin:main',
            'attach_preflight = ranger_xarm_teleop_hardware.preflight:main',
        ],
    },
)
