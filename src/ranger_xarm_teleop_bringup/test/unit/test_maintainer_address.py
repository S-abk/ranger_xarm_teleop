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
"""
Every package of the repository names the hosting service's no-reply address as its maintainer's.

The repository is public: a personal mail address does not belong in its manifests. The test
reads every ``package.xml`` and ``setup.py`` under ``src/``, at any depth, and knows only the
one address that is allowed.
"""

import ast
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

ALLOWED = '117982032+S-abk@users.noreply.github.com'
SRC_DIR = Path(__file__).resolve().parents[3]
MANIFESTS = sorted(SRC_DIR.rglob('package.xml'))
SETUPS = sorted(SRC_DIR.rglob('setup.py'))


def manifest_addresses(path: Path) -> dict:
    """Return the maintainer and author addresses a package.xml names, by tag."""
    root = ET.parse(path).getroot()
    return {tag: [el.get('email') for el in root if el.tag == tag]
            for tag in ('maintainer', 'author')}


def setup_addresses(path: Path) -> dict:
    """Return the address keywords of the setup() call in a setup.py."""
    found = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'setup':
            for kw in node.keywords:
                if kw.arg in ('maintainer_email', 'author_email'):
                    value = kw.value.value if isinstance(kw.value, ast.Constant) else None
                    found[kw.arg] = value
    return found


def test_the_packages_are_found():
    """The search sees the repository's packages, so the tests below are not vacuous."""
    assert SRC_DIR.name == 'src'
    assert len(MANIFESTS) >= 8, MANIFESTS
    assert len(SETUPS) >= 7, SETUPS


def rel(path: Path) -> str:
    """Return a path relative to src/, for test ids and messages."""
    return str(path.relative_to(SRC_DIR))


@pytest.mark.parametrize('manifest', MANIFESTS, ids=rel)
def test_package_xml_names_only_the_allowed_address(manifest):
    """Each package.xml has a maintainer, and every address it names is the allowed one."""
    found = manifest_addresses(manifest)
    assert found['maintainer'], f'{rel(manifest)} names no maintainer'
    addresses = found['maintainer'] + found['author']
    assert addresses == [ALLOWED] * len(addresses), \
        f'{rel(manifest)} names an address other than {ALLOWED}: {addresses}'


@pytest.mark.parametrize('setup_py', SETUPS, ids=rel)
def test_setup_py_names_only_the_allowed_address(setup_py):
    """Each setup.py gives maintainer_email, and every address it gives is the allowed one."""
    found = setup_addresses(setup_py)
    assert 'maintainer_email' in found, \
        f'{rel(setup_py)} gives no maintainer_email'
    wrong = {k: v for k, v in found.items() if v != ALLOWED}
    assert not wrong, \
        f'{rel(setup_py)} gives an address other than {ALLOWED}: {wrong}'
