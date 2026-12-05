from importlib.metadata import version

import cardiac_coordinates


def test_version():
    assert cardiac_coordinates.__version__ == version("cardiac-coordinates")


def test_metadata():
    assert cardiac_coordinates.__program_name__ == "cardiac-coordinates"
    assert cardiac_coordinates.__author__ == "Henrik Finsberg"
    assert cardiac_coordinates.__email__ == "henriknf@simula.no"
    assert cardiac_coordinates.__license__ == "Apache-2.0"
