from importlib.metadata import distribution

import pytest


@pytest.mark.parametrize("name", ["app", "train", "prompt", "posttrain"])
def test_entry_point_loads(name: str) -> None:
    scripts = distribution("qwen4-35ba3b-to-torch").entry_points.select(group="console_scripts")
    assert callable(scripts[name].load())
