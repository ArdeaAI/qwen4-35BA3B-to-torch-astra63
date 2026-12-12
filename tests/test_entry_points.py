from importlib.metadata import distribution


def test_app_entry_point_loads() -> None:
    scripts = distribution("qwen4-35ba3b-to-torch").entry_points.select(group="console_scripts")
    assert callable(scripts["app"].load())
