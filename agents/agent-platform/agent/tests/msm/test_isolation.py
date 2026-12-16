def test_suite_uses_temp_data_dir():
    from domain.msm import config

    assert "msm-test-data-" in str(config.DATA_DIR)
    assert config.DATA_DIR.name == "msm"
