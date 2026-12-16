def test_suite_uses_temp_data_dir():
    from domain.abnormal import config

    assert "abnormal-test-data-" in str(config.DATA_DIR)
