def test_catalog_tables_present(fake_client):
    users = fake_client.rows("SLM_USER_GET_001")
    processes = fake_client.rows("MSM_PROCESS_PHYSICAL_GET")
    depts = fake_client.rows("MSM_MACHINE_DEPARTMENT_GET")
    assert any(u.get("userName") == "admin" for u in users)
    assert any(p.get("processId") == "LASER DRILLING" for p in processes)
    assert any(d.get("departmentId") == "PD" for d in depts)
