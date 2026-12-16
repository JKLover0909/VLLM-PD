from domain.msm.tools import lookup

def test_departments_includes_pd_and_processes(tb):
    depts = lookup.departments(tb)
    ids = {d["departmentId"] for d in depts}
    assert "PD" in ids
    assert "LASER DRILLING" in ids

def test_resolve_department_single_and_multi(tb):
    assert lookup.resolve_department(tb, "PD") == "PD"
    assert lookup.resolve_department(tb, "LASER DRILLING, PD") == "LASER DRILLING,PD"
    assert lookup.resolve_department(tb, "INVALID_DEPT") is None

def test_normalize_pic_display_suffix(tb):
    assert lookup.normalize_pic(tb, "admin (Admin)") == "admin"
    assert lookup.normalize_pic(tb, "admin") == "admin"
    assert lookup.normalize_pic(tb, "unknown_user_xyz") is None
