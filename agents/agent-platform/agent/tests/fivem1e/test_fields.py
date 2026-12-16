from domain.fivem1e import fields


def test_department_labels_are_case_insensitive():
    assert fields.department_name("C04") == "Ép / Pressing"
    assert fields.department_name(" c04 ") == "Ép / Pressing"
    assert fields.department_name("ZZZ") == fields.UNKNOWN_LABEL


def test_change_type_labels_handle_floats():
    assert fields.change_type_name("2").startswith("Thiết bị")
    assert fields.change_type_name(2.0).startswith("Thiết bị")
    assert fields.change_type_name("0.0899505384296607").startswith("Quản lý thiết bị mới")
    assert fields.change_type_name("không phải số") == fields.UNKNOWN_LABEL


def test_lookup_department_by_code_and_name():
    assert fields.lookup_departments("C04")[0]["name"] == "Ép / Pressing"
    names = [row["code"] for row in fields.lookup_departments("Pressing")]
    assert "C04" in names
    assert len(fields.lookup_departments()) == len(fields.DEPARTMENTS)


def test_lookup_change_type_by_name():
    codes = [row["code"] for row in fields.lookup_change_types("Nguyên vật liệu")]
    assert codes == ["3"]
    assert len(fields.lookup_change_types()) == len(fields.CHANGE_TYPES)
