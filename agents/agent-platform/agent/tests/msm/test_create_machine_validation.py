import pytest
from domain.msm import actions
from domain.msm.actions import ValidationError


def test_create_machine_validates_department(fake_client):
    m = {"machineId": "NEW-01", "machineName": "Test", "model": "M", "serialNumber": "S",
         "pic": "admin", "projectName": "P", "departmentId": "NON_EXISTENT",
         "spec": "SP", "precision": "PR", "maker": "MK", "appliedStandard": "JIS"}
    with pytest.raises(ValidationError) as exc:
        actions.plan_create_machine(fake_client, m)
    assert exc.value.field == "department_id"


def test_create_machine_normalizes_pic(fake_client):
    m = {"machineId": "NEW-02", "machineName": "Test", "model": "M", "serialNumber": "S",
         "pic": "admin (Admin)", "projectName": "P", "departmentId": "PD",
         "spec": "SP", "precision": "PR", "maker": "MK", "appliedStandard": "JIS"}
    pa = actions.plan_create_machine(fake_client, m)
    assert pa.params["m"]["pic"] == "admin"
    assert pa.steps[0].payload["pic"] == "admin"
