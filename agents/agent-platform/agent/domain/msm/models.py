"""Shape of the MSM records the agent reads and writes.

The API returns plain JSON rows; these ``TypedDict``s name the fields the
domain code relies on so signatures in :mod:`domain.msm.rules` stay readable.
"""
from __future__ import annotations

from typing import Any, TypedDict


class Machine(TypedDict, total=False):
    machineId: str
    machineName: str
    model: str
    serialNumber: str
    departmentId: str
    pic: str
    status: str
    calibrationStatus: str
    isFirstCalibrated: str
    inspectCycle: int
    lastCalibration: int | None
    nextCalibration: int | None
    nextDueDate: int | None
    isMsa: str
    maker: str
    spec: str
    precision: str
    calibrator: str
    calibrateSheet: str
    abnormalSheet: str
    appliedStandard: str
    projectName: str
    purpose: str
    note: str
    registeredDate: int


class CalibrationRecord(TypedDict, total=False):
    machineId: str
    calibrationUnit: str
    calibrationDate: int | None
    managerId: str
    calibAttachment: str
    calibRecordSheet: str
    noteCalib: str
    nextCalibrationHistory: int | None


class Department(TypedDict, total=False):
    departmentId: str
    departmentName: str


class MsaRecord(TypedDict, total=False):
    machineId: str
    year: int
    period: int
    planDateUnix: str
    resultDateUnix: str
    prdSample: str
    dataType: str
    object: str
    conclusion: str
    isJudgeOk: str
    gageRrAttachment: str


Row = dict[str, Any]
