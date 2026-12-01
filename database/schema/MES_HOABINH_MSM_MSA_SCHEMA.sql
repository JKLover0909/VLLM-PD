-- ============================================================================
-- KỊCH BẢN TRIỂN KHAI 1 CHẠM (ONE-CLICK DEPLOY) HỆ THỐNG MSM & MSA KÈM NỀN TẢNG USER/RBAC/MENU (27 BẢNG)
-- Kiến trúc triển khai: ONE-CLICK DEPLOYMENT (1 CHẠM - CHẠY TUẦN TỰ THEO DEPENDENCY)
-- Database mục tiêu   : Oracle 19c (Server 220 - MKHC / PDB: SYSTEMPDB1)
-- Danh sách Schemas   : MES_CORE_MKHC | MES_QMS_MKHC
-- Tổng số bảng khởi tạo: 27 bảng (18 bảng Core User/RBAC/Menu/API + 9 bảng Nghiệp vụ)
-- Hướng dẫn chạy 1 chạm:
--   + Cách 1 (SQL*Plus / SQLcl): sqlplus sys/password@host:1522/SYSTEMPDB1 as sysdba @ten_file.sql
--   + Cách 2 (DBeaver / DataGrip / Toad): Mở file -> Chọn Execute SQL Script (Alt+X)
-- ============================================================================

SET DEFINE OFF;
ALTER SESSION SET NLS_TIMESTAMP_FORMAT = 'YYYY-MM-DD HH24:MI:SS.FF';

-- ============================================================================
-- TẦNG 0: KHỞI TẠO SCHEMA (ORACLE USER) & CẤP QUYỀN HỆ THỐNG (CHẠY ĐẦU TIÊN)
-- Tự động kiểm tra trong ALL_USERS: Nếu chưa có Schema thì tạo mới và cấp quyền;
-- nếu đã có thì giữ nguyên và đảm bảo đầy đủ Quota + System Privileges.
-- ============================================================================
DECLARE
    TYPE t_schema_list IS TABLE OF VARCHAR2(50);
    v_schemas t_schema_list := t_schema_list('MES_CORE_MKHC', 'MES_QMS_MKHC');
    v_count   NUMBER;
BEGIN
    FOR i IN 1 .. v_schemas.COUNT LOOP
        SELECT COUNT(*) INTO v_count FROM all_users WHERE username = v_schemas(i);
        IF v_count = 0 THEN
            EXECUTE IMMEDIATE 'CREATE USER "' || v_schemas(i) || '" IDENTIFIED BY "Mkac12345" DEFAULT TABLESPACE "USERS" TEMPORARY TABLESPACE "TEMP" QUOTA UNLIMITED ON "USERS"';
        ELSE
            EXECUTE IMMEDIATE 'ALTER USER "' || v_schemas(i) || '" QUOTA UNLIMITED ON "USERS"';
        END IF;
        EXECUTE IMMEDIATE 'GRANT CONNECT, RESOURCE, CREATE SESSION, CREATE TABLE, CREATE VIEW, CREATE SEQUENCE, CREATE PROCEDURE, CREATE TRIGGER, CREATE SYNONYM TO "' || v_schemas(i) || '"';
    END LOOP;
END;
/

-- ============================================================================
-- TẦNG 1: KHỞI TẠO ORACLE SEQUENCES (DEPENDENCY CỦA CÁC CỘT ID DEFAULT NEXTVAL)
-- Phải thực thi trước khi chạy CREATE TABLE để không lỗi ORA-02289
-- ============================================================================
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_FACTORY_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_DIVISION_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_DEPARTMENT_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_PROC_PHYS_GRP_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_PROC_PHYS_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_LEVEL_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_GROUP_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_PRIV_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USERS_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_TREE_MENU_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_GRANT_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_PROC_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_OTP_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_USER_REC_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_TOKEN_REF_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_DYNAMIC_API_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_CORE_MKHC"."SEQ_CORE_EXCEL_CFG_ID" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81645" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_115495" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81705" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81674" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81616" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81736" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81587" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81765" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;
CREATE SEQUENCE "MES_QMS_MKHC"."ISEQ$$_81794" START WITH 1 INCREMENT BY 1 NOCACHE NOCYCLE;

-- ============================================================================
-- TẦNG 2: KHỞI TẠO NỀN TẢNG MES_CORE_MKHC — USER, PHÂN QUYỀN RBAC, CÂY MENU, CÔNG ĐOẠN & DYNAMIC API (18 BẢNG)
-- Đây là Dependency bắt buộc của MSM, MSA, APQP và SLM (phục vụ đăng nhập user-service,
-- lấy thông tin/email PIC trong msm-service, lấy tên công đoạn PROCESS_PHYSICAL và chạy 60 Dynamic API).
-- ============================================================================

-- ****************************************************************************
-- LỚP 2.1 - Danh mục Tổ chức, Nhà máy & Công đoạn gốc
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng Core 1 [MES_CORE_MKHC.FACTORY]
-- Ý nghĩa: Quản lý danh mục nhà máy trong hệ thống MES (Meiko Vietnam, Meiko Hòa Bình, Meiko Thăng Long...)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."FACTORY" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_FACTORY_ID".nextval NOT NULL,
    "FACTORY_ID" VARCHAR2(50) NOT NULL,
    "FACTORY_NAME" VARCHAR2(255) NOT NULL,
    "NOTE" VARCHAR2(1000),
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_CORE_FACTORY" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_FACTORY_FACTORY_ID" UNIQUE ("FACTORY_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."FACTORY" IS 'Quản lý danh mục nhà máy trong hệ thống MES (Meiko Vietnam, Meiko Hòa Bình, Meiko Thăng Long...)';
COMMENT ON COLUMN "MES_CORE_MKHC"."FACTORY"."ID" IS 'Khóa chính tự tăng của bảng nhà máy | Ghi chú: Khóa chính (PK). NOT NULL | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_FACTORY_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."FACTORY"."FACTORY_ID" IS 'Mã định danh nhà máy (001, 004, 005, 006...) | Ghi chú: Khóa duy nhất (UK). NOT NULL';
COMMENT ON COLUMN "MES_CORE_MKHC"."FACTORY"."FACTORY_NAME" IS 'Tên nhà máy | Ghi chú: Ví dụ: Meiko Vietnam, Meiko Hòa Bình...';
COMMENT ON COLUMN "MES_CORE_MKHC"."FACTORY"."NOTE" IS 'Ghi chú bổ sung về nhà máy | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."FACTORY"."EDIT_DATE" IS 'Thời điểm cập nhật gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."FACTORY"."CREATE_DATE" IS 'Thời điểm khởi tạo bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';

-- ----------------------------------------------------------------------------
-- Bảng Core 2 [MES_CORE_MKHC.DIVISION_LIST]
-- Ý nghĩa: Quản lý danh mục khối / bộ phận chức năng (QA, MA, PD, PE, PC...) để phân loại nhân sự trong bảng USERS
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."DIVISION_LIST" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_DIVISION_ID".nextval NOT NULL,
    "DIVISION_ID" VARCHAR2(50) NOT NULL,
    "DIVISION_NAME" VARCHAR2(255) NOT NULL,
    "NOTE" VARCHAR2(1000),
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_CORE_DIVISION_LIST" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_DIVISION_LIST_DIVISION" UNIQUE ("DIVISION_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."DIVISION_LIST" IS 'Quản lý danh mục khối / bộ phận chức năng (QA, MA, PD, PE, PC...) để phân loại nhân sự trong bảng USERS';
COMMENT ON COLUMN "MES_CORE_MKHC"."DIVISION_LIST"."ID" IS 'Khóa chính tự tăng của bảng khối/bộ phận | Ghi chú: Khóa chính (PK). NOT NULL | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_DIVISION_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."DIVISION_LIST"."DIVISION_ID" IS 'Mã định danh khối/bộ phận (001, 002, 003, 004...) | Ghi chú: Khóa duy nhất (UK). Được USERS.DIVISION_ID tham chiếu';
COMMENT ON COLUMN "MES_CORE_MKHC"."DIVISION_LIST"."DIVISION_NAME" IS 'Tên khối/bộ phận (QA, MA, PD, PE, PC...) | Ghi chú: Hiển thị khi đăng nhập và kiểm tra user MKHC';
COMMENT ON COLUMN "MES_CORE_MKHC"."DIVISION_LIST"."NOTE" IS 'Ghi chú bộ phận | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."DIVISION_LIST"."EDIT_DATE" IS 'Thời điểm cập nhật gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."DIVISION_LIST"."CREATE_DATE" IS 'Thời điểm khởi tạo bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';

-- ----------------------------------------------------------------------------
-- Bảng Core 3 [MES_CORE_MKHC.DEPARTMENT]
-- Ý nghĩa: Quản lý danh mục phòng ban / dây chuyền chuẩn của hệ thống Core dùng để phân quyền menu theo công đoạn
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."DEPARTMENT" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_DEPARTMENT_ID".nextval NOT NULL,
    "DEPARTMENT_ID" VARCHAR2(100) NOT NULL,
    "DEPARTMENT_NAME" VARCHAR2(255) NOT NULL,
    "FACTORY_ID" VARCHAR2(50) DEFAULT '005',
    "DELETED" VARCHAR2(10) DEFAULT 'N',
    "NOTE" VARCHAR2(1000),
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_CORE_DEPARTMENT" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_DEPARTMENT_DEPARTMENT_" UNIQUE ("DEPARTMENT_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."DEPARTMENT" IS 'Quản lý danh mục phòng ban / dây chuyền chuẩn của hệ thống Core dùng để phân quyền menu theo công đoạn';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."ID" IS 'Khóa chính tự tăng của bảng phòng ban Core | Ghi chú: Khóa chính (PK). NOT NULL | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_DEPARTMENT_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."DEPARTMENT_ID" IS 'Mã định danh phòng ban Core | Ghi chú: Khóa duy nhất (UK). NOT NULL';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."DEPARTMENT_NAME" IS 'Tên hiển thị của phòng ban | Ghi chú: Dùng để sinh menu con theo công đoạn trong user-service';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."FACTORY_ID" IS 'Mã nhà máy trực thuộc | Ghi chú: Tham chiếu FACTORY.FACTORY_ID | Mặc định: ''005''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."DELETED" IS 'Cờ đánh dấu xóa mềm | Ghi chú: ''N'' (Đang hoạt động), ''Y'' (Đã xóa) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."NOTE" IS 'Ghi chú phòng ban | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."EDIT_DATE" IS 'Thời điểm cập nhật gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."DEPARTMENT"."CREATE_DATE" IS 'Thời điểm tạo bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';

-- ----------------------------------------------------------------------------
-- Bảng Core 4 [MES_CORE_MKHC.PROCESS_PHYSICAL_GROUP]
-- Ý nghĩa: Quản lý danh mục nhóm công đoạn sản xuất vật lý tại nhà máy
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_PROC_PHYS_GRP_ID".nextval NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "PHYSICAL_GROUP_ID" VARCHAR2(100) NOT NULL,
    "PHYSICAL_GROUP_NAME" VARCHAR2(255) NOT NULL,
    "IS_CHECK_MATERIAL" VARCHAR2(10) DEFAULT 'Y',
    CONSTRAINT "PK_CORE_PROCESS_PHYSICAL_GROUP" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_PROCESS_PHYSICAL_GROUP" UNIQUE ("PHYSICAL_GROUP_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP" IS 'Quản lý danh mục nhóm công đoạn sản xuất vật lý tại nhà máy';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP"."ID" IS 'Khóa chính tự tăng | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_PROC_PHYS_GRP_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP"."CREATE_DATE" IS 'Thời điểm tạo bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP"."EDIT_DATE" IS 'Thời điểm cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP"."PHYSICAL_GROUP_ID" IS 'Mã nhóm công đoạn vật lý | Ghi chú: Khóa duy nhất (UK)';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP"."PHYSICAL_GROUP_NAME" IS 'Tên nhóm công đoạn vật lý | Ghi chú: Ví dụ: Baking, NC_Drilling, Half Etching...';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP"."IS_CHECK_MATERIAL" IS 'Cờ kiểm tra nguyên vật liệu tại nhóm công đoạn | Ghi chú: ''Y'' / ''N'' | Mặc định: ''Y''';

-- ----------------------------------------------------------------------------
-- Bảng Core 5 [MES_CORE_MKHC.PROCESS_PHYSICAL]
-- Ý nghĩa: Quản lý danh mục công đoạn sản xuất vật lý (được msm-service và Dynamic API MSM truy vấn trực tiếp để lấy tên công đoạn quản lý thiết bị đo)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."PROCESS_PHYSICAL" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_PROC_PHYS_ID".nextval NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "PROCESS_ID" VARCHAR2(100) NOT NULL,
    "PROCESS_NAME" VARCHAR2(255) NOT NULL,
    "NOTE" VARCHAR2(1000),
    "DEPARTMENT_ID" VARCHAR2(100),
    "PHYSICAL_GROUP_ID" VARCHAR2(100),
    "FAC_PROCESS_ID" VARCHAR2(100),
    "COLOR_CONFIGURATION" VARCHAR2(255),
    CONSTRAINT "PK_CORE_PROCESS_PHYSICAL" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_PROCESS_PHYSICAL_PROCE" UNIQUE ("PROCESS_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."PROCESS_PHYSICAL" IS 'Quản lý danh mục công đoạn sản xuất vật lý (được msm-service và Dynamic API MSM truy vấn trực tiếp để lấy tên công đoạn quản lý thiết bị đo)';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."ID" IS 'Khóa chính tự tăng của bảng công đoạn vật lý | Ghi chú: Khóa chính (PK). NOT NULL | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_PROC_PHYS_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."CREATE_DATE" IS 'Thời điểm tạo bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."EDIT_DATE" IS 'Thời điểm cập nhật bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."PROCESS_ID" IS 'Mã công đoạn vật lý (HQA01001, HMA03001_AOIINS...) | Ghi chú: Khóa duy nhất (UK). Được MSM_MACHINE.DEPARTMENT_ID và MSA_MACHINE.DEPARTMENT_ID đối chiếu';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."PROCESS_NAME" IS 'Tên công đoạn sản xuất vật lý | Ghi chú: Được msm-service lấy trong GetMsmMachineData';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."NOTE" IS 'Ghi chú công đoạn | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."DEPARTMENT_ID" IS 'Mã phòng ban liên kết | Ghi chú: Tham chiếu DEPARTMENT.DEPARTMENT_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."PHYSICAL_GROUP_ID" IS 'Mã nhóm công đoạn vật lý | Ghi chú: Tham chiếu PROCESS_PHYSICAL_GROUP.PHYSICAL_GROUP_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."FAC_PROCESS_ID" IS 'Mã công đoạn theo nhà máy | Ghi chú: Định danh nội bộ nhà máy';
COMMENT ON COLUMN "MES_CORE_MKHC"."PROCESS_PHYSICAL"."COLOR_CONFIGURATION" IS 'Cấu hình màu hiển thị trên biểu đồ/layout | Ghi chú: Mã màu Hex/JSON';

-- ****************************************************************************
-- LỚP 2.2 - Tài khoản Người dùng (USERS), Nhóm quyền & Cây Menu
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng Core 6 [MES_CORE_MKHC.USER_LEVEL]
-- Ý nghĩa: Quản lý danh mục cấp bậc nhân sự (Employee, Sub division, Head division, Director...)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_LEVEL" (
    "INT" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_LEVEL_ID".nextval NOT NULL,
    "LEVEL_ID" VARCHAR2(50) NOT NULL,
    "LEVEL_NAME" VARCHAR2(255) NOT NULL,
    "NOTE" VARCHAR2(1000),
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_CORE_USER_LEVEL" PRIMARY KEY ("INT"),
    CONSTRAINT "UK_CORE_USER_LEVEL_LEVEL_ID" UNIQUE ("LEVEL_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_LEVEL" IS 'Quản lý danh mục cấp bậc nhân sự (Employee, Sub division, Head division, Director...)';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_LEVEL"."INT" IS 'Khóa chính tự tăng của bảng cấp bậc | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_LEVEL_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_LEVEL"."LEVEL_ID" IS 'Mã cấp bậc (001, 002, 003, 004...) | Ghi chú: Khóa duy nhất (UK). Được USERS.USER_LEVEL tham chiếu';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_LEVEL"."LEVEL_NAME" IS 'Tên cấp bậc tiếng Anh | Ghi chú: Ví dụ: Employee, Sub division, Head division, Director';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_LEVEL"."NOTE" IS 'Giải nghĩa cấp bậc tiếng Việt | Ghi chú: Ví dụ: Nhân viên, Phụ trách, Trưởng bộ phận, Giám đốc';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_LEVEL"."EDIT_DATE" IS 'Thời điểm cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_LEVEL"."CREATE_DATE" IS 'Thời điểm tạo bản ghi | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';

-- ----------------------------------------------------------------------------
-- Bảng Core 7 [MES_CORE_MKHC.USER_GROUP]
-- Ý nghĩa: Quản lý danh mục nhóm người dùng (Role Group) theo từng phân hệ (MES, QMS_5M1E, QMS_CHECKSHEET, WMS, MMS...)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_GROUP" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_GROUP_ID".nextval NOT NULL,
    "GROUP_ID" VARCHAR2(100) NOT NULL,
    "GROUP_NAME" VARCHAR2(255) NOT NULL,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "SYSTEM_NAME" VARCHAR2(100) DEFAULT 'MES' NOT NULL,
    CONSTRAINT "PK_CORE_USER_GROUP" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_USER_GROUP_GROUP_ID" UNIQUE ("GROUP_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_GROUP" IS 'Quản lý danh mục nhóm người dùng (Role Group) theo từng phân hệ (MES, QMS_5M1E, QMS_CHECKSHEET, WMS, MMS...)';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GROUP"."ID" IS 'Khóa chính tự tăng của bảng nhóm quyền | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_GROUP_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GROUP"."GROUP_ID" IS 'Mã nhóm người dùng (MES_000001, QMS_5M1E_000001...) | Ghi chú: Khóa duy nhất (UK). Được USER_GRANT.GROUP_ID và USERS.GROUP_ID tham chiếu';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GROUP"."GROUP_NAME" IS 'Tên hiển thị của nhóm người dùng | Ghi chú: Ví dụ: Admin, QA, MA Quản lý, PD_Leader...';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GROUP"."EDIT_DATE" IS 'Thời điểm cập nhật gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GROUP"."CREATE_DATE" IS 'Thời điểm khởi tạo nhóm | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GROUP"."SYSTEM_NAME" IS 'Mã phân hệ sở hữu nhóm quyền | Ghi chú: Ví dụ: MES, WMS, MMS, QMS_CHECKSHEET, QMS_5M1E | Mặc định: ''MES''';

-- ----------------------------------------------------------------------------
-- Bảng Core 8 [MES_CORE_MKHC.USER_PRIVILEGE]
-- Ý nghĩa: Quản lý danh mục các quyền thao tác chuẩn trên màn hình (view, add, edit, delete, confirm, approve...)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_PRIVILEGE" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_PRIV_ID".nextval NOT NULL,
    "PRIVILEGE_ID" VARCHAR2(50) NOT NULL,
    "PRIVILEGE_NAME" VARCHAR2(100) NOT NULL,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "SYSTEM_NAME" VARCHAR2(100) DEFAULT 'MES' NOT NULL,
    CONSTRAINT "PK_CORE_USER_PRIVILEGE" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_USER_PRIVILEGE_PRIVILE" UNIQUE ("PRIVILEGE_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_PRIVILEGE" IS 'Quản lý danh mục các quyền thao tác chuẩn trên màn hình (view, add, edit, delete, confirm, approve...)';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PRIVILEGE"."ID" IS 'Khóa chính tự tăng của bảng định nghĩa quyền | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_PRIV_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PRIVILEGE"."PRIVILEGE_ID" IS 'Mã quyền thao tác (001, 002, 003, 004, 005...) | Ghi chú: Khóa duy nhất (UK). Lưu trong USER_GRANT.PRIVILEGE_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PRIVILEGE"."PRIVILEGE_NAME" IS 'Tên mã quyền (add, edit, delete, view...) | Ghi chú: Trả về trong object permissions khi user đăng nhập';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PRIVILEGE"."EDIT_DATE" IS 'Thời điểm cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PRIVILEGE"."CREATE_DATE" IS 'Thời điểm tạo | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PRIVILEGE"."SYSTEM_NAME" IS 'Mã hệ thống áp dụng quyền | Ghi chú: Mặc định: MES | Mặc định: ''MES''';

-- ----------------------------------------------------------------------------
-- Bảng Core 9 [MES_CORE_MKHC.USERS]
-- Ý nghĩa: Bảng trung tâm quản lý tài khoản người dùng toàn nhà máy (được MSM, MSA, SLM, APQP và user-service sử dụng trực tiếp để đăng nhập, phân quyền và lấy Email/Họ tên PIC)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USERS" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USERS_ID".nextval NOT NULL,
    "USER_NAME" VARCHAR2(100) NOT NULL,
    "USER_PASSWORD" VARCHAR2(255) NOT NULL,
    "FACTORY_ID" VARCHAR2(50) DEFAULT '005',
    "FULL_NAME" VARCHAR2(255),
    "DIVISION_ID" VARCHAR2(50),
    "PHONE_NUMBER" VARCHAR2(50),
    "EMAIL" VARCHAR2(255),
    "IS_ACTIVE" VARCHAR2(10) DEFAULT 'Y',
    "NOTE" VARCHAR2(1000),
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "PROCESS_ID" CLOB,
    "DELETED" VARCHAR2(10) DEFAULT 'N',
    "GROUP_ID" VARCHAR2(2000) DEFAULT '-1',
    "USER_LEVEL" VARCHAR2(50) DEFAULT '001',
    "MFA_SECRET" VARCHAR2(255),
    "MFA_SECRET_TIME_UNIX" NUMBER(13,0),
    "IS_AUTHEN" VARCHAR2(10) DEFAULT 'N',
    CONSTRAINT "PK_CORE_USERS" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_USERS_USER_NAME" UNIQUE ("USER_NAME")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USERS" IS 'Bảng trung tâm quản lý tài khoản người dùng toàn nhà máy (được MSM, MSA, SLM, APQP và user-service sử dụng trực tiếp để đăng nhập, phân quyền và lấy Email/Họ tên PIC)';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."ID" IS 'Khóa chính tự tăng của bảng người dùng | Ghi chú: Khóa chính (PK). NOT NULL | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USERS_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."USER_NAME" IS 'Tên đăng nhập / Mã nhân viên (V-code, admin...) | Ghi chú: Khóa duy nhất (UK). Được MSM_USER_PERMISSION, MSM_MACHINE.PIC, MSA_MACHINE.MANAGER_ID tham chiếu';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."USER_PASSWORD" IS 'Mật khẩu đăng nhập đã mã hóa MD5 | Ghi chú: MD5 hash (ví dụ: e10adc3949ba59abbe56e057f20f883e = 123456)';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."FACTORY_ID" IS 'Mã nhà máy làm việc của nhân viên | Ghi chú: Khóa ngoại (FK) tham chiếu FACTORY.FACTORY_ID (005 = MKHC) | Mặc định: ''005''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."FULL_NAME" IS 'Họ và tên đầy đủ của nhân viên | Ghi chú: Hiển thị trên giao diện và bảng báo cáo Email nhắc lịch hiệu chuẩn MSM/MSA';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."DIVISION_ID" IS 'Mã khối / bộ phận trực thuộc | Ghi chú: Khóa ngoại (FK) tham chiếu DIVISION_LIST.DIVISION_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."PHONE_NUMBER" IS 'Số điện thoại liên hệ của nhân viên | Ghi chú: Chuỗi số điện thoại';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."EMAIL" IS 'Địa chỉ email công ty của nhân viên (@meiko-elec.com) | Ghi chú: Được msm-service (GetPicEmailData) truy vấn trực tiếp để gửi mail nhắc hiệu chuẩn MSM & đánh giá MSA';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."IS_ACTIVE" IS 'Cờ trạng thái kích hoạt tài khoản | Ghi chú: ''Y'' (Đang hoạt động), ''N'' (Đã khóa) | Mặc định: ''Y''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."NOTE" IS 'Ghi chú tài khoản | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."EDIT_DATE" IS 'Thời điểm cập nhật thông tin tài khoản gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."CREATE_DATE" IS 'Thời điểm tạo tài khoản | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."PROCESS_ID" IS 'Danh sách mã công đoạn nhân viên được phép phụ trách (phân cách bởi dấu phẩy) | Ghi chú: Kiểu CLOB lưu chuỗi mã công đoạn';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."DELETED" IS 'Cờ đánh dấu xóa mềm tài khoản | Ghi chú: ''N'' (Chưa xóa), ''Y'' (Đã xóa) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."GROUP_ID" IS 'Danh sách mã nhóm quyền (USER_GROUP.GROUP_ID) của người dùng, phân cách bởi dấu phẩy | Ghi chú: Ví dụ: MES_000001,QMS_5M1E_000001 | Mặc định: ''-1''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."USER_LEVEL" IS 'Mã cấp bậc của nhân viên | Ghi chú: Khóa ngoại (FK) tham chiếu USER_LEVEL.LEVEL_ID | Mặc định: ''001''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."MFA_SECRET" IS 'Khóa bí mật xác thực 2 lớp (2FA/MFA) | Ghi chú: Chuỗi secret TOTP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."MFA_SECRET_TIME_UNIX" IS 'Thời điểm khởi tạo MFA Secret (Unix Timestamp) | Ghi chú: Đơn vị: Giây';
COMMENT ON COLUMN "MES_CORE_MKHC"."USERS"."IS_AUTHEN" IS 'Cờ bật/tắt yêu cầu xác thực đa yếu tố (MFA/OTP) | Ghi chú: ''N'' (Tắt), ''Y'' (Bật) | Mặc định: ''N''';

-- ----------------------------------------------------------------------------
-- Bảng Core 10 [MES_CORE_MKHC.TREE_MENU]
-- Ý nghĩa: Quản lý cấu trúc cây menu điều hướng đa ngôn ngữ (Việt, Nhật, Anh, Trung) của toàn hệ thống
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."TREE_MENU" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_TREE_MENU_ID".nextval NOT NULL,
    "MENU_ID" VARCHAR2(100) NOT NULL,
    "CORE" VARCHAR2(100) DEFAULT 'MES' NOT NULL,
    "INDEX_ITEM" NUMBER(10,0) DEFAULT 1,
    "PARENT_ID" VARCHAR2(100),
    "URL" VARCHAR2(500),
    "ICON" VARCHAR2(255),
    "LABEL" VARCHAR2(255),
    "DELETED" VARCHAR2(10) DEFAULT 'N',
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "DEPARTMENT_LIST" VARCHAR2(50),
    "SYSTEM_NAME" VARCHAR2(100) DEFAULT 'MES',
    "LABEL_VI" VARCHAR2(255),
    "LABEL_JA" VARCHAR2(255),
    "LABEL_EN" VARCHAR2(255),
    "LABEL_CH" VARCHAR2(255),
    CONSTRAINT "PK_CORE_TREE_MENU" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_TREE_MENU_MENU_ID" UNIQUE ("MENU_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."TREE_MENU" IS 'Quản lý cấu trúc cây menu điều hướng đa ngôn ngữ (Việt, Nhật, Anh, Trung) của toàn hệ thống';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."ID" IS 'Khóa chính tự tăng của bảng menu | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_TREE_MENU_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."MENU_ID" IS 'Mã định danh duy nhất của mục menu / màn hình | Ghi chú: Khóa duy nhất (UK). Được USER_GRANT.GRANT_ID tham chiếu';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."CORE" IS 'Mã phân hệ gốc của mục menu (MES, MASTER, QMS, WMS, MMS...) | Ghi chú: Dùng để gom nhóm phân hệ trên thanh điều hướng | Mặc định: ''MES''';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."INDEX_ITEM" IS 'Thứ tự sắp xếp hiển thị của mục menu trong cùng cấp cha | Ghi chú: Số nguyên dương | Mặc định: 1';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."PARENT_ID" IS 'Mã MENU_ID của mục menu cha | Ghi chú: Cấu trúc cây đệ quy';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."URL" IS 'Đường dẫn route màn hình trên Frontend | Ghi chú: NULL nếu là menu cha chỉ dùng để xổ xuống';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."ICON" IS 'Tên icon hiển thị cạnh tiêu đề menu | Ghi chú: Tên icon hoặc thẻ HTML icon';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."LABEL" IS 'Nhãn hiển thị mặc định của mục menu | Ghi chú: Chuỗi tiêu đề';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."DELETED" IS 'Cờ xóa mềm mục menu | Ghi chú: ''N'' (Hiển thị), ''Y'' (Ẩn/Xóa) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."EDIT_DATE" IS 'Thời điểm cập nhật gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."CREATE_DATE" IS 'Thời điểm tạo mục menu | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."DEPARTMENT_LIST" IS 'Cờ cấu hình menu tự động xổ danh sách công đoạn (NULL: không, 1: có) | Ghi chú: Nếu = 1 sẽ sinh các menu con All + từng DEPARTMENT';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."SYSTEM_NAME" IS 'Mã hệ thống sở hữu menu | Ghi chú: Mặc định: MES | Mặc định: ''MES''';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."LABEL_VI" IS 'Tiêu đề menu tiếng Việt | Ghi chú: Đa ngôn ngữ VI';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."LABEL_JA" IS 'Tiêu đề menu tiếng Nhật | Ghi chú: Đa ngôn ngữ JA';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."LABEL_EN" IS 'Tiêu đề menu tiếng Anh | Ghi chú: Đa ngôn ngữ EN';
COMMENT ON COLUMN "MES_CORE_MKHC"."TREE_MENU"."LABEL_CH" IS 'Tiêu đề menu tiếng Trung | Ghi chú: Đa ngôn ngữ CH';

-- ****************************************************************************
-- LỚP 2.3 - Phân quyền Màn hình (USER_GRANT), Bảo mật & Dynamic API Engine
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng Core 11 [MES_CORE_MKHC.USER_GRANT]
-- Ý nghĩa: Quản lý phân quyền chi tiết giữa Nhóm người dùng (USER_GROUP), Màn hình (TREE_MENU) và Danh sách quyền thao tác (USER_PRIVILEGE)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_GRANT" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_GRANT_ID".nextval NOT NULL,
    "CORE" VARCHAR2(100) NOT NULL,
    "GRANT_ID" VARCHAR2(100) NOT NULL,
    "PRIVILEGE_ID" VARCHAR2(500) NOT NULL,
    "GROUP_ID" VARCHAR2(100) NOT NULL,
    "DELETED" VARCHAR2(10) DEFAULT 'N',
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "DEPARTMENT_ID" VARCHAR2(100),
    "SYSTEM_NAME" VARCHAR2(100) DEFAULT 'MES',
    CONSTRAINT "PK_CORE_USER_GRANT" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_GRANT" IS 'Quản lý phân quyền chi tiết giữa Nhóm người dùng (USER_GROUP), Màn hình (TREE_MENU) và Danh sách quyền thao tác (USER_PRIVILEGE)';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."ID" IS 'Khóa chính tự tăng của bảng phân quyền màn hình | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_GRANT_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."CORE" IS 'Mã phân hệ của màn hình được cấp quyền | Ghi chú: Tương ứng với TREE_MENU.CORE';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."GRANT_ID" IS 'Mã màn hình được cấp quyền | Ghi chú: Khóa ngoại (FK) tham chiếu TREE_MENU.MENU_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."PRIVILEGE_ID" IS 'Danh sách mã quyền được cấp (phân cách bởi dấu phẩy, ví dụ: 001,002,003,004) | Ghi chú: Đối chiếu với USER_PRIVILEGE.PRIVILEGE_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."GROUP_ID" IS 'Mã nhóm người dùng nhận quyền | Ghi chú: Khóa ngoại (FK) tham chiếu USER_GROUP.GROUP_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."DELETED" IS 'Cờ xóa mềm bản ghi phân quyền | Ghi chú: ''N'' / ''Y'' | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."EDIT_DATE" IS 'Thời điểm cập nhật phân quyền | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."CREATE_DATE" IS 'Thời điểm tạo phân quyền | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."DEPARTMENT_ID" IS 'Mã phòng ban/công đoạn áp dụng quyền (NULL tương ứng với All) | Ghi chú: Đối chiếu với DEPARTMENT.DEPARTMENT_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_GRANT"."SYSTEM_NAME" IS 'Mã hệ thống áp dụng phân quyền | Ghi chú: Mặc định: MES | Mặc định: ''MES''';

-- ----------------------------------------------------------------------------
-- Bảng Core 12 [MES_CORE_MKHC.USER_PROCESS]
-- Ý nghĩa: Quản lý phân quyền phụ trách công đoạn sản xuất vật lý cho từng tài khoản người dùng
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_PROCESS" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_PROC_ID".nextval NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "USER_ID" VARCHAR2(100) NOT NULL,
    "PROCESS_PHYSICAL_ID" VARCHAR2(100) NOT NULL,
    "USER_UPDATED" VARCHAR2(100),
    "TIME_UPDATED" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "TIME_UPDATED_UNIX" NUMBER(13,0),
    "DELETED" VARCHAR2(10) DEFAULT 'N',
    "NOTE" VARCHAR2(1000),
    CONSTRAINT "PK_CORE_USER_PROCESS" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_PROCESS" IS 'Quản lý phân quyền phụ trách công đoạn sản xuất vật lý cho từng tài khoản người dùng';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."ID" IS 'Khóa chính tự tăng | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_PROC_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."CREATE_DATE" IS 'Thời điểm tạo | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."EDIT_DATE" IS 'Thời điểm cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."USER_ID" IS 'Mã tài khoản nhân viên được gán công đoạn | Ghi chú: Khóa ngoại (FK) tham chiếu USERS.USER_NAME';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."PROCESS_PHYSICAL_ID" IS 'Mã công đoạn vật lý được phân quyền | Ghi chú: Khóa ngoại (FK) tham chiếu PROCESS_PHYSICAL.PROCESS_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."USER_UPDATED" IS 'Tài khoản quản trị thực hiện cấp quyền | Ghi chú: Mã user cập nhật';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."TIME_UPDATED" IS 'Thời điểm thao tác cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."TIME_UPDATED_UNIX" IS 'Thời điểm cập nhật dạng Unix Timestamp | Ghi chú: Đơn vị: Giây';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."DELETED" IS 'Cờ xóa mềm | Ghi chú: ''N'' / ''Y'' | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_PROCESS"."NOTE" IS 'Ghi chú phân quyền công đoạn | Ghi chú: Văn bản tự do';

-- ----------------------------------------------------------------------------
-- Bảng Core 13 [MES_CORE_MKHC.USER_AUTHEN_OTP]
-- Ý nghĩa: Quản lý mã xác thực OTP gửi qua email khi đăng nhập 2 lớp hoặc khôi phục mật khẩu người dùng
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_AUTHEN_OTP" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_OTP_ID".nextval NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "USER_ID" VARCHAR2(100) NOT NULL,
    "REQUEST_ID" VARCHAR2(255),
    "CODE_AUTHEN" VARCHAR2(20) NOT NULL,
    "TIME_EXPIRED_UNIX" VARCHAR2(50),
    "TIME_EXPIRED" TIMESTAMP(6),
    "IS_ACTIVE" VARCHAR2(10) DEFAULT 'Y',
    "IS_SENT_MAIL" VARCHAR2(10) DEFAULT 'N',
    "TIME_SENT_MAIL_UNIX" VARCHAR2(50),
    CONSTRAINT "PK_CORE_USER_AUTHEN_OTP" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_AUTHEN_OTP" IS 'Quản lý mã xác thực OTP gửi qua email khi đăng nhập 2 lớp hoặc khôi phục mật khẩu người dùng';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."ID" IS 'Khóa chính tự tăng | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_OTP_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."CREATE_DATE" IS 'Thời điểm sinh mã OTP | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."EDIT_DATE" IS 'Thời điểm cập nhật trạng thái OTP | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."USER_ID" IS 'Mã tài khoản người dùng yêu cầu OTP | Ghi chú: Khóa ngoại (FK) tham chiếu USERS.USER_NAME';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."REQUEST_ID" IS 'Mã định danh phiên yêu cầu OTP | Ghi chú: Format: <USER_ID>_<TIMESTAMP_MS>';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."CODE_AUTHEN" IS 'Mã OTP gồm 6 chữ số | Ghi chú: Ví dụ: 974705';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."TIME_EXPIRED_UNIX" IS 'Thời điểm hết hạn mã OTP (Unix Timestamp) | Ghi chú: Đơn vị: Giây';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."TIME_EXPIRED" IS 'Thời điểm hết hạn mã OTP (Timestamp) | Ghi chú: Timestamp hết hạn';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."IS_ACTIVE" IS 'Trạng thái hiệu lực của mã OTP | Ghi chú: ''Y'' (Còn hiệu lực), ''N'' (Đã dùng/Hết hạn) | Mặc định: ''Y''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."IS_SENT_MAIL" IS 'Cờ xác nhận đã gửi email OTP | Ghi chú: ''Y'' / ''N'' | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_AUTHEN_OTP"."TIME_SENT_MAIL_UNIX" IS 'Thời điểm gửi mail thành công (Unix Timestamp) | Ghi chú: Đơn vị: Giây';

-- ----------------------------------------------------------------------------
-- Bảng Core 14 [MES_CORE_MKHC.USER_RECOVERY]
-- Ý nghĩa: Lưu trữ bản sao lưu thông tin tài khoản người dùng phục vụ khôi phục (Recovery) khi có sự cố thay đổi quyền/mật khẩu
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_RECOVERY" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_USER_REC_ID".nextval NOT NULL,
    "USER_NAME" VARCHAR2(100) NOT NULL,
    "USER_PASSWORD" VARCHAR2(255),
    "FACTORY_ID" VARCHAR2(50),
    "FULL_NAME" VARCHAR2(255),
    "DIVISION_ID" VARCHAR2(50),
    "PHONE_NUMBER" VARCHAR2(50),
    "EMAIL" VARCHAR2(255),
    "IS_ACTIVE" VARCHAR2(10) DEFAULT 'Y',
    "NOTE" VARCHAR2(1000),
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "PROCESS_ID" CLOB,
    "DELETED" VARCHAR2(10) DEFAULT 'N',
    "GROUP_ID" VARCHAR2(2000),
    "USER_LEVEL" VARCHAR2(50),
    "MFA_SECRET" VARCHAR2(255),
    "MFA_SECRET_TIME_UNIX" NUMBER(13,0),
    "IS_AUTHEN" VARCHAR2(10) DEFAULT 'N',
    CONSTRAINT "PK_CORE_USER_RECOVERY" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_RECOVERY" IS 'Lưu trữ bản sao lưu thông tin tài khoản người dùng phục vụ khôi phục (Recovery) khi có sự cố thay đổi quyền/mật khẩu';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."ID" IS 'Khóa chính bản ghi sao lưu user | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_USER_REC_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."USER_NAME" IS 'Tên đăng nhập / Mã nhân viên | Ghi chú: Tham chiếu USERS.USER_NAME';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."USER_PASSWORD" IS 'Mật khẩu MD5 tại thời điểm sao lưu | Ghi chú: MD5 hash';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."FACTORY_ID" IS 'Mã nhà máy | Ghi chú: 001, 005...';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."FULL_NAME" IS 'Họ và tên nhân viên | Ghi chú: Chuỗi họ tên';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."DIVISION_ID" IS 'Mã khối/bộ phận | Ghi chú: 001, 002...';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."PHONE_NUMBER" IS 'Số điện thoại | Ghi chú: Chuỗi SĐT';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."EMAIL" IS 'Địa chỉ email | Ghi chú: Email nhân viên';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."IS_ACTIVE" IS 'Trạng thái kích hoạt | Ghi chú: ''Y'' / ''N'' | Mặc định: ''Y''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."NOTE" IS 'Ghi chú | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."EDIT_DATE" IS 'Thời điểm cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."CREATE_DATE" IS 'Thời điểm tạo | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."PROCESS_ID" IS 'Danh sách công đoạn phụ trách | Ghi chú: CLOB';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."DELETED" IS 'Cờ xóa mềm | Ghi chú: ''N'' / ''Y'' | Mặc định: ''N''';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."GROUP_ID" IS 'Danh sách nhóm quyền | Ghi chú: Chuỗi GROUP_ID';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."USER_LEVEL" IS 'Cấp bậc nhân viên | Ghi chú: 001, 002...';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."MFA_SECRET" IS 'Khóa MFA | Ghi chú: Secret key';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."MFA_SECRET_TIME_UNIX" IS 'Thời gian tạo MFA | Ghi chú: Unix timestamp';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_RECOVERY"."IS_AUTHEN" IS 'Cờ bật MFA | Ghi chú: ''N'' / ''Y'' | Mặc định: ''N''';

-- ----------------------------------------------------------------------------
-- Bảng Core 15 [MES_CORE_MKHC.TOKEN_REF]
-- Ý nghĩa: Quản lý danh sách phiên token / refresh token phục vụ kiểm soát đăng nhập của user-service
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."TOKEN_REF" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_TOKEN_REF_ID".nextval NOT NULL,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "TIME_UNIX" VARCHAR2(50),
    "NOTE" VARCHAR2(1000),
    "IS_ACTIVE" VARCHAR2(10) DEFAULT 'Y',
    CONSTRAINT "PK_CORE_TOKEN_REF" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."TOKEN_REF" IS 'Quản lý danh sách phiên token / refresh token phục vụ kiểm soát đăng nhập của user-service';
COMMENT ON COLUMN "MES_CORE_MKHC"."TOKEN_REF"."ID" IS 'Khóa chính tự tăng | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_TOKEN_REF_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."TOKEN_REF"."EDIT_DATE" IS 'Thời điểm cập nhật | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."TOKEN_REF"."CREATE_DATE" IS 'Thời điểm tạo token | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."TOKEN_REF"."TIME_UNIX" IS 'Thời gian hiệu lực dạng Unix Timestamp | Ghi chú: Đơn vị: Giây';
COMMENT ON COLUMN "MES_CORE_MKHC"."TOKEN_REF"."NOTE" IS 'Ghi chú phiên đăng nhập | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_CORE_MKHC"."TOKEN_REF"."IS_ACTIVE" IS 'Cờ hiệu lực của token | Ghi chú: ''Y'' (Đang hoạt động), ''N'' (Thu hồi) | Mặc định: ''Y''';

-- ----------------------------------------------------------------------------
-- Bảng Core 16 [MES_CORE_MKHC.DYNAMIC_API]
-- Ý nghĩa: Bảng Engine cốt lõi lưu trữ toàn bộ các câu lệnh SQL động (60 API MSM_* và MSA_*, cùng API của SLM/APQP) để dynamic-api-service thực thi trực tiếp
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."DYNAMIC_API" (
    "DB_SCHEMA" VARCHAR2(100) DEFAULT 'mes_qms_mkhc' NOT NULL,
    "API_ID" VARCHAR2(255) NOT NULL,
    "API_METHOD" VARCHAR2(20) DEFAULT 'GET' NOT NULL,
    "SQL_CMD" CLOB NOT NULL,
    "FILTER_OPTIONS" CLOB DEFAULT '[]',
    "SORT_OPTIONS" CLOB DEFAULT '[]',
    "SQL_DIRECT_PARAMS" CLOB DEFAULT '[]',
    "NOTE" VARCHAR2(2000),
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_DYNAMIC_API_ID".nextval NOT NULL,
    CONSTRAINT "PK_CORE_DYNAMIC_API" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_DYNAMIC_API_API_ID" UNIQUE ("API_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."DYNAMIC_API" IS 'Bảng Engine cốt lõi lưu trữ toàn bộ các câu lệnh SQL động (60 API MSM_* và MSA_*, cùng API của SLM/APQP) để dynamic-api-service thực thi trực tiếp';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."DB_SCHEMA" IS 'Tên schema cơ sở dữ liệu đích thực thi câu lệnh SQL | Ghi chú: Ví dụ: mes_qms_mkhc, mes_core_mkhc, mes_data_mkhc | Mặc định: ''mes_qms_mkhc''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."API_ID" IS 'Mã định danh duy nhất của API động (MSM_MACHINE_GET_001, MSA_JUDGE_GET_001...) | Ghi chú: Khóa duy nhất (UK). Frontend gọi qua /api/dynamic/:apiId';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."API_METHOD" IS 'Phương thức HTTP của API (GET, POST, PUT, DELETE) | Ghi chú: NOT NULL | Mặc định: ''GET''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."SQL_CMD" IS 'Câu lệnh SQL (SELECT, INSERT, UPDATE, MERGE, DELETE) thực thi trên Oracle | Ghi chú: Kiểu CLOB hỗ trợ bind biến :PARAM và {{WHERE}}';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."FILTER_OPTIONS" IS 'Cấu hình JSON các trường bộ lọc động trên giao diện | Ghi chú: Mảng JSON filter config | Mặc định: ''[]''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."SORT_OPTIONS" IS 'Cấu hình JSON các trường sắp xếp cho phép | Ghi chú: Mảng JSON sort config | Mặc định: ''[]''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."SQL_DIRECT_PARAMS" IS 'Cấu hình JSON ánh xạ tham số truyền trực tiếp vào SQL | Ghi chú: Mảng JSON parameter mapping | Mặc định: ''[]''';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."NOTE" IS 'Mô tả chức năng nghiệp vụ của API động | Ghi chú: Văn bản giải thích API';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."CREATE_DATE" IS 'Thời điểm tạo API | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."EDIT_DATE" IS 'Thời điểm cập nhật API gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."DYNAMIC_API"."ID" IS 'Khóa chính tự tăng của bảng DYNAMIC_API | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_DYNAMIC_API_ID".nextval';

-- ----------------------------------------------------------------------------
-- Bảng Core 17 [MES_CORE_MKHC.EXCEL_CONFIG]
-- Ý nghĩa: Quản lý cấu hình ánh xạ cột xuất/nhập báo cáo Excel cho các phân hệ (bao gồm MSM_SAVE_EXCEL_CONFIG_001 & MSM_GET_EXCEL_CONFIG_001)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."EXCEL_CONFIG" (
    "ID" NUMBER(10,0) DEFAULT "MES_CORE_MKHC"."SEQ_CORE_EXCEL_CFG_ID".nextval NOT NULL,
    "TABLE_ID" VARCHAR2(255) NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT 0,
    "EDIT_DATE_UNIX" NUMBER(13,0) DEFAULT 0,
    "UPLOADER_ID" VARCHAR2(100),
    "CUSTOMER_ID" VARCHAR2(100),
    "EXCEL_WRITE_CONFIG" CLOB,
    "INPUT_DIR" VARCHAR2(1000),
    "OUTPUT_DIR" VARCHAR2(1000),
    "SYSTEM_ID" VARCHAR2(100) DEFAULT 'MSM',
    "EXCEL_READ_CONFIG" CLOB,
    "CONFIG_NAME" VARCHAR2(255),
    CONSTRAINT "PK_CORE_EXCEL_CONFIG" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_CORE_EXCEL_CONFIG_TABLE_ID" UNIQUE ("TABLE_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."EXCEL_CONFIG" IS 'Quản lý cấu hình ánh xạ cột xuất/nhập báo cáo Excel cho các phân hệ (bao gồm MSM_SAVE_EXCEL_CONFIG_001 & MSM_GET_EXCEL_CONFIG_001)';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."ID" IS 'Khóa chính tự tăng | Ghi chú: Khóa chính (PK) | Mặc định: "MES_CORE_MKHC"."SEQ_CORE_EXCEL_CFG_ID".nextval';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."TABLE_ID" IS 'Mã định danh bảng / mẫu báo cáo Excel | Ghi chú: Khóa duy nhất (UK)';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."CREATE_DATE" IS 'Thời điểm tạo cấu hình | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."EDIT_DATE" IS 'Thời điểm sửa cấu hình | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."CREATE_DATE_UNIX" IS 'Thời điểm tạo (Unix Timestamp) | Ghi chú: Đơn vị: Giây | Mặc định: 0';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."EDIT_DATE_UNIX" IS 'Thời điểm sửa (Unix Timestamp) | Ghi chú: Đơn vị: Giây | Mặc định: 0';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."UPLOADER_ID" IS 'Tài khoản người cấu hình | Ghi chú: Tham chiếu USERS.USER_NAME';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."CUSTOMER_ID" IS 'Mã khách hàng áp dụng (nếu có) | Ghi chú: Tùy chọn';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."EXCEL_WRITE_CONFIG" IS 'Chuỗi JSON cấu hình xuất dữ liệu ra file Excel | Ghi chú: Kiểu CLOB';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."INPUT_DIR" IS 'Đường dẫn thư mục tệp mẫu đầu vào | Ghi chú: Path thư mục';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."OUTPUT_DIR" IS 'Đường dẫn thư mục kết xuất tệp Excel | Ghi chú: Path thư mục';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."SYSTEM_ID" IS 'Mã phân hệ sử dụng (MSM, MSA, SLM...) | Ghi chú: Phân loại theo hệ thống | Mặc định: ''MSM''';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."EXCEL_READ_CONFIG" IS 'Chuỗi JSON cấu hình đọc dữ liệu từ file Excel import | Ghi chú: Kiểu CLOB';
COMMENT ON COLUMN "MES_CORE_MKHC"."EXCEL_CONFIG"."CONFIG_NAME" IS 'Tên hiển thị của cấu hình Excel | Ghi chú: Chuỗi mô tả';

-- ----------------------------------------------------------------------------
-- Bảng Core 18 [MES_CORE_MKHC.USER_TABLE_COLUMN_SETTINGS]
-- Ý nghĩa: Lưu trữ cấu hình cá nhân hóa cột bảng dữ liệu (ẩn/hiện, độ rộng, thứ tự cột m-advance-table) theo từng tài khoản người dùng và màn hình
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS" (
    "SETTING_ID" VARCHAR2(64) DEFAULT RAWTOHEX(SYS_GUID()) NOT NULL,
    "USER_NAME" VARCHAR2(100) NOT NULL,
    "SCREEN" VARCHAR2(255) NOT NULL,
    "TABLE_ID" VARCHAR2(255) NOT NULL,
    "CONFIG" CLOB,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_CORE_USER_TABLE_COLUMN_SETTINGS" PRIMARY KEY ("SETTING_ID")
);

COMMENT ON TABLE "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS" IS 'Lưu trữ cấu hình cá nhân hóa cột bảng dữ liệu (ẩn/hiện, độ rộng, thứ tự cột m-advance-table) theo từng tài khoản người dùng và màn hình';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."SETTING_ID" IS 'Khóa chính định danh cấu hình cột (UUID/GUID) | Ghi chú: Khóa chính (PK). Tự sinh bằng SYS_GUID() | Mặc định: RAWTOHEX(SYS_GUID())';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."USER_NAME" IS 'Mã tài khoản người dùng sở hữu cấu hình bảng | Ghi chú: Khóa ngoại (FK) tham chiếu USERS.USER_NAME';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."SCREEN" IS 'Mã màn hình chứa bảng dữ liệu | Ghi chú: NOT NULL';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."TABLE_ID" IS 'Mã định danh bảng (tableId) trên màn hình | Ghi chú: NOT NULL';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."CONFIG" IS 'Chuỗi JSON lưu trạng thái ẩn/hiện và thứ tự các cột | Ghi chú: Kiểu CLOB';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."CREATE_DATE" IS 'Thời điểm lưu cấu hình lần đầu | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS"."EDIT_DATE" IS 'Thời điểm cập nhật cấu hình gần nhất | Ghi chú: Timestamp hệ thống | Mặc định: CURRENT_TIMESTAMP';

-- ----------------------------------------------------------------------------
-- RÀNG BUỘC KHÓA NGOẠI (FOREIGN KEYS) NỘI BỘ SCHEMA MES_CORE_MKHC
-- ----------------------------------------------------------------------------
ALTER TABLE "MES_CORE_MKHC"."DEPARTMENT" ADD CONSTRAINT "FK_CORE_DEPT_FACTORY" FOREIGN KEY ("FACTORY_ID") REFERENCES "MES_CORE_MKHC"."FACTORY" ("FACTORY_ID");
ALTER TABLE "MES_CORE_MKHC"."PROCESS_PHYSICAL" ADD CONSTRAINT "FK_CORE_PROC_DEPT" FOREIGN KEY ("DEPARTMENT_ID") REFERENCES "MES_CORE_MKHC"."DEPARTMENT" ("DEPARTMENT_ID");
ALTER TABLE "MES_CORE_MKHC"."PROCESS_PHYSICAL" ADD CONSTRAINT "FK_CORE_PROC_GRP" FOREIGN KEY ("PHYSICAL_GROUP_ID") REFERENCES "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP" ("PHYSICAL_GROUP_ID");
ALTER TABLE "MES_CORE_MKHC"."USERS" ADD CONSTRAINT "FK_CORE_USERS_FACTORY" FOREIGN KEY ("FACTORY_ID") REFERENCES "MES_CORE_MKHC"."FACTORY" ("FACTORY_ID");
ALTER TABLE "MES_CORE_MKHC"."USERS" ADD CONSTRAINT "FK_CORE_USERS_DIV" FOREIGN KEY ("DIVISION_ID") REFERENCES "MES_CORE_MKHC"."DIVISION_LIST" ("DIVISION_ID");
ALTER TABLE "MES_CORE_MKHC"."USERS" ADD CONSTRAINT "FK_CORE_USERS_LEVEL" FOREIGN KEY ("USER_LEVEL") REFERENCES "MES_CORE_MKHC"."USER_LEVEL" ("LEVEL_ID");
ALTER TABLE "MES_CORE_MKHC"."USER_GRANT" ADD CONSTRAINT "FK_CORE_GRANT_MENU" FOREIGN KEY ("GRANT_ID") REFERENCES "MES_CORE_MKHC"."TREE_MENU" ("MENU_ID");
ALTER TABLE "MES_CORE_MKHC"."USER_GRANT" ADD CONSTRAINT "FK_CORE_GRANT_GROUP" FOREIGN KEY ("GROUP_ID") REFERENCES "MES_CORE_MKHC"."USER_GROUP" ("GROUP_ID");
ALTER TABLE "MES_CORE_MKHC"."USER_PROCESS" ADD CONSTRAINT "FK_CORE_UPROC_USER" FOREIGN KEY ("USER_ID") REFERENCES "MES_CORE_MKHC"."USERS" ("USER_NAME");
ALTER TABLE "MES_CORE_MKHC"."USER_PROCESS" ADD CONSTRAINT "FK_CORE_UPROC_PROC" FOREIGN KEY ("PROCESS_PHYSICAL_ID") REFERENCES "MES_CORE_MKHC"."PROCESS_PHYSICAL" ("PROCESS_ID");
ALTER TABLE "MES_CORE_MKHC"."USER_AUTHEN_OTP" ADD CONSTRAINT "FK_CORE_OTP_USER" FOREIGN KEY ("USER_ID") REFERENCES "MES_CORE_MKHC"."USERS" ("USER_NAME");
ALTER TABLE "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS" ADD CONSTRAINT "FK_CORE_TBLCFG_USER" FOREIGN KEY ("USER_NAME") REFERENCES "MES_CORE_MKHC"."USERS" ("USER_NAME");

-- ----------------------------------------------------------------------------
-- CẤP QUYỀN TRUY CẬP & THAM CHIẾU KHÓA NGOẠI XUYÊN SCHEMA (CROSS-SCHEMA GRANTS)
-- Chạy ngay sau Tầng 2 để MES_QMS_MKHC (và MES_DATA_MKHC) có quyền REFERENCES/SELECT
-- ----------------------------------------------------------------------------
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."FACTORY" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."DIVISION_LIST" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."DEPARTMENT" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."PROCESS_PHYSICAL_GROUP" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."PROCESS_PHYSICAL" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_LEVEL" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_GROUP" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_PRIVILEGE" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USERS" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."TREE_MENU" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_GRANT" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_PROCESS" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_AUTHEN_OTP" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_RECOVERY" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."TOKEN_REF" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."DYNAMIC_API" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."EXCEL_CONFIG" TO "MES_QMS_MKHC";
GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_CORE_MKHC"."USER_TABLE_COLUMN_SETTINGS" TO "MES_QMS_MKHC";

-- ============================================================================
-- TẦNG 4: PHÂN HỆ MSM & MSA — QUẢN LÝ THIẾT BỊ ĐO LƯỜNG, HIỆU CHUẨN & ĐÁNH GIÁ MSA (SCHEMA: MES_QMS_MKHC) (9 BẢNG)
-- Các bảng được sắp xếp chặt chẽ theo tầng phụ thuộc: Bảng Cha (Master) tạo trước -> Bảng Con tạo sau
-- ============================================================================

-- ****************************************************************************
-- TẦNG 4.1 [MSM - DANH MỤC GỐC & PHÂN QUYỀN]: PHÒNG BAN MÁY ĐO, QUYỀN USER, KẾ HOẠCH THÁNG & SƠ ĐỒ DẪN CHUẨN
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_MACHINE_DEPARTMENT
-- Ý nghĩa: Quản lý danh mục phòng ban, bộ phận và công đoạn sử dụng thiết bị đo lường
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT" (
    "ID" NUMBER(38,0) DEFAULT "MES_QMS_MKHC"."ISEQ$$_81645".nextval NOT NULL,
    "DEPARTMENT_ID" VARCHAR2(255) NOT NULL,
    "DEPARTMENT_NAME" VARCHAR2(255) NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    CONSTRAINT "PK_MSM_MACHINE_DEPARTMENT" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_MSM_MACHINE_DEPARTMENT_DEPA" UNIQUE ("DEPARTMENT_ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT" IS 'Quản lý danh mục phòng ban, bộ phận và công đoạn sử dụng thiết bị đo lường';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT"."ID" IS 'Khóa chính định danh tự tăng của bảng phòng ban thiết bị | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81645".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT"."DEPARTMENT_ID" IS 'Mã định danh phòng ban / bộ phận / công đoạn sử dụng máy | Ghi chú: Khóa duy nhất (UK). Ví dụ: HMA01004_AUTOTR, HQA01001...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT"."DEPARTMENT_NAME" IS 'Tên hiển thị đầy đủ của phòng ban / bộ phận / công đoạn | Ghi chú: NOT NULL. Tên bộ phận bằng tiếng Việt/Anh';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT"."CREATE_DATE" IS 'Thời điểm tạo danh mục phòng ban trên hệ thống | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT"."EDIT_DATE" IS 'Thời điểm chỉnh sửa thông tin phòng ban gần nhất | Ghi chú: Cập nhật khi đổi tên hoặc thông tin bộ phận | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT"."CREATE_DATE_UNIX" IS 'Thời điểm tạo bản ghi phòng ban dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT" TO "MES_CORE_MKHC";

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_USER_PERMISSION
-- Ý nghĩa: Quản lý phân quyền truy cập và thao tác nghiệp vụ của người dùng trong phân hệ MSM
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_USER_PERMISSION" (
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_115495".nextval NOT NULL,
    "USER_NAME" VARCHAR2(100) NOT NULL,
    "HAS_PERMISSION" CHAR(1) DEFAULT 'N' NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP NOT NULL,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_MSM_USER_PERMISSION" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_MSM_USER_PERMISSION_USER_NA" UNIQUE ("USER_NAME")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_USER_PERMISSION" IS 'Quản lý phân quyền truy cập và thao tác nghiệp vụ của người dùng trong phân hệ MSM';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_PERMISSION"."ID" IS 'Khóa chính định danh tự tăng của bảng phân quyền MSM | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_115495".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_PERMISSION"."USER_NAME" IS 'Tên đăng nhập / mã nhân viên (V-code) được phân quyền | Ghi chú: Khóa duy nhất (UK). NOT NULL, định danh tài khoản người dùng';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_PERMISSION"."HAS_PERMISSION" IS 'Cờ cấp quyền thao tác và phê duyệt trong hệ thống MSM | Ghi chú: NOT NULL. Giá trị: ''Y'' (Có quyền quản trị), ''N'' (Chỉ xem - mặc định) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_PERMISSION"."CREATE_DATE" IS 'Thời điểm cấp quyền cho người dùng | Ghi chú: NOT NULL. Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_PERMISSION"."EDIT_DATE" IS 'Thời điểm thay đổi quyền hạn gần nhất | Ghi chú: Cập nhật khi cấp hoặc thu hồi quyền | Mặc định: CURRENT_TIMESTAMP';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_USER_PERMISSION" TO "MES_CORE_MKHC";

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_PLAN_FILE
-- Ý nghĩa: Quản lý tệp tài liệu kế hoạch hiệu chuẩn thiết bị đo lường tổng thể theo từng tháng và năm
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_PLAN_FILE" (
    "ID" NUMBER(38,0) DEFAULT "MES_QMS_MKHC"."ISEQ$$_81705".nextval NOT NULL,
    "MONTH" NUMBER(2,0) DEFAULT 1,
    "YEAR" NUMBER(4,0) DEFAULT 2026,
    "MONTH_ATTACHMENT" CLOB,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    CONSTRAINT "PK_MSM_PLAN_FILE" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_PLAN_FILE" IS 'Quản lý tệp tài liệu kế hoạch hiệu chuẩn thiết bị đo lường tổng thể theo từng tháng và năm';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."ID" IS 'Khóa chính định danh tự tăng của bản ghi tệp kế hoạch | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81705".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."MONTH" IS 'Tháng áp dụng của tệp kế hoạch hiệu chuẩn | Ghi chú: Giá trị số nguyên từ 1 đến 12 | Mặc định: 1';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."YEAR" IS 'Năm áp dụng của tệp kế hoạch hiệu chuẩn | Ghi chú: Giá trị năm gồm 4 chữ số (ví dụ: 2025, 2026) | Mặc định: 2026';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."MONTH_ATTACHMENT" IS 'Nội dung / danh sách đường dẫn các tệp kế hoạch hiệu chuẩn tháng | Ghi chú: Kiểu CLOB lưu chuỗi JSON/URL các tệp đính kèm';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."CREATE_DATE" IS 'Thời điểm tải tệp kế hoạch lên hệ thống | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."EDIT_DATE" IS 'Thời điểm cập nhật tệp kế hoạch gần nhất | Ghi chú: Cập nhật khi thay thế hoặc bổ sung tệp kế hoạch | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_PLAN_FILE"."CREATE_DATE_UNIX" IS 'Thời điểm tạo bản ghi kế hoạch dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_PLAN_FILE" TO "MES_CORE_MKHC";

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_TRACE_DIAGRAM
-- Ý nghĩa: Quản lý hồ sơ và tệp đính kèm sơ đồ dẫn chuẩn đo lường theo từng khách hàng
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM" (
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_81674".nextval NOT NULL,
    "CUSTOMER_ID" VARCHAR2(36) DEFAULT REGEXP_REPLACE(RAWTOHEX(SYS_GUID()), '(.{8})(.{4})(.{4})(.{4})(.{12})', '\1-\2-\3-\4-\5') NOT NULL,
    "CUSTOMER_NAME" VARCHAR2(255) NOT NULL,
    "TRACE_DIAGRAM_ATTACHMENT" CLOB,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "EDIT_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "PK_MSM_TRACE_DIAGRAM" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_MSM_TRACE_DIAGRAM_CUSTOMER_" UNIQUE ("CUSTOMER_ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM" IS 'Quản lý hồ sơ và tệp đính kèm sơ đồ dẫn chuẩn đo lường theo từng khách hàng';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."ID" IS 'Khóa chính định danh tự tăng của bản ghi sơ đồ dẫn chuẩn | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81674".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."CUSTOMER_ID" IS 'Mã định danh duy nhất (UUID) của khách hàng áp dụng sơ đồ dẫn chuẩn | Ghi chú: Khóa duy nhất (UK). NOT NULL, tự sinh bằng hàm SYS_GUID() | Mặc định: REGEXP_REPLACE(RAWTOHEX(SYS_GUID()), ''(.{8})(.{4})(.{4})(.{4})(.{12})'', ''\1-\2-\3-\4-\5'')';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."CUSTOMER_NAME" IS 'Tên khách hàng yêu cầu quản lý sơ đồ dẫn chuẩn đo lường | Ghi chú: NOT NULL. Ví dụ: Apple, Samsung, Honda, Denso...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."TRACE_DIAGRAM_ATTACHMENT" IS 'Đường dẫn tệp đính kèm sơ đồ dẫn chuẩn đo lường (Traceability Diagram) | Ghi chú: Kiểu CLOB lưu danh sách URL tải tệp sơ đồ';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."CREATE_DATE_UNIX" IS 'Thời điểm tạo bản ghi sơ đồ dẫn chuẩn dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."EDIT_DATE_UNIX" IS 'Thời điểm cập nhật bản ghi sơ đồ dẫn chuẩn dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây) | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."CREATE_DATE" IS 'Thời điểm tạo bản ghi sơ đồ dẫn chuẩn | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM"."EDIT_DATE" IS 'Thời điểm cập nhật sơ đồ dẫn chuẩn gần nhất | Ghi chú: Cập nhật khi thay đổi tên khách hàng hoặc tệp đính kèm | Mặc định: CURRENT_TIMESTAMP';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_TRACE_DIAGRAM" TO "MES_CORE_MKHC";

-- ****************************************************************************
-- TẦNG 4.2 [MSM - THỰC THỂ CHÍNH]: HỒ SƠ THIẾT BỊ ĐO LƯỜNG & DANH SÁCH EMAIL NHẬN CẢNH BÁO (PHỤ THUỘC TẦNG 4.1)
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_MACHINE
-- Ý nghĩa: Quản lý hồ sơ thiết bị đo lường, thông số kỹ thuật, trạng thái và chu kỳ hiệu chuẩn định kỳ
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_MACHINE" (
    "MACHINE_NAME" VARCHAR2(255) NOT NULL,
    "MODEL" VARCHAR2(255),
    "SERIAL_NUMBER" VARCHAR2(255),
    "PIC" VARCHAR2(255),
    "DEPARTMENT_ID" VARCHAR2(255),
    "CALIBRATOR" VARCHAR2(255),
    "LAST_CALIBRATION" NUMBER(13,0) DEFAULT 0,
    "NEXT_CALIBRATION" NUMBER(13,0) DEFAULT 0,
    "CALIBRATION_STATUS" VARCHAR2(30) DEFAULT 'Not due yet',
    "INSPECT_CYCLE" NUMBER(13,0) DEFAULT 12,
    "SPEC" VARCHAR2(3000),
    "PRECISION" VARCHAR2(3000),
    "MAKER" VARCHAR2(255),
    "CALIBRATE_SHEET" VARCHAR2(10) DEFAULT 'N',
    "ABNORMAL_SHEET" VARCHAR2(10) DEFAULT 'N',
    "APPLIED_STANDARD" VARCHAR2(255),
    "NOTE" VARCHAR2(3000),
    "STATUS" VARCHAR2(30) DEFAULT 'Active',
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_81616".nextval NOT NULL,
    "REGISTERED_DATE" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "MACHINE_ID" VARCHAR2(255) NOT NULL,
    "PURPOSE" VARCHAR2(3000),
    "IS_MSA" VARCHAR2(10) DEFAULT 'N',
    "IMG_URL" VARCHAR2(1000),
    "IS_ARCHIVE" VARCHAR2(10) DEFAULT 'N',
    "NEXT_DUE_DATE" NUMBER(13,0) DEFAULT 0,
    "PROJECT_NAME" VARCHAR2(3000),
    "MACHINE_ATTACHMENT" VARCHAR2(3000),
    CONSTRAINT "PK_MSM_MACHINE" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_MSM_MACHINE_MACHINE_ID" UNIQUE ("MACHINE_ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_MACHINE" IS 'Quản lý hồ sơ thiết bị đo lường, thông số kỹ thuật, trạng thái và chu kỳ hiệu chuẩn định kỳ';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."MACHINE_NAME" IS 'Tên gọi của thiết bị đo lường / dụng cụ kiểm tra | Ghi chú: NOT NULL. Ví dụ: Thước cặp điện tử, Máy đo 2D, Máy đo X-Ray...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."MODEL" IS 'Mã mẫu máy (Model) do nhà sản xuất quy định | Ghi chú: Thông tin định danh kỹ thuật của dòng thiết bị';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."SERIAL_NUMBER" IS 'Số sê-ri (Serial Number) duy nhất của thiết bị từ nhà sản xuất | Ghi chú: Dùng để đối chiếu vật lý trên tem thiết bị';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."PIC" IS 'Mã nhân viên của người phụ trách quản lý thiết bị (PIC) | Ghi chú: Tham chiếu mã nhân viên (V-code) bộ phận quản lý';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."DEPARTMENT_ID" IS 'Mã phòng ban / bộ phận / công đoạn đang quản lý và sử dụng máy | Ghi chú: Khóa ngoại (FK) tham chiếu MSM_MACHINE_DEPARTMENT.DEPARTMENT_ID';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."CALIBRATOR" IS 'Đơn vị hoặc cá nhân thực hiện hiệu chuẩn thiết bị | Ghi chú: Hiệu chuẩn nội bộ (QA) hoặc tổ chức bên ngoài (JQA, Quatest...)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."LAST_CALIBRATION" IS 'Thời điểm thực hiện hiệu chuẩn gần nhất của thiết bị | Ghi chú: Đơn vị: Unix Timestamp (giây) | Mặc định: 0';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."NEXT_CALIBRATION" IS 'Thời điểm đến hạn hiệu chuẩn kế tiếp theo chu kỳ | Ghi chú: Đơn vị: Unix Timestamp (giây) | Mặc định: 0';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."CALIBRATION_STATUS" IS 'Trạng thái hiệu chuẩn hiện tại của thiết bị đo | Ghi chú: Giá trị: Active, Start calibration, In progress, Not due yet, Overdue, Unused | Mặc định: ''Not due yet''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."INSPECT_CYCLE" IS 'Chu kỳ kiểm định / hiệu chuẩn định kỳ của thiết bị | Ghi chú: Đơn vị: Tháng (mặc định 12 tháng/lần) | Mặc định: 12';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."SPEC" IS 'Thông số kỹ thuật / dải đo (Measurement Range) của thiết bị | Ghi chú: Ví dụ: 0 - 150 mm, 0 - 25 mm...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."PRECISION" IS 'Cấp chính xác / độ phân giải / sai số cho phép của thiết bị | Ghi chú: Ví dụ: ±0.01 mm, 0.001 mm...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."MAKER" IS 'Tên hãng chế tạo / nhà sản xuất thiết bị đo lường | Ghi chú: Ví dụ: Mitutoyo, Keyence, Nikon, Olympus...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."CALIBRATE_SHEET" IS 'Cờ xác nhận thiết bị đã có phiếu/chứng chỉ hiệu chuẩn hay chưa | Ghi chú: Giá trị: ''Y'' (Có phiếu hiệu chuẩn), ''N'' (Không có) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."ABNORMAL_SHEET" IS 'Cờ xác nhận thiết bị có phát sinh phiếu báo cáo bất thường không | Ghi chú: Giá trị: ''Y'' (Có phiếu bất thường), ''N'' (Bình thường) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."APPLIED_STANDARD" IS 'Tiêu chuẩn kỹ thuật áp dụng để hiệu chuẩn thiết bị | Ghi chú: Tiêu chuẩn nội bộ Meiko hoặc tiêu chuẩn quốc tế (JIS, ISO)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."NOTE" IS 'Ghi chú bổ sung về tình trạng hoặc lưu ý sử dụng thiết bị | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."STATUS" IS 'Trạng thái vận hành / sử dụng hiện tại của thiết bị | Ghi chú: Giá trị: Active (Đang sử dụng), Unused (Ngừng sử dụng), Broken (Hỏng) | Mặc định: ''Active''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."CREATE_DATE" IS 'Thời điểm khởi tạo hồ sơ thiết bị trong hệ thống | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."EDIT_DATE" IS 'Thời điểm cập nhật thông tin hồ sơ thiết bị gần nhất | Ghi chú: Cập nhật tự động khi chỉnh sửa hồ sơ máy | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."ID" IS 'Khóa chính định danh tự tăng của bảng thiết bị đo | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81616".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."REGISTERED_DATE" IS 'Thời điểm đăng ký thiết bị đo vào hệ thống quản lý | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính khi tạo mới | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."MACHINE_ID" IS 'Mã quản lý nội bộ duy nhất của thiết bị đo lường | Ghi chú: Khóa duy nhất (UK). Tiền tố chuẩn: HA-, HB-, HC-, HD-, HF-, HG-, HS...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."PURPOSE" IS 'Mục đích sử dụng / công đoạn kiểm tra của thiết bị trong sản xuất | Ghi chú: Mô tả chi tiết ứng dụng đo lường';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."IS_MSA" IS 'Cờ đánh dấu thiết bị có thuộc diện phải đánh giá MSA hay không | Ghi chú: Giá trị: ''Y'' (Có áp dụng MSA), ''N'' (Không áp dụng MSA) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."IMG_URL" IS 'Đường dẫn URL ảnh chụp thực tế của thiết bị đo lường | Ghi chú: Dùng để hiển thị hình ảnh nhận diện thiết bị trên giao diện';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."IS_ARCHIVE" IS 'Cờ đánh dấu lưu trữ (ngừng theo dõi hiệu chuẩn) đối với thiết bị | Ghi chú: Giá trị: ''N'' (Đang theo dõi - mặc định), ''Y'' (Đã lưu trữ) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."NEXT_DUE_DATE" IS 'Thời hạn hiệu chuẩn tiếp theo (sau khi điều chỉnh/gia hạn) | Ghi chú: Đơn vị: Unix Timestamp (giây) | Mặc định: 0';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."PROJECT_NAME" IS 'Tên dự án hoặc danh sách mã hàng sử dụng thiết bị đo này | Ghi chú: Giá trị: All hoặc danh sách mã dự án (V63, V64...)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_MACHINE"."MACHINE_ATTACHMENT" IS 'Danh sách đường dẫn tệp tài liệu đính kèm theo máy | Ghi chú: Lưu link hướng dẫn sử dụng, tài liệu kỹ thuật của máy';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_MACHINE" TO "MES_CORE_MKHC";

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_USER_EMAIL
-- Ý nghĩa: Quản lý danh sách địa chỉ email người dùng nhận thông báo tự động về lịch hiệu chuẩn thiết bị
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_USER_EMAIL" (
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_81736".nextval NOT NULL,
    "USER_NAME" VARCHAR2(500),
    "EMAIL" VARCHAR2(255) NOT NULL,
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "SEND_EMAIL" VARCHAR2(10) DEFAULT 'Y',
    CONSTRAINT "PK_MSM_USER_EMAIL" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_USER_EMAIL" IS 'Quản lý danh sách địa chỉ email người dùng nhận thông báo tự động về lịch hiệu chuẩn thiết bị';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."ID" IS 'Khóa chính định danh tự tăng của cấu hình email nhận thông báo | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81736".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."USER_NAME" IS 'Họ tên hoặc mã tài khoản của người dùng nhận thông báo | Ghi chú: Khóa ngoại (FK) liên kết MSM_USER_PERMISSION.USER_NAME';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."EMAIL" IS 'Địa chỉ email công ty dùng để nhận cảnh báo đến hạn hiệu chuẩn | Ghi chú: NOT NULL. Định dạng email hợp lệ (@meiko...)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."CREATE_DATE" IS 'Thời điểm đăng ký địa chỉ email vào danh sách nhận tin | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."EDIT_DATE" IS 'Thời điểm cập nhật cấu hình email gần nhất | Ghi chú: Cập nhật khi bật/tắt cờ gửi mail hoặc đổi địa chỉ | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."CREATE_DATE_UNIX" IS 'Thời điểm tạo bản ghi cấu hình email dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_USER_EMAIL"."SEND_EMAIL" IS 'Cờ bật/tắt gửi email cảnh báo tự động cho người dùng này | Ghi chú: Giá trị: ''Y'' (Cho phép gửi mail), ''N'' (Tạm ngừng gửi) | Mặc định: ''Y''';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_USER_EMAIL" TO "MES_CORE_MKHC";

-- ****************************************************************************
-- TẦNG 4.3 [MSM & MSA - NGHIỆP VỤ ĐO LƯỜNG]: LỊCH SỬ HIỆU CHUẨN MSM & ĐĂNG KÝ THIẾT BỊ MSA (PHỤ THUỘC MSM_MACHINE)
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSM_CALIB_JUDGE
-- Ý nghĩa: Quản lý lịch sử đo lường hiệu chuẩn, hồ sơ chứng nhận và kết quả phán định thiết bị đo
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSM_CALIB_JUDGE" (
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_81587".nextval NOT NULL,
    "CALIBRATION_UNIT" VARCHAR2(255),
    "CALIBRATION_DATE" NUMBER(13,0) DEFAULT 0,
    "MANAGER_ID" VARCHAR2(255),
    "CALIB_ATTACHMENT" VARCHAR2(3000),
    "CALIB_RECORD_SHEET" VARCHAR2(3000),
    "NOTE_CALIB" VARCHAR2(3000),
    "EFFECTIVE" VARCHAR2(10) DEFAULT 'Y',
    "RESCHEDULE_DATE" NUMBER(13,0) DEFAULT 0,
    "APPROVER_ID" VARCHAR2(255),
    "NOTE_JUDGE" VARCHAR2(3000),
    "JUDGE_ATTACHMENT" VARCHAR2(3000),
    "EDIT_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "IS_DRAFT" VARCHAR2(10) DEFAULT 'N',
    "NEXT_CALIBRATION_HISTORY" NUMBER(13,0) DEFAULT 0,
    "MACHINE_ID" VARCHAR2(255),
    CONSTRAINT "PK_MSM_CALIB_JUDGE" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSM_CALIB_JUDGE" IS 'Quản lý lịch sử đo lường hiệu chuẩn, hồ sơ chứng nhận và kết quả phán định thiết bị đo';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."ID" IS 'Khóa chính định danh tự tăng của bản ghi hiệu chuẩn & phán định | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81587".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."CALIBRATION_UNIT" IS 'Tên đơn vị / bộ phận thực hiện đo lường hiệu chuẩn | Ghi chú: Ví dụ: Phòng QA nội bộ, JQA, Quatest 1...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."CALIBRATION_DATE" IS 'Ngày thực hiện đo lường hiệu chuẩn thực tế | Ghi chú: Đơn vị: Unix Timestamp (giây) | Mặc định: 0';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."MANAGER_ID" IS 'Mã nhân viên của người phụ trách thực hiện hiệu chuẩn | Ghi chú: Tham chiếu mã nhân viên (V-code) người nhập kết quả đo';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."CALIB_ATTACHMENT" IS 'Đường dẫn tệp tài liệu/chứng chỉ đính kèm của lần hiệu chuẩn | Ghi chú: Chuỗi URL/JSON danh sách tệp tải lên từ API';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."CALIB_RECORD_SHEET" IS 'Đường dẫn tệp bảng ghi dữ liệu đo (Record Sheet) làm bằng chứng | Ghi chú: Chuỗi URL tệp bằng chứng kết quả hiệu chuẩn';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."NOTE_CALIB" IS 'Ghi chú chuyên môn của người thực hiện đo lường hiệu chuẩn | Ghi chú: Nhận xét chi tiết về sai số hoặc điều kiện đo';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."EFFECTIVE" IS 'Kết quả đánh giá hiệu chuẩn có đạt yêu cầu kỹ thuật hay không | Ghi chú: Giá trị: ''Y'' (Đạt / Có hiệu lực), ''N'' (Không đạt) | Mặc định: ''Y''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."RESCHEDULE_DATE" IS 'Ngày hẹn hiệu chuẩn lại (trong trường hợp cần đo lại hoặc điều chỉnh) | Ghi chú: Đơn vị: Unix Timestamp (giây) | Mặc định: 0';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."APPROVER_ID" IS 'Mã nhân viên của cấp quản lý thực hiện phán định kết quả | Ghi chú: Tham chiếu mã nhân viên (V-code) người phê duyệt';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."NOTE_JUDGE" IS 'Nhận xét và kết luận của người phán định kết quả hiệu chuẩn | Ghi chú: Ghi chú phê duyệt hoặc yêu cầu xử lý của quản lý';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."JUDGE_ATTACHMENT" IS 'Đường dẫn tệp đính kèm bổ sung của người phán định | Ghi chú: Chuỗi URL tệp đính kèm ở bước phán định';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."EDIT_DATE_UNIX" IS 'Thời điểm cập nhật bản ghi phán định dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."CREATE_DATE" IS 'Thời điểm tạo bản ghi kết quả hiệu chuẩn | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."EDIT_DATE" IS 'Thời điểm cập nhật bản ghi phán định gần nhất | Ghi chú: Cập nhật khi lưu nháp hoặc hoàn tất phán định | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."IS_DRAFT" IS 'Cờ đánh dấu bản ghi đang ở trạng thái lưu nháp hay đã gửi chính thức | Ghi chú: Giá trị: ''Y'' (Bản nháp), ''N'' (Đã gửi chính thức) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."NEXT_CALIBRATION_HISTORY" IS 'Lịch hiệu chuẩn tiếp theo được lưu cố định tại thời điểm bản ghi này | Ghi chú: Đơn vị: Unix Timestamp (giây). Lưu lịch sử độc lập với MSM_MACHINE | Mặc định: 0';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSM_CALIB_JUDGE"."MACHINE_ID" IS 'Mã định danh thiết bị đo lường được hiệu chuẩn | Ghi chú: Khóa ngoại (FK) tham chiếu MSM_MACHINE.MACHINE_ID';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSM_CALIB_JUDGE" TO "MES_CORE_MKHC";

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSA_MACHINE
-- Ý nghĩa: Quản lý danh sách thiết bị đo lường áp dụng đánh giá hệ thống đo MSA và cấu hình các chỉ tiêu đánh giá
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSA_MACHINE" (
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_81765".nextval NOT NULL,
    "MACHINE_ID" VARCHAR2(255) NOT NULL,
    "MACHINE_NAME" VARCHAR2(255),
    "DEPARTMENT_ID" VARCHAR2(255),
    "CHARACTERISTICS" VARCHAR2(3000),
    "MANAGER_ID" VARCHAR2(255),
    "MEASUREMENT_SAMPLE" VARCHAR2(255),
    "PRD_SAMPLE" VARCHAR2(255),
    "PRD_SAMPLE_METHOD" VARCHAR2(255),
    "DATA_TYPE" VARCHAR2(255) DEFAULT 'Variable',
    "BIAS" VARCHAR2(10) DEFAULT 'N',
    "LINEARITY" VARCHAR2(10) DEFAULT 'N',
    "STABILITY" VARCHAR2(10) DEFAULT 'N',
    "GAGE_RR" VARCHAR2(10) DEFAULT 'Y',
    "IS_GO" VARCHAR2(10) DEFAULT 'N',
    "OTHER" VARCHAR2(3000),
    "NEW_PRD" VARCHAR2(10) DEFAULT 'N',
    "PERIODIC" NUMBER(2,0) DEFAULT 12,
    "NOTE" VARCHAR2(3000),
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "LINK_MSM" VARCHAR2(10) DEFAULT 'Y',
    "IS_ARCHIVE" VARCHAR2(10) DEFAULT 'N',
    "YEAR" NUMBER(4,0) DEFAULT 2026,
    "IS_PERIODIC" VARCHAR2(10) DEFAULT 'Y',
    CONSTRAINT "PK_MSA_MACHINE" PRIMARY KEY ("ID"),
    CONSTRAINT "UK_MSA_MACHINE_MACHINE_ID" UNIQUE ("MACHINE_ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSA_MACHINE" IS 'Quản lý danh sách thiết bị đo lường áp dụng đánh giá hệ thống đo MSA và cấu hình các chỉ tiêu đánh giá';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."ID" IS 'Khóa chính định danh tự tăng của hồ sơ thiết bị đánh giá MSA | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81765".nextval';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."MACHINE_ID" IS 'Mã định danh thiết bị đo lường áp dụng nghiên cứu MSA | Ghi chú: Khóa ngoại (FK) tham chiếu MSM_MACHINE.MACHINE_ID';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."MACHINE_NAME" IS 'Tên thiết bị đo lường thực hiện đánh giá MSA | Ghi chú: Đồng bộ từ tên máy trong bảng MSM_MACHINE';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."DEPARTMENT_ID" IS 'Mã phòng ban / công đoạn quản lý thiết bị đo MSA | Ghi chú: Khóa ngoại (FK) tham chiếu MSM_MACHINE_DEPARTMENT.DEPARTMENT_ID';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."CHARACTERISTICS" IS 'Đặc tính chất lượng sản phẩm / thông số kỹ thuật cần đo | Ghi chú: Ví dụ: Độ dày lớp mạ đồng, đường kính lỗ khoan, trở kháng...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."MANAGER_ID" IS 'Mã nhân viên của người phụ trách thực hiện đánh giá MSA | Ghi chú: Tham chiếu mã nhân viên (V-code)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."MEASUREMENT_SAMPLE" IS 'Loại mẫu chuẩn đo lường được sử dụng trong đánh giá MSA | Ghi chú: Mô tả mẫu chuẩn dùng cho Bias / Linearity';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."PRD_SAMPLE" IS 'Mã sản phẩm / mẫu sản phẩm thực tế dùng để đo thử nghiệm | Ghi chú: Mã hàng hoặc tên mẫu thử Gage R&R';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."PRD_SAMPLE_METHOD" IS 'Phương pháp lấy mẫu sản phẩm phục vụ đánh giá MSA | Ghi chú: Quy cách chọn mẫu và số lượng mẫu đo';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."DATA_TYPE" IS 'Phân loại kiểu dữ liệu đo lường của thiết bị | Ghi chú: Giá trị: Variable (Dữ liệu định lượng), Attribute (Dữ liệu định tính) | Mặc định: ''Variable''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."BIAS" IS 'Cờ đăng ký thực hiện đánh giá độ chệch (Bias) | Ghi chú: Giá trị: ''Y'' (Có đánh giá), ''N'' (Không áp dụng) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."LINEARITY" IS 'Cờ đăng ký thực hiện đánh giá độ tuyến tính (Linearity) | Ghi chú: Giá trị: ''Y'' (Có đánh giá), ''N'' (Không áp dụng) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."STABILITY" IS 'Cờ đăng ký thực hiện đánh giá độ ổn định (Stability) | Ghi chú: Giá trị: ''Y'' (Có đánh giá), ''N'' (Không áp dụng) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."GAGE_RR" IS 'Cờ đăng ký thực hiện đánh giá độ lặp lại và tái lập (Gage R&R) | Ghi chú: Giá trị: ''Y'' (Có đánh giá), ''N'' (Không áp dụng) | Mặc định: ''Y''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."IS_GO" IS 'Cờ áp dụng phương pháp kiểm tra định tính Go / No-Go | Ghi chú: Giá trị: ''Y'' (Áp dụng cho dưỡng kiểm Go/No-Go), ''N'' (Không) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."OTHER" IS 'Nội dung yêu cầu đánh giá bổ sung khác (nếu có) | Ghi chú: Ghi chú các phương pháp đánh giá đặc thù';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."NEW_PRD" IS 'Cờ đánh dấu đánh giá MSA phát sinh do triển khai sản phẩm mới | Ghi chú: Giá trị: ''Y'' (Sản phẩm mới), ''N'' (Đánh giá định kỳ) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."PERIODIC" IS 'Chu kỳ thực hiện đánh giá lại hệ thống đo lường (MSA) | Ghi chú: Đơn vị: Tháng (thường là 12 tháng) | Mặc định: 12';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."NOTE" IS 'Ghi chú bổ sung cho cấu hình đánh giá MSA của thiết bị | Ghi chú: Văn bản tự do';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."CREATE_DATE" IS 'Thời điểm đăng ký thiết bị vào danh mục đánh giá MSA | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."EDIT_DATE" IS 'Thời điểm cập nhật cấu hình MSA của thiết bị gần nhất | Ghi chú: Cập nhật khi thay đổi chỉ tiêu hoặc chu kỳ đánh giá | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."CREATE_DATE_UNIX" IS 'Thời điểm tạo bản ghi thiết bị MSA dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."LINK_MSM" IS 'Cờ đánh dấu thiết bị được liên kết đồng bộ từ phân hệ MSM | Ghi chú: Giá trị: ''Y'' (Liên kết với MSM_MACHINE - mặc định), ''N'' (Độc lập) | Mặc định: ''Y''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."IS_ARCHIVE" IS 'Cờ đánh dấu lưu trữ / ngừng đánh giá MSA cho thiết bị này | Ghi chú: Giá trị: ''N'' (Đang áp dụng - mặc định), ''Y'' (Đã lưu trữ) | Mặc định: ''N''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."YEAR" IS 'Năm lập kế hoạch đăng ký đánh giá hệ thống đo MSA | Ghi chú: Giá trị năm gồm 4 chữ số (ví dụ: 2025, 2026) | Mặc định: 2026';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_MACHINE"."IS_PERIODIC" IS 'Cờ xác định thiết bị có áp dụng đánh giá MSA định kỳ hay không | Ghi chú: Giá trị: ''Y'' (Đánh giá định kỳ), ''N'' (Chỉ đánh giá 1 lần) | Mặc định: ''Y''';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSA_MACHINE" TO "MES_CORE_MKHC";

-- ****************************************************************************
-- TẦNG 4.4 [MSA - KẾT QUẢ PHÁN ĐỊNH]: KẾ HOẠCH NĂM & KẾT QUẢ ĐÁNH GIÁ HỆ THỐNG ĐO MSA (PHỤ THUỘC MSA_MACHINE)
-- ****************************************************************************

-- ----------------------------------------------------------------------------
-- Bảng [MSM]: MES_QMS_MKHC.MSA_JUDGE
-- Ý nghĩa: Quản lý kế hoạch, dữ liệu thực tế và kết quả phán định đánh giá hệ thống đo MSA (Gage R&R, Bias, Linearity, Stability)
-- ----------------------------------------------------------------------------
CREATE TABLE "MES_QMS_MKHC"."MSA_JUDGE" (
    "MACHINE_ID" VARCHAR2(255),
    "MACHINE_NAME" VARCHAR2(255),
    "PRD_SAMPLE" VARCHAR2(255),
    "CHARACTERISTICS" VARCHAR2(3000),
    "DATA_TYPE" VARCHAR2(255) DEFAULT 'Variable',
    "DEPARTMENT_ID" VARCHAR2(255),
    "OBJECT" VARCHAR2(255),
    "PLAN_DATE_UNIX" VARCHAR2(255),
    "RESULT_DATE_UNIX" VARCHAR2(255),
    "CONCLUSION" CLOB,
    "IS_JUDGE_OK" VARCHAR2(10) DEFAULT 'OK',
    "CREATE_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "EDIT_DATE" TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP,
    "CREATE_DATE_UNIX" NUMBER(13,0) DEFAULT (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP '1970-01-01 00:00:00 UTC')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER)),
    "GAGE_RR_ATTACHMENT" VARCHAR2(3000),
    "YEAR" NUMBER(4,0) DEFAULT 2026,
    "ID" NUMBER DEFAULT "MES_QMS_MKHC"."ISEQ$$_81794".nextval NOT NULL,
    CONSTRAINT "PK_MSA_JUDGE" PRIMARY KEY ("ID")
);

COMMENT ON TABLE "MES_QMS_MKHC"."MSA_JUDGE" IS 'Quản lý kế hoạch, dữ liệu thực tế và kết quả phán định đánh giá hệ thống đo MSA (Gage R&R, Bias, Linearity, Stability)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."MACHINE_ID" IS 'Mã định danh thiết bị đo lường được phán định kết quả MSA | Ghi chú: Khóa ngoại (FK) tham chiếu MSA_MACHINE.MACHINE_ID';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."MACHINE_NAME" IS 'Tên thiết bị đo lường thực hiện phán định MSA | Ghi chú: Đồng bộ từ bảng MSA_MACHINE';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."PRD_SAMPLE" IS 'Mẫu sản phẩm sử dụng trong đợt đánh giá MSA | Ghi chú: Mã hàng hoặc mẫu thử thực tế';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."CHARACTERISTICS" IS 'Đặc tính chất lượng / thông số đo được đánh giá trong đợt này | Ghi chú: Đồng bộ từ cấu hình MSA_MACHINE';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."DATA_TYPE" IS 'Kiểu dữ liệu đo lường áp dụng trong phán định MSA | Ghi chú: Giá trị: Variable (Định lượng) hoặc Attribute (Định tính) | Mặc định: ''Variable''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."DEPARTMENT_ID" IS 'Mã phòng ban / bộ phận thực hiện đánh giá MSA | Ghi chú: Khóa ngoại (FK) tham chiếu MSM_MACHINE_DEPARTMENT.DEPARTMENT_ID';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."OBJECT" IS 'Đối tượng / chỉ tiêu nghiên cứu MSA cụ thể của bản ghi này | Ghi chú: Ví dụ: Gage R&R (%GRR, ndc), Bias, Linearity, Stability, Kappa...';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."PLAN_DATE_UNIX" IS 'Thời điểm dự kiến thực hiện đánh giá MSA theo kế hoạch năm | Ghi chú: Lưu giá trị Unix Timestamp (giây) của ngày kế hoạch';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."RESULT_DATE_UNIX" IS 'Thời điểm hoàn thành đo và có kết quả thực tế MSA | Ghi chú: Lưu giá trị Unix Timestamp (giây) của ngày hoàn thành';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."CONCLUSION" IS 'Nội dung kết luận chi tiết và phân tích chỉ số năng lực hệ thống đo | Ghi chú: Kiểu CLOB lưu kết quả phân tích (%GRR < 10%, 10-30%, > 30%...)';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."IS_JUDGE_OK" IS 'Kết quả phán định tổng thể đợt đánh giá MSA của thiết bị | Ghi chú: Giá trị: ''OK'' (Đạt yêu cầu sử dụng), ''NG'' (Không đạt - cần cải tiến) | Mặc định: ''OK''';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."CREATE_DATE" IS 'Thời điểm tạo bản ghi kế hoạch / kết quả phán định MSA | Ghi chú: Mặc định lấy thời gian hệ thống (CURRENT_TIMESTAMP) | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."EDIT_DATE" IS 'Thời điểm cập nhật kết quả phán định MSA gần nhất | Ghi chú: Cập nhật khi đính kèm báo cáo và chốt phán định | Mặc định: CURRENT_TIMESTAMP';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."CREATE_DATE_UNIX" IS 'Thời điểm tạo bản ghi phán định MSA dạng Unix Timestamp | Ghi chú: Đơn vị: Unix Timestamp (giây), tự động tính từ SYSTIMESTAMP | Mặc định: (CAST((EXTRACT(DAY FROM (SYSTIMESTAMP - TIMESTAMP ''1970-01-01 00:00:00 UTC'')) * 86400 + EXTRACT(HOUR FROM SYSTIMESTAMP) * 3600 + EXTRACT(MINUTE FROM SYSTIMESTAMP) * 60 + EXTRACT(SECOND FROM SYSTIMESTAMP)) AS NUMBER))';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."GAGE_RR_ATTACHMENT" IS 'Đường dẫn tệp báo cáo phân tích chi tiết (Excel/PDF Gage R&R) | Ghi chú: Lưu danh sách URL tải tệp bằng chứng đánh giá MSA';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."YEAR" IS 'Năm thực hiện kế hoạch và phán định kết quả MSA | Ghi chú: Giá trị năm gồm 4 chữ số (ví dụ: 2025, 2026) | Mặc định: 2026';
COMMENT ON COLUMN "MES_QMS_MKHC"."MSA_JUDGE"."ID" IS 'Khóa chính định danh tự tăng của bản ghi phán định MSA | Ghi chú: Khóa chính (PK). NOT NULL, Oracle Sequence tự sinh | Mặc định: "MES_QMS_MKHC"."ISEQ$$_81794".nextval';

GRANT SELECT, INSERT, UPDATE, DELETE, REFERENCES ON "MES_QMS_MKHC"."MSA_JUDGE" TO "MES_CORE_MKHC";

-- ----------------------------------------------------------------------------
-- RÀNG BUỘC KHÓA NGOẠI (FOREIGN KEYS) CHO PHÂN HỆ MSM
-- (Tất cả bảng cha ở Tầng trên đã được khởi tạo trước khi gắn khóa ngoại)
-- ----------------------------------------------------------------------------
ALTER TABLE "MES_QMS_MKHC"."MSM_USER_PERMISSION" ADD CONSTRAINT "FK_MSM_PERM_CORE_USER" FOREIGN KEY ("USER_NAME") REFERENCES "MES_CORE_MKHC"."USERS" ("USER_NAME");
ALTER TABLE "MES_QMS_MKHC"."MSM_MACHINE" ADD CONSTRAINT "FK_MSM_MACHINE_DEPT" FOREIGN KEY ("DEPARTMENT_ID") REFERENCES "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT" ("DEPARTMENT_ID");
ALTER TABLE "MES_QMS_MKHC"."MSM_CALIB_JUDGE" ADD CONSTRAINT "FK_MSM_CALIB_MACHINE" FOREIGN KEY ("MACHINE_ID") REFERENCES "MES_QMS_MKHC"."MSM_MACHINE" ("MACHINE_ID");
ALTER TABLE "MES_QMS_MKHC"."MSM_USER_EMAIL" ADD CONSTRAINT "FK_MSM_EMAIL_USER" FOREIGN KEY ("USER_NAME") REFERENCES "MES_QMS_MKHC"."MSM_USER_PERMISSION" ("USER_NAME");
ALTER TABLE "MES_QMS_MKHC"."MSA_MACHINE" ADD CONSTRAINT "FK_MSA_MACHINE_DEPT" FOREIGN KEY ("DEPARTMENT_ID") REFERENCES "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT" ("DEPARTMENT_ID");
ALTER TABLE "MES_QMS_MKHC"."MSA_MACHINE" ADD CONSTRAINT "FK_MSA_MACHINE_MSM" FOREIGN KEY ("MACHINE_ID") REFERENCES "MES_QMS_MKHC"."MSM_MACHINE" ("MACHINE_ID");
ALTER TABLE "MES_QMS_MKHC"."MSA_JUDGE" ADD CONSTRAINT "FK_MSA_JUDGE_MACHINE" FOREIGN KEY ("MACHINE_ID") REFERENCES "MES_QMS_MKHC"."MSA_MACHINE" ("MACHINE_ID");
ALTER TABLE "MES_QMS_MKHC"."MSA_JUDGE" ADD CONSTRAINT "FK_MSA_JUDGE_DEPT" FOREIGN KEY ("DEPARTMENT_ID") REFERENCES "MES_QMS_MKHC"."MSM_MACHINE_DEPARTMENT" ("DEPARTMENT_ID");

-- ============================================================================
-- TẦNG CUỐI: SEED DỮ LIỆU NỀN TẢNG MẶC ĐỊNH (IDEMPOTENT MERGE)
-- Khởi tạo sẵn Nhà máy MKHC (005), Bộ phận QA/MA/IT, Quyền cơ bản và Tài khoản admin
-- để sau khi chạy 1 chạm có thể đăng nhập và phân quyền ngay lập tức.
-- ============================================================================
MERGE INTO "MES_CORE_MKHC"."FACTORY" tgt USING (SELECT '005' AS FACTORY_ID, 'Meiko Hòa Bình (MKHC)' AS FACTORY_NAME FROM DUAL) src ON (tgt.FACTORY_ID = src.FACTORY_ID) WHEN NOT MATCHED THEN INSERT (FACTORY_ID, FACTORY_NAME, NOTE) VALUES (src.FACTORY_ID, src.FACTORY_NAME, 'Nhà máy Hòa Bình');
MERGE INTO "MES_CORE_MKHC"."DIVISION_LIST" tgt USING (SELECT '001' AS DIVISION_ID, 'QA' AS DIVISION_NAME FROM DUAL) src ON (tgt.DIVISION_ID = src.DIVISION_ID) WHEN NOT MATCHED THEN INSERT (DIVISION_ID, DIVISION_NAME) VALUES (src.DIVISION_ID, src.DIVISION_NAME);
MERGE INTO "MES_CORE_MKHC"."DIVISION_LIST" tgt USING (SELECT '002' AS DIVISION_ID, 'MA' AS DIVISION_NAME FROM DUAL) src ON (tgt.DIVISION_ID = src.DIVISION_ID) WHEN NOT MATCHED THEN INSERT (DIVISION_ID, DIVISION_NAME) VALUES (src.DIVISION_ID, src.DIVISION_NAME);
MERGE INTO "MES_CORE_MKHC"."USER_LEVEL" tgt USING (SELECT '001' AS LEVEL_ID, 'Employee' AS LEVEL_NAME, 'Nhân viên' AS NOTE FROM DUAL) src ON (tgt.LEVEL_ID = src.LEVEL_ID) WHEN NOT MATCHED THEN INSERT (LEVEL_ID, LEVEL_NAME, NOTE) VALUES (src.LEVEL_ID, src.LEVEL_NAME, src.NOTE);
MERGE INTO "MES_CORE_MKHC"."USER_GROUP" tgt USING (SELECT 'MES_000001' AS GROUP_ID, 'Admin' AS GROUP_NAME, 'MES' AS SYSTEM_NAME FROM DUAL) src ON (tgt.GROUP_ID = src.GROUP_ID) WHEN NOT MATCHED THEN INSERT (GROUP_ID, GROUP_NAME, SYSTEM_NAME) VALUES (src.GROUP_ID, src.GROUP_NAME, src.SYSTEM_NAME);
MERGE INTO "MES_CORE_MKHC"."USER_PRIVILEGE" tgt USING (SELECT '001' AS PRIVILEGE_ID, 'add' AS PRIVILEGE_NAME, 'MES' AS SYSTEM_NAME FROM DUAL) src ON (tgt.PRIVILEGE_ID = src.PRIVILEGE_ID) WHEN NOT MATCHED THEN INSERT (PRIVILEGE_ID, PRIVILEGE_NAME, SYSTEM_NAME) VALUES (src.PRIVILEGE_ID, src.PRIVILEGE_NAME, src.SYSTEM_NAME);
MERGE INTO "MES_CORE_MKHC"."USER_PRIVILEGE" tgt USING (SELECT '002' AS PRIVILEGE_ID, 'edit' AS PRIVILEGE_NAME, 'MES' AS SYSTEM_NAME FROM DUAL) src ON (tgt.PRIVILEGE_ID = src.PRIVILEGE_ID) WHEN NOT MATCHED THEN INSERT (PRIVILEGE_ID, PRIVILEGE_NAME, SYSTEM_NAME) VALUES (src.PRIVILEGE_ID, src.PRIVILEGE_NAME, src.SYSTEM_NAME);
MERGE INTO "MES_CORE_MKHC"."USER_PRIVILEGE" tgt USING (SELECT '003' AS PRIVILEGE_ID, 'delete' AS PRIVILEGE_NAME, 'MES' AS SYSTEM_NAME FROM DUAL) src ON (tgt.PRIVILEGE_ID = src.PRIVILEGE_ID) WHEN NOT MATCHED THEN INSERT (PRIVILEGE_ID, PRIVILEGE_NAME, SYSTEM_NAME) VALUES (src.PRIVILEGE_ID, src.PRIVILEGE_NAME, src.SYSTEM_NAME);
MERGE INTO "MES_CORE_MKHC"."USER_PRIVILEGE" tgt USING (SELECT '004' AS PRIVILEGE_ID, 'view' AS PRIVILEGE_NAME, 'MES' AS SYSTEM_NAME FROM DUAL) src ON (tgt.PRIVILEGE_ID = src.PRIVILEGE_ID) WHEN NOT MATCHED THEN INSERT (PRIVILEGE_ID, PRIVILEGE_NAME, SYSTEM_NAME) VALUES (src.PRIVILEGE_ID, src.PRIVILEGE_NAME, src.SYSTEM_NAME);
MERGE INTO "MES_CORE_MKHC"."USERS" tgt USING (SELECT 'admin' AS USER_NAME FROM DUAL) src ON (tgt.USER_NAME = src.USER_NAME) WHEN NOT MATCHED THEN INSERT (USER_NAME, USER_PASSWORD, FACTORY_ID, FULL_NAME, DIVISION_ID, EMAIL, IS_ACTIVE, DELETED, GROUP_ID, USER_LEVEL) VALUES ('admin', '0ed9cd593b462fb6bac21abfe1eb9f80', '005', 'System Administrator', '001', 'admin@meiko-elec.com', 'Y', 'N', 'MES_000001', '001');
MERGE INTO "MES_QMS_MKHC"."MSM_USER_PERMISSION" tgt USING (SELECT 'admin' AS USER_NAME FROM DUAL) src ON (tgt.USER_NAME = src.USER_NAME) WHEN NOT MATCHED THEN INSERT (USER_NAME, HAS_PERMISSION) VALUES ('admin', 'Y');

COMMIT;
