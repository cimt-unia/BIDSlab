#  Copyright (c) 2026 by Lukas Behammer, Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause


import json
import pathlib

import pandas as pd
import pytest
from mimesis.enums import FileType

import bidslab as abk
from tests.conftest import (
    delete_files,
    make_files,
)

SYSTEMS = ["linux", "darwin", "win64"]
PATH_TYPES = ["pathlib", "str"]
FILE_TYPES = list(FileType)


class TestSession:
    def test_attr_setting(self):
        # Setup
        args = {
            "session_id": "test",
            "acq_time": "10",
            "pathology": 1,
            "hed": "some hed",
            "datatypes": {
                "anat": abk.common.specs_datatype.Datatype("some/base_path", "anat")
            },
        }

        # Test
        ses = abk.common.specs_summary.Session("some_base/path", **args)
        assert ses.root == pathlib.Path("some_base/path")
        for attr, value in args.items():
            assert getattr(ses, attr) == value

    def test_scans_setter_mapping(self):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        scan_seq = [
            {"filename": "some_file"},
            {"filename": "some_other_file"},
        ]

        # Test
        ses.scans = scan_seq
        scans = ses.scans
        assert scans[0].filename == pathlib.Path("some_file")
        assert scans[1].filename == pathlib.Path("some_other_file")

    def test_scans_setter_objects(self):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        scan_seq = [
            abk.common.specs_summary.Scan("some/base_path", "some_file"),
            abk.common.specs_summary.Scan("some/base_path", "some_other_file"),
        ]

        # Test
        ses.scans = scan_seq
        scans = ses.scans
        assert scans[0] == scan_seq[0]
        assert scans[1] == scan_seq[1]

    def test_scans_setter_other_list(self):
        # Test
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        with pytest.raises(
            TypeError, match=r"Field `Scans` must be a list of Scan objects"
        ):
            ses.scans = [0]

    def test_scans_setter_other(self):
        # Test
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        with pytest.raises(
            TypeError, match=r"Field `Scans` must be a list of Scan objects"
        ):
            ses.scans = 0

    def test_datatypes(self, tmp_root):
        # Setup
        ses = abk.common.specs_summary.Session(tmp_root / "example00", "test")
        files = [
            "example00/anat/test.json",
            "example00/motion/test.json",
            "example00/some_other/test.json",
        ]
        make_files(tmp_root, files)

        # Test
        datatypes = ses.datatypes
        assert datatypes.pop("anat", None) is not None
        assert datatypes.pop("motion", None) is not None
        assert datatypes == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_datatypes_setter_str(self):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        dat_str = [
            "anat",
            "motion",
            "some_other",
        ]

        # Test
        ses.datatypes = dat_str
        datatypes = ses.datatypes
        assert datatypes.pop("anat", None) is not None
        assert datatypes.pop("motion", None) is not None
        assert datatypes == {}

    def test_datatypes_setter_objects(self):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        dat_seq = [
            abk.common.specs_datatype.Datatype("some/base_path", "anat"),
            abk.common.specs_datatype.Datatype("some/base_path", "motion"),
        ]

        # Test
        ses.datatypes = dat_seq
        datatypes = ses.datatypes
        assert datatypes.pop("anat", None) == dat_seq[0]
        assert datatypes.pop("motion", None) == dat_seq[1]
        assert datatypes == {}

    def test_datatypes_setter_dict(self):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        dat_dict = {
            "anat": abk.common.specs_datatype.Datatype("some/base_path", "anat"),
            "motion": abk.common.specs_datatype.Datatype("some/base_path", "motion"),
        }

        # Test
        ses.datatypes = dat_dict
        datatypes = ses.datatypes
        assert datatypes == dat_dict

    def test_datatypes_setter_other_list(self):
        # Test
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        with pytest.raises(
            TypeError, match=r"Field `Datatypes` must be a list of Datatype objects"
        ):
            ses.datatypes = [0]

    def test_datatypes_setter_other(self):
        # Test
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        with pytest.raises(
            TypeError, match=r"Field `Datatypes` must be a list of Datatype objects"
        ):
            ses.datatypes = 0

    # TODO assertions for the file content
    def test_write(self, tmp_root, monkeypatch):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        dat_dict = {
            "anat": abk.common.specs_datatype.Datatype("some/base_path", "anat"),
            "motion": abk.common.specs_datatype.Datatype("some/base_path", "motion"),
        }
        scan_seq = [
            abk.common.specs_summary.Scan(
                "some/base_path",
                "some_file",
                columns=[abk.common.specs_misc.Column("test", description="something")],
            ),
            abk.common.specs_summary.Scan(
                "some/base_path",
                "some_other_file",
                columns=[abk.common.specs_misc.Column("test", description="something")],
            ),
        ]

        def mock_write_datatype(self, output_path):
            return None

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "write",
            mock_write_datatype,
        )

        ses.scans = scan_seq
        ses.datatypes = dat_dict

        # Test
        ses.write(tmp_root / "output_example")
        assert (tmp_root / "output_example_scans.tsv").exists()
        assert (tmp_root / "output_example_scans.json").exists()
        # assert (tmp_root / "output_example/anat").exists()
        # assert (tmp_root / "output_example/motion").exists()

        # Teardown
        expected_files = ["output_example_scans.tsv", "output_example_scans.json"]
        delete_files(tmp_root, expected_files)


class TestParticipant:
    def test_attr_setting(self):
        # Setup
        args = {
            "participant_id": "test",
            "species": "homo sapiens",
            "age": 100,
            "sex": "some sex",
            "handedness": "r",
            "sessions": {
                "ses-0": abk.common.specs_summary.Session("some/base_path", "0")
            },
        }

        # Test
        part = abk.common.specs_summary.Participant("some_base/path", **args)
        assert part.root == pathlib.Path("some_base/path")
        for attr, value in args.items():
            assert getattr(part, attr) == value

    def test_phenotype_setter_mapping(self):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        pht_seq = [
            {"name": "test"},
            {"name": "test2"},
        ]

        # Test
        part.phenotype = pht_seq
        phenotype = part.phenotype
        assert phenotype[0].name == "test"
        assert phenotype[1].name == "test2"

    def test_phenotype_setter_objects(self):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        pht_seq = [
            abk.common.specs_phenotype.MeasurementTool("test"),
            abk.common.specs_phenotype.MeasurementTool("test2"),
        ]

        # Test
        part.phenotype = pht_seq
        phenotype = part.phenotype
        assert phenotype[0] == pht_seq[0]
        assert phenotype[1] == pht_seq[1]

    def test_phenotype_setter_other_list(self):
        # Test
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        with pytest.raises(
            TypeError,
            match=r"Field `Phenotype` must be a list of "
            r"MeasurementTool objects or None",
        ):
            part.phenotype = [0]

    def test_phenotype_setter_other(self):
        # Test
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        with pytest.raises(
            TypeError,
            match=r"Field `Phenotype` must be a list of "
            r"MeasurementTool objects or None",
        ):
            part.phenotype = 0

    def test_sessions(self, tmp_root):
        # Setup
        part = abk.common.specs_summary.Participant(tmp_root, "sub-test")

        # Test
        sessions = part.sessions
        assert sessions.pop("ses-00", None) is not None
        assert sessions == {}

    def test_sessions_setter_mapping(self):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        ses_seq = [
            {"session_id": "test"},
            {"session_id": "test2"},
        ]

        # Test
        part.sessions = ses_seq
        sessions = part.sessions
        assert sessions.pop("test", None) is not None
        assert sessions.pop("test2", None) is not None
        assert sessions == {}

    def test_sessions_setter_objects(self):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        ses_seq = [
            abk.common.specs_summary.Session("some_base/path", "test"),
            abk.common.specs_summary.Session("some_base/path", "test2"),
        ]

        # Test
        part.sessions = ses_seq
        sessions = part.sessions
        assert sessions["test"] == ses_seq[0]
        assert sessions["test2"] == ses_seq[1]

    def test_sessions_setter_dict(self):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        ses_dict = {
            "ses-test": abk.common.specs_summary.Session("some_base/path", "test"),
            "ses-test2": abk.common.specs_summary.Session("some_base/path", "test2"),
        }

        # Test
        part.sessions = ses_dict
        sessions = part.sessions
        assert sessions == ses_dict

    def test_sessions_setter_other_list(self):
        # Test
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        with pytest.raises(
            TypeError, match=r"Field `Sessions` must be a list of Session objects"
        ):
            part.sessions = [0]

    def test_sessions_setter_other(self):
        # Test
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        with pytest.raises(
            TypeError, match=r"Field `Sessions` must be a list of Session objects"
        ):
            part.sessions = 0

    def test_list_sessions(self):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        ses_seq = [
            abk.common.specs_summary.Session("some_base/path", "test"),
            abk.common.specs_summary.Session("some_base/path", "test2"),
        ]
        part.sessions = ses_seq

        # Test
        sessions = part.list_sessions()
        assert sessions["SessionID"].tolist() == ["test", "test2"]

    # TODO write test
    # TODO assertions for the file content
    def test_write(self, tmp_root, monkeypatch):
        # Setup
        part = abk.common.specs_summary.Participant("some_base/path", "test")
        ses_seq = [
            abk.common.specs_summary.Session("some_base/path", "test"),
            abk.common.specs_summary.Session("some_base/path", "test2"),
        ]
        part.sessions = ses_seq

        def mock_write_session(self, output_path):
            return None

        monkeypatch.setattr(
            abk.common.specs_summary.Session,
            "write",
            mock_write_session,
        )
        make_files(tmp_root, ["output_example/test.json"])

        # Test
        part.write(tmp_root / "output_example")
        assert (tmp_root / "output_example/test_sessions.tsv").exists()

        # Teardown
        expected_files = [
            "output_example/test_sessions.tsv",
            "output_example/test.json",
        ]
        delete_files(tmp_root, expected_files)


class TestGetSessionsFromFiles:
    def test_no_tsv(self, tmp_root):
        # Setup
        part = abk.common.specs_summary.Participant(tmp_root / "example02", "sub-test")

        files = [
            "example02/ses-0/test01.nii",
            "example02/ses-1/test01.nii",
            "example02/ses-test/test01.nii",
            "example02/ses-ex01/test01.nii",
        ]
        make_files(tmp_root, files)

        # Test
        abk.common.specs_summary.get_sessions_from_files(part, None)
        sessions = part.sessions
        assert sessions.pop("ses-0", None) is not None
        assert sessions.pop("ses-1", None) is not None
        assert sessions.pop("ses-test", None) is not None
        assert sessions.pop("ses-ex01", None) is not None
        assert sessions == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_tsv(self, tmp_root):
        # Setup
        part = abk.common.specs_summary.Participant(tmp_root / "example03", "test")
        path = tmp_root / "sessions.tsv"

        expected_data = pd.DataFrame(
            [["ses-2"], ["ses-3"], ["ses-tests"], ["ses-ex02"]], columns=["session_id"]
        )
        expected_data.to_csv(
            path,
            sep="\t",
            index=False,
        )

        # Test
        sessions = abk.common.specs_summary.get_sessions_from_files(part, path)
        assert sessions.pop("ses-2", None) is not None
        assert sessions.pop("ses-3", None) is not None
        assert sessions.pop("ses-tests", None) is not None
        assert sessions.pop("ses-ex02", None) is not None
        assert sessions == {}

        # Teardown
        delete_files(tmp_root, [path])

    def test_no_session_id(self, tmp_root):
        # Setup
        part = abk.common.specs_summary.Participant(tmp_root / "example03", "test")
        path = tmp_root / "sessions_no_id.tsv"

        expected_data = pd.DataFrame(
            [["ses-2"], ["ses-3"], ["ses-tests"], ["ses-ex02"]],
            columns=["session_name"],
        )
        expected_data.to_csv(
            path,
            sep="\t",
            index=False,
        )

        # Test
        with pytest.raises(
            abk.utils.exceptions.FieldMissingError,
            match=r"Field `session_id` is required as column in sessions.tsv",
        ):
            abk.common.specs_summary.get_sessions_from_files(part, path)

        # Teardown
        delete_files(tmp_root, [path])


# TODO write tests
class TestGetScansFromFiles:
    def test_get_scans_no_tsv(self, tmp_root, monkeypatch):
        # Setup
        def mock_get_top_level_entities(self):
            return ["ses-0"]

        monkeypatch.setattr(
            abk.common.specs_summary.Session,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        ses = abk.common.specs_summary.Session("some_base/path", "test")

        files = ["test/test2/test.tsv"]
        make_files(tmp_root, files)

        # Test
        scans = abk.common.specs_summary.get_scans_from_files(
            ses, [tmp_root / "test/test2", tmp_root / "test"]
        )
        assert scans == []

        # Teardown
        delete_files(tmp_root, files)

    def test_get_scans_no_json(self, tmp_root, monkeypatch):
        # Setup
        def mock_get_top_level_entities(self):
            return ["ses-0"]

        monkeypatch.setattr(
            abk.common.specs_summary.Session,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        ses = abk.common.specs_summary.Session("some_base/path", "test")

        files = ["test/test2/test.tsv", "test/test2/scans.tsv"]
        make_files(tmp_root, files)

        path = tmp_root / "test/test2/scans.tsv"

        expected_data = pd.DataFrame(
            [["test.tsv"], ["something.tsv"]],
            columns=["filename"],
        )
        expected_data.to_csv(
            path,
            sep="\t",
        )

        # Test
        scans = abk.common.specs_summary.get_scans_from_files(
            ses, [tmp_root / "test/test2", tmp_root / "test"]
        )
        assert scans[0].filename == "test.tsv" or "something.tsv"
        assert scans[1].filename == "test.tsv" or "something.tsv"

        # Teardown
        delete_files(tmp_root, files)

    def test_get_scans(self, tmp_root, monkeypatch):
        # Setup
        def mock_get_top_level_entities(self):
            return ["ses-0"]

        monkeypatch.setattr(
            abk.common.specs_summary.Session,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        ses = abk.common.specs_summary.Session("some_base/path", "test")

        files = [
            "test/test2/test.tsv",
            "test/test2/scans.tsv",
            "test/test2/scans.json",
        ]
        make_files(tmp_root, files)

        path = tmp_root / "test/test2/scans.tsv"

        expected_data = pd.DataFrame(
            [["test.tsv"], ["something.tsv"]],
            columns=["filename"],
        )
        expected_data.to_csv(
            path,
            sep="\t",
            index=False,
        )

        args = {
            "acq_time": {
                "description": "Acquisition time of the scan",
                "units": "ISO 8601 datetime",
            }
        }
        with (tmp_root / "test/test2/scans.json").open("w", encoding="utf-8") as f:
            json.dump(
                args,
                f,
                indent=4,
                ensure_ascii=False,
            )

        # Test
        scans = abk.common.specs_summary.get_scans_from_files(
            ses, [tmp_root / "test/test2", tmp_root / "test"]
        )
        assert scans[0].filename.as_posix() in ("test.tsv", "something.tsv")
        assert scans[1].filename.as_posix() in ("test.tsv", "something.tsv")
        assert scans[0].columns[0].column_name == "acq_time"

        # Teardown
        delete_files(tmp_root, files)


class TestGetScansFromExportedFiles:
    def test_exported_files(self, tmp_root):
        # Setup
        ses = abk.common.specs_summary.Session("some_base/path", "test")
        ses.datatypes = ["anat", "motion", "eeg"]

        files = [
            "example01/anat/run-0_test01.nii",
            "example01/anat/run-0_test02.nii.gz",
            "example01/anat/run-0_test01.json",
            "example01/motion/run-0_test01_motion.tsv",
            "example01/motion/run-0_test02_motion.tsv.gz",
            "example01/motion/run-0_test01_motion.json",
            "example01/eeg/run-0_test01.edf",
            "example01/eeg/run-0_test02.bdf",
            "example01/eeg/run-0_test01.json",
        ]
        make_files(tmp_root, files)

        expected_output = {
            "anat/run-0_test01.nii",
            "anat/run-0_test02.nii.gz",
            "motion/run-0_test01_motion.tsv",
            "eeg/run-0_test01.edf",
            "eeg/run-0_test02.bdf",
        }

        # Test
        abk.common.specs_summary.get_scans_from_exported_files(
            ses, tmp_root / "example01"
        )
        scans = ses.scans
        assert all(scan.filename.as_posix() in expected_output for scan in scans)

        # Teardown
        delete_files(tmp_root, files)
