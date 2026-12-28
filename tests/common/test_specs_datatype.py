#  Copyright (c) 2026 by Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import json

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


@pytest.fixture
def generate_task_json(tmp_root):
    def _generate(
        filename="task-taskname_datatype.json",
        **overrides,
    ):
        data = {
            "TaskName": "taskname",
            "TaskDescription": "some description",
            "Instructions": "some instruction",
        }

        data.update(overrides)

        output_path = tmp_root / filename
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=4,
                ensure_ascii=False,
            )

        return output_path

    return _generate


class TestDatatype:
    def test_ble_from_files_tasks(self, tmp_root, monkeypatch, generate_task_json):
        # Setup
        files = [
            "test/sub-0/motion/sub-0_task-someTask_motion.json",
            "test/sub-0/motion/sub-0_task-rest_motion.json",
            "test/sub-0/motion/sub-1_task-other_motion.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/motion/sub-0_task-someTask_motion.json",
            TaskName="someTask",
        )
        generate_task_json(
            filename="test/sub-0/motion/sub-0_task-rest_motion.json",
            TaskName="rest",
        )
        generate_task_json(
            filename="test/sub-0/motion/sub-1_task-other_motion.json",
            TaskName="other",
        )

        def mock_get_top_level_entities(self):
            return ["sub-0"]

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/motion", "motion"
        )

        # Test
        tasks = datatype.bottom_level_entities
        assert tasks.pop("task-someTask", None) is not None
        assert tasks.pop("task-rest", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_ble_from_files_optional(self, tmp_root, monkeypatch, generate_task_json):
        # Setup
        files = [
            "test/sub-0/anat/sub-0_task-someTask_T1w.json",
            "test/sub-0/anat/sub-0_task-rest_T1w.json",
            "test/sub-0/anat/sub-1_task-other_T1w.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/anat/sub-0_task-someTask_T1w.json",
            TaskName="someTask",
        )
        generate_task_json(
            filename="test/sub-0/anat/sub-0_task-rest_T1w.json",
            TaskName="rest",
        )
        generate_task_json(
            filename="test/sub-0/anat/sub-1_task-other_T1w.json",
            TaskName="other",
        )

        def mock_get_top_level_entities(self):
            return ["sub-0"]

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/anat", "anat"
        )

        # Test
        tasks = datatype.bottom_level_entities
        assert tasks.pop("task-someTask", None) is not None
        assert tasks.pop("task-rest", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_ble_setter_tasks(self):
        # Setup
        arg = [
            abk.common.specs_task.Task("some/path", "task0"),
            abk.common.specs_task.Task("some/path", "task1"),
        ]
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")
        datatype.bottom_level_entities = arg

        # Test
        tasks = datatype.bottom_level_entities
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

    def test_ble_setter_other_list(self):
        # Setup
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")

        # Test
        with pytest.raises(
            TypeError,
            match="Field `BottomLevelEntities` must be a list of Entity objects",
        ):
            datatype.bottom_level_entities = [0, 1]

    def test_ble_setter_other(self):
        # Setup
        datatype = abk.common.specs_datatype.Datatype("some_base/path", "motion")

        # Test
        with pytest.raises(
            TypeError,
            match="Field `BottomLevelEntities` must be a list of Entity objects",
        ):
            datatype.bottom_level_entities = 0


class TestCreateTasks:
    def test_create_tasks_eeg(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = [
            "test/sub-0/eeg/sub-0_task-task0_eeg.json",
            "test/sub-0/eeg/sub-0_task-task1_eeg.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/eeg/sub-0_task-task0_eeg.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="test/sub-0/eeg/sub-0_task-task1_eeg.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/eeg", "eeg"
        )

        # Test
        tasks = abk.common.specs_datatype.create_tasks(
            datatype, {"task-task0", "task-task1"}
        )
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_ieeg(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = [
            "test/sub-0/ieeg/sub-0_task-task0_ieeg.json",
            "test/sub-0/ieeg/sub-0_task-task1_ieeg.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/ieeg/sub-0_task-task0_ieeg.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="test/sub-0/ieeg/sub-0_task-task1_ieeg.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/ieeg", "ieeg"
        )

        # Test
        tasks = abk.common.specs_datatype.create_tasks(
            datatype, {"task-task0", "task-task1"}
        )
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_emg(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = [
            "test/sub-0/emg/sub-0_task-task0_emg.json",
            "test/sub-0/emg/sub-0_task-task1_emg.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/emg/sub-0_task-task0_emg.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="test/sub-0/emg/sub-0_task-task1_emg.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/emg", "emg"
        )

        # Test
        tasks = abk.common.specs_datatype.create_tasks(
            datatype, {"task-task0", "task-task1"}
        )
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_motion(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = [
            "test/sub-0/motion/sub-0_task-task0_motion.json",
            "test/sub-0/motion/sub-0_task-task1_motion.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/motion/sub-0_task-task0_motion.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="test/sub-0/motion/sub-0_task-task1_motion.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/motion", "motion"
        )

        # Test
        tasks = abk.common.specs_datatype.create_tasks(
            datatype, {"task-task0", "task-task1"}
        )
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)

    def test_create_tasks_func(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = [
            "test/sub-0/func/sub-0_task-task0_bold.json",
            "test/sub-0/func/sub-0_task-task1_bold.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/func/sub-0_task-task0_bold.json",
            TaskName="task0",
        )
        generate_task_json(
            filename="test/sub-0/func/sub-0_task-task1_bold.json",
            TaskName="task1",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/func", "func"
        )

        # Test
        tasks = abk.common.specs_datatype.create_tasks(
            datatype, {"task-task0", "task-task1"}
        )
        assert tasks.pop("task-task0", None) is not None
        assert tasks.pop("task-task1", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)


class TestCreateOptionalTasks:
    def test_task_anat_no_task(self, tmp_root):
        # Setup
        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/anat", "anat"
        )

        # Test
        tasks = abk.common.specs_datatype.create_optional_tasks(
            datatype, {"task-0": True}
        )
        assert tasks.pop("task-0", None) is not None
        assert tasks == {}

    def test_task_anat_task_no_file(self, tmp_root, monkeypatch):
        # Setup
        files = [
            "test/sub-0/anat/sub-0_task-1_bold.json",
            "test/sub-0/anat/sub-0_task-2_bold.json",
        ]

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/anat", "anat"
        )

        # Test
        with pytest.raises(FileNotFoundError):
            abk.common.specs_datatype.create_optional_tasks(
                datatype, {"task-1": False, "task-2": False}
            )

        # Teardown
        delete_files(tmp_root, files)

    def test_task_anat_task(self, tmp_root, generate_task_json, monkeypatch):
        # Setup
        files = [
            "test/sub-0/anat/sub-0_task-1_R2map.json",
            "test/sub-0/anat/sub-0_task-2_R2starmap.json",
        ]
        make_files(tmp_root, files)
        generate_task_json(
            filename="test/sub-0/anat/sub-0_task-1_R2map.json",
            TaskName="1",
        )
        generate_task_json(
            filename="test/sub-0/anat/sub-0_task-2_R2starmap.json",
            TaskName="2",
        )

        def mock_get_top_level_entities(self):
            return []

        monkeypatch.setattr(
            abk.common.specs_datatype.Datatype,
            "get_top_level_entities",
            mock_get_top_level_entities,
        )

        datatype = abk.common.specs_datatype.Datatype(
            tmp_root / "test/sub-0/anat", "anat"
        )

        # Test
        tasks = abk.common.specs_datatype.create_optional_tasks(
            datatype, {"task-1": False, "task-2": False}
        )
        assert tasks.pop("task-1", None) is not None
        assert tasks.pop("task-2", None) is not None
        assert tasks == {}

        # Teardown
        delete_files(tmp_root, files)
