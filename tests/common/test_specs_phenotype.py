#  Copyright (c) 2026 by Lukas Behammer, Tobias Noak
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import pytest
from mimesis.enums import FileType

import bidslab as abk

SYSTEMS = ["linux", "darwin", "win64"]
PATH_TYPES = ["pathlib", "str"]
FILE_TYPES = list(FileType)


class TestPhenotypeColumn:
    def test_phenotype_column_derivative_none(self):
        # Setup
        column = abk.common.specs_phenotype.PhenotypeColumn(name="someName")

        # Test
        assert column.derivative is None

    def test_phenotype_column_derivative_str_true(self):
        # Setup
        column = abk.common.specs_phenotype.PhenotypeColumn(
            name="someName", derivative="true"
        )

        # Test
        assert column.derivative is True

    def test_phenotype_column_derivative_str_false(self):
        # Setup
        column = abk.common.specs_phenotype.PhenotypeColumn(
            name="someName", derivative="false"
        )

        # Test
        assert column.derivative is False

    def test_phenotype_column_derivative_str_other(self):
        # Setup
        derivative = "someOtherValue"
        # Test
        with pytest.raises(
            ValueError,
            match="PhenotypeColumn 'derivative' field must be of type bool or None, "
            f"got {type(derivative)}",
        ):
            abk.common.specs_phenotype.PhenotypeColumn(
                name="someName", derivative=derivative
            )


class TestMeasurementTool:
    def test_measurement_tool_attribute_setting(self):
        # Setup
        args = {
            "description": "someDescription",
            "columns": [
                abk.common.specs_phenotype.PhenotypeColumn(
                    name="someName", derivative=True
                )
            ],
        }
        tool = abk.common.specs_phenotype.MeasurementTool("someName", **args)

        # Test
        assert tool.name == "someName"
        assert tool.description == args["description"]
        assert tool.columns == args["columns"]
