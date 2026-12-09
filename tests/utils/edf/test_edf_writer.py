#  Copyright (c) 2026 by Lukas Behammer
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import datetime as dt

import pytest

from bidslab.utils.edf import (
    write_edf_data,
)

START = dt.datetime(2025, 1, 2, 3, 4, 5)
FORMATS = ["edf", "edf+", "bdf", "bdf+"]


@pytest.mark.filterwarnings("ignore::bidslab.utils.exceptions.DataClippedWarning")
@pytest.mark.parametrize("edf_file", FORMATS, indirect=True)
def test_header_and_data(tmp_path, edf_file):
    path_expected, header_expected, signals_expected, annotations_expected, fmt = (
        edf_file
    )
    startdate = header_expected["startdate"]
    starttime = header_expected["starttime"]
    start = dt.datetime.combine(startdate, starttime)
    path = write_edf_data(
        tmp_path / "x.dat",
        signals_expected,
        patient=header_expected["patient"],
        recording=header_expected["recording"],
        record_duration=header_expected["duration"],
        annotations=annotations_expected,
        file_format=fmt,
        start=start,
    )

    content_expected = path_expected.read_bytes()
    content = path.read_bytes()

    assert content == content_expected
