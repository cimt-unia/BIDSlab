"""Reader and writer for EDF, EDF+, BDF and BDF+ signal files."""

#  Copyright (c) 2026 by Lukas Behammer
#  University of Augsburg
#  Department of Computer Science
#  Chair of Informatics for Medical Technology
#
#  SPDX-License-Identifier: BSD-3-Clause

import datetime as dt
import math
import os
import pathlib
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from itertools import pairwise
from typing import Any, Literal
from warnings import warn

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from bidslab.settings import get_settings_value
from bidslab.utils.exceptions import AnnotationSignalMissingWarning, DataClippedWarning

__all__ = [
    "EdfAnnotation",
    "EdfPatient",
    "EdfRecording",
    "EdfSignal",
    "read_edf_data",
    "write_edf_data",
    "write_edf_frame",
    "write_recording_data",
]

FileFormat = Literal["edf", "edf+", "bdf", "bdf+"]

_DC4 = b"\x14"
_NUL = b"\x00"
_MONTHS = (
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
)
_MAX_SIGNALS = 9999
_MAX_RECORDS = 99_999_999
_FORBIDDEN_TEXT_CHARS = ("\x00", "\x14", "\x15")
_UNKNOWN_DATE_HEADER = ("01.01.85", "00.00.00")
_DIGITAL_RANGES = {
    "edf": (-32768, 32767),
    "bdf": (-8388608, 8388607),
}


@dataclass(frozen=True)
class EdfSignal:
    """
    Describe one ordinary (non-annotation) signal of an EDF or BDF file.

    The dataclass bundles the samples of a single channel with the metadata that
    is stored in the signal-specific part of the file header. Unset optional
    values are derived by :py:func:`write_edf_data`.

    Attributes
    ----------
    label : str
        Channel label, at most 16 printable ASCII characters. EDF+ and BDF+
        recommend the form ``"<type> <sensor position>"``, e.g. ``"EEG Fpz-Cz"``.
    data : array_like
        One-dimensional samples of the channel. Physical values by default, or
        integer digital values if ``digital=True`` is passed to the writer.
    sample_frequency : float
        Sampling frequency in Hz. The product with the data record duration must
        be a positive integer.
    physical_dimension : str, optional
        Physical unit, at most 8 characters (e.g. ``"uV"``). Default is empty.
    physical_min : float, optional
        Physical value mapped to ``digital_min``. Derived from the data if None.
    physical_max : float, optional
        Physical value mapped to ``digital_max``. Derived from the data if None.
    digital_min : int, optional
        Smallest digital value. Defaults to the minimum of the file format.
    digital_max : int, optional
        Largest digital value. Defaults to the maximum of the file format.
    transducer : str, optional
        Transducer description, at most 80 characters. Default is empty.
    prefilter : str, optional
        Prefiltering description, at most 80 characters (e.g.
        ``"HP:0.1Hz LP:75Hz"``). Default is empty.

    See Also
    --------
    :py:func:`~bidslab.utils.edf.write_edf_data`
        Write signals to an EDF/BDF file.
    :py:class:`~bidslab.utils.edf.EdfAnnotation`
        Annotation stored in EDF+/BDF+ files.

    Notes
    -----
    Samples are quantised linearly: ``physical_min`` maps to ``digital_min`` and
    ``physical_max`` to ``digital_max``. Because header fields are limited to eight
    characters, the written limits may be rounded; the quantisation always uses the
    values that are actually stored.

    Examples
    --------
    >>> import numpy as np
    >>> sig = EdfSignal("EMG R ID1", np.zeros(500), 500.0, "mV")
    >>> sig.label
    'EMG R ID1'
    """

    label: str
    data: ArrayLike
    sample_frequency: float | int
    physical_dimension: str = ""
    physical_min: float | int | None = None
    physical_max: float | int | None = None
    digital_min: int | None = None
    digital_max: int | None = None
    transducer: str = ""
    prefilter: str = ""


@dataclass(frozen=True)
class EdfAnnotation:
    """
    Describe a time-stamped annotation of an EDF+ or BDF+ file.

    Attributes
    ----------
    onset : float
        Onset in seconds relative to the start of the recording. May be negative.
    descriptions : str or sequence of str
        One or more non-empty annotation texts sharing the same onset and duration.
    duration : float, optional
        Duration in seconds. Must be non-negative. Default is None (unspecified).

    See Also
    --------
    :py:func:`~bidslab.utils.edf.write_edf_data`
        Write annotations to an EDF+/BDF+ file.

    Notes
    -----
    Annotations are stored as time-stamped annotation lists (TALs). The texts must
    not contain the NUL, DC4 or NAK control characters, which delimit TAL fields.

    Examples
    --------
    >>> ann = EdfAnnotation(12.5, "Lights off", duration=2.0)
    >>> ann.onset
    12.5
    """

    onset: float | int | Decimal
    descriptions: str | Sequence[str]
    duration: float | int | Decimal | None = None


@dataclass(frozen=True)
class EdfPatient:
    """
    Describe the patient identification subfields of an EDF+ or BDF+ file.

    Attributes
    ----------
    code : str, optional
        Local patient code. Spaces are replaced by underscores. Unknown if None.
    sex : {"M", "F"}, optional
        Sex of the patient. Unknown if None.
    birthdate : datetime.date, optional
        Date of birth. Unknown if None.
    name : str, optional
        Patient name. Spaces are replaced by underscores. Unknown if None.
    additional : sequence of str, optional
        Further free subfields appended to the field.

    See Also
    --------
    :py:class:`~bidslab.utils.edf.EdfRecording`
        Recording identification subfields.

    Examples
    --------
    >>> EdfPatient(code="sub-01", sex="F").to_field()
    'sub-01 F X X'
    """

    code: str | None = None
    sex: Literal["M", "F"] | None = None
    birthdate: dt.date | None = None
    name: str | None = None
    additional: Sequence[str] | None = field(default_factory=tuple)

    def to_field(self) -> str:
        """
        Return the header field in EDF+ format.

        Returns
        -------
        str
            The string ``"code sex birthdate name"`` with ``"X"`` for unknowns.

        Raises
        ------
        ValueError
            If ``sex`` is neither ``"M"`` nor ``"F"``.
        """
        if self.sex not in (None, "M", "F"):
            raise ValueError(f"Patient sex must be 'M', 'F' or None, got {self.sex!r}.")
        birthdate = "X" if self.birthdate is None else _format_edf_date(self.birthdate)
        parts = [
            _subfield(self.code),
            self.sex or "X",
            birthdate,
            _subfield(self.name),
        ]
        if self.additional:
            additional_fields = [_subfield(item) for item in self.additional]
            parts += additional_fields
        return " ".join(parts)


@dataclass(frozen=True)
class EdfRecording:
    """
    Describe the recording identification subfields of an EDF+ or BDF+ file.

    The start date subfield is derived from the ``start`` argument of
    :py:func:`write_edf_data`.

    Attributes
    ----------
    admin_code : str, optional
        Hospital administration code of the investigation. Unknown if None.
    technician : str, optional
        Code or name of the responsible technician. Unknown if None.
    equipment : str, optional
        Code or name of the used equipment. Unknown if None.
    additional : sequence of str, optional
        Further free subfields appended to the field.

    See Also
    --------
    :py:class:`~bidslab.utils.edf.EdfPatient`
        Patient identification subfields.

    Examples
    --------
    >>> import datetime as dt
    >>> rec = EdfRecording(technician="LB", equipment="Keypoint")
    >>> rec.to_field(dt.date(2024, 3, 5))
    'Startdate 05-MAR-2024 X LB Keypoint'
    """

    admin_code: str | None = None
    technician: str | None = None
    equipment: str | None = None
    additional: Sequence[str] | None = field(default_factory=tuple)

    def to_field(self, date: dt.date | None) -> str:
        """
        Return the header field in EDF+ format.

        Parameters
        ----------
        date : datetime.date or None
            Start date of the recording or None if unknown.

        Returns
        -------
        str
            The string ``"Startdate dd-MMM-yyyy admin technician equipment"``.
        """
        start = "X" if date is None else _format_edf_date(date)
        parts = [
            "Startdate",
            start,
            _subfield(self.admin_code),
            _subfield(self.technician),
            _subfield(self.equipment),
        ]
        if self.additional:
            additional_fields = [_subfield(item) for item in self.additional]
            parts += additional_fields
        return " ".join(parts)


def _subfield(value: str | None) -> str:
    """
    Convert an identification subfield to its EDF+ representation.

    Parameters
    ----------
    value : str or None
        Raw subfield value.

    Returns
    -------
    str
        ``"X"`` for missing values, otherwise the value with spaces replaced by
        underscores.
    """
    if value is None or value == "":
        return "X"
    return value.replace(" ", "_")


def _format_edf_date(date: dt.date) -> str:
    """
    Format a date as ``dd-MMM-yyyy`` with an English upper-case month.

    Parameters
    ----------
    date : datetime.date
        The date to format.

    Returns
    -------
    str
        The formatted date, independent of the current locale.
    """
    return f"{date.day:02d}-{_MONTHS[date.month - 1]}-{date.year:04d}"


def _ascii_field(value: str, width: int, name: str, *, pad: bool = True) -> bytes:
    """
    Encode a header text field as fixed-width printable ASCII.

    Parameters
    ----------
    value : str
        The text to encode.
    width : int
        Width of the field in bytes.
    name : str
        Field name used in error messages.
    pad : bool, optional
        Whether to pad the field with spaces up to ``width``. Default is True.

    Returns
    -------
    bytes
        The encoded field.

    Raises
    ------
    ValueError
        If the value is too long or contains non-printable or non-ASCII characters.
    """
    if len(value) > width:
        raise ValueError(f"{name} {value!r} exceeds the maximum of {width} characters.")
    if not all(32 <= ord(char) <= 126 for char in value):
        raise ValueError(f"{name} {value!r} must only contain printable ASCII.")
    return value.ljust(width).encode("ascii") if pad else value.encode("ascii")


def _fit_number(value: float, rounding: str = ROUND_HALF_EVEN, width: int = 8) -> str:
    """
    Format a number so that it fits into a fixed-width header field.

    Parameters
    ----------
    value : float
        The number to format.
    rounding : str, optional
        Decimal rounding mode used when digits must be dropped. Default is
        round-half-even.
    width : int, optional
        Maximum number of characters. Default is 8.

    Returns
    -------
    str
        The shortest-loss representation with at most ``width`` characters.

    Raises
    ------
    ValueError
        If the value is not finite or cannot be represented in ``width``
        characters.
    """
    if not math.isfinite(value):
        raise ValueError(f"Header value must be finite, got {value!r}.")
    number = Decimal(repr(float(value)))
    if number == 0:
        return "0"
    for precision in range(17, 0, -1):
        exponent = number.adjusted() - (precision - 1)
        rounded = number.quantize(Decimal(1).scaleb(exponent), rounding=rounding)
        rounded = rounded.normalize()
        for text in (format(rounded, "f"), format(rounded, "E").replace("E+", "E")):
            if len(text) <= width:
                return text
    raise ValueError(f"Value {value!r} cannot be stored in {width} characters.")


def _format_decimal(value: Decimal) -> str:
    """
    Format a decimal in plain notation without trailing zeros.

    Parameters
    ----------
    value : decimal.Decimal
        The value to format.

    Returns
    -------
    str
        Plain representation of the decimal.
    """
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _to_decimal(value: float | Decimal, name: str) -> Decimal:
    """
    Convert a number to :py:class:`decimal.Decimal` via its shortest repr.

    Parameters
    ----------
    value : float or decimal.Decimal
        The number to convert.
    name : str
        Name used in error messages.

    Returns
    -------
    decimal.Decimal
        The converted number.

    Raises
    ------
    ValueError
        If the value is not a finite number.
    """
    try:
        result = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name} must be a number, got {value!r}.") from err
    if not result.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def _header_start(
    start: dt.datetime | None, *, plus: bool
) -> tuple[str, str, dt.date | None]:
    """
    Compute the start date and time header fields.

    Parameters
    ----------
    start : datetime.datetime or None
        Start of the recording. None marks the start as unknown.
    plus : bool
        Whether the file format is EDF+ or BDF+.

    Returns
    -------
    tuple of (str, str, dt.date or None)
        Header start date (``dd.mm.yy``), header start time (``hh.mm.ss``) and the
        full date for the recording identification (None if unknown).

    Raises
    ------
    ValueError
        If the year cannot be encoded in a plain EDF/BDF header.
    """
    if start is None:
        return (*_UNKNOWN_DATE_HEADER, None)
    year = start.year
    if 1985 <= year <= 2084:
        date = f"{start.day:02d}.{start.month:02d}.{year % 100:02d}"
    elif plus:
        date = _UNKNOWN_DATE_HEADER[0]
    else:
        raise ValueError(
            f"Year {year} cannot be stored in EDF/BDF; use 1985-2084 or an EDF+/BDF+ "
            f"format."
        )
    time = f"{start.hour:02d}.{start.minute:02d}.{start.second:02d}"
    return date, time, start.date()


def _validate_identification(
    value: str, kind: Literal["patient", "recording"], date: dt.date | None
) -> None:
    """
    Check that a free-form identification string follows the EDF+ structure.

    Parameters
    ----------
    value : str
        The identification string.
    kind : {"patient", "recording"}
        Which field is validated.
    date : datetime.date or None
        Start date of the recording, which must match the recording field.

    Raises
    ------
    ValueError
        If the structure or the start date does not conform to EDF+.
    """
    tokens = value.split(" ")
    if kind == "patient":
        if len(tokens) < 4 or tokens[1] not in ("M", "F", "X") or "" in tokens:
            raise ValueError(
                "EDF+/BDF+ patient identification must be "
                f"'code sex birthdate name', got {value!r}."
            )
        return
    if len(tokens) < 5 or tokens[0] != "Startdate" or "" in tokens:
        raise ValueError(
            "EDF+/BDF+ recording identification must be "
            f"'Startdate dd-MMM-yyyy admin technician equipment', got {value!r}."
        )
    expected = "X" if date is None else _format_edf_date(date)
    if tokens[1] != expected:
        raise ValueError(
            f"Recording start date {tokens[1]!r} does not match the start {expected!r}."
        )


def _identification_fields(
    patient: str | EdfPatient | None,
    recording: str | EdfRecording | None,
    date: dt.date | None,
    *,
    plus: bool,
) -> tuple[bytes, bytes]:
    """
    Build the 80-byte patient and recording identification fields.

    Parameters
    ----------
    patient : str or EdfPatient or None
        Patient identification.
    recording : str or EdfRecording or None
        Recording identification.
    date : datetime.date or None
        Start date of the recording.
    plus : bool
        Whether the file format is EDF+ or BDF+.

    Returns
    -------
    tuple of (bytes, bytes)
        The encoded patient and recording fields.
    """
    if isinstance(patient, EdfPatient):
        patient_text = patient.to_field()
    elif patient is None:
        patient_text = EdfPatient().to_field() if plus else ""
    else:
        patient_text = patient
        if plus:
            _validate_identification(patient_text, "patient", date)

    if isinstance(recording, EdfRecording):
        recording_text = recording.to_field(date)
    elif recording is None:
        recording_text = EdfRecording().to_field(date) if plus else ""
    else:
        recording_text = recording
        if plus:
            _validate_identification(recording_text, "recording", date)

    return (
        _ascii_field(patient_text, 80, "Patient identification"),
        _ascii_field(recording_text, 80, "Recording identification"),
    )


@dataclass
class _PreparedSignal:
    """Hold the digitised samples and stored header values of a signal."""

    label: str
    transducer: str
    dimension: str
    prefilter: str
    physical_min: str
    physical_max: str
    digital_min: int
    digital_max: int
    samples_per_record: int
    digital: np.ndarray


def _samples_per_record(sample_frequency: float, duration: Decimal, name: str) -> int:
    """
    Compute the number of samples of a signal in one data record.

    Parameters
    ----------
    sample_frequency : float
        Sampling frequency in Hz.
    duration : decimal.Decimal
        Data record duration in seconds.
    name : str
        Signal name used in error messages.

    Returns
    -------
    int
        Samples per data record.

    Raises
    ------
    ValueError
        If the frequency is invalid or does not yield an integer sample count.
    """
    try:
        frequency = Decimal(repr(float(sample_frequency)))
    except (TypeError, ValueError) as err:
        raise ValueError(f"{name}: sample_frequency must be a number.") from err
    if not frequency.is_finite() or frequency <= 0:
        raise ValueError(f"{name}: sample_frequency must be positive.")
    exact = frequency * duration
    samples = int(exact.to_integral_value())
    if samples < 1 or abs(exact - samples) > Decimal("1e-9"):
        raise ValueError(
            f"{name}: sample_frequency {sample_frequency} Hz and data record "
            f"duration {duration} s do not yield an integer number of samples."
        )
    return samples


def _physical_limits(
    signal: EdfSignal,
    data: np.ndarray,
    digital_range: tuple[int, int],
    digital: bool,
) -> tuple[str, str]:
    """
    Determine the physical limits as stored in the header.

    Parameters
    ----------
    signal : EdfSignal
        The signal description.
    data : numpy.ndarray
        The signal samples.
    digital_range : tuple of (int, int)
        Digital minimum and maximum.
    digital : bool
        Whether ``data`` contains digital values.

    Returns
    -------
    tuple of (str, str)
        Physical minimum and maximum as 8-character-compatible strings. Missing
        limits are derived from the data and rounded outwards.
    """
    low, high = (
        (float(digital_range[0]), float(digital_range[1]))
        if digital
        else (float(data.min()), float(data.max()))
        if data.size
        else (0.0, 0.0)
    )
    if low == high:
        low, high = low - 1.0, high + 1.0

    if signal.physical_min is not None and signal.physical_max is not None:
        if signal.physical_min >= signal.physical_max:
            warn(
                f"Signal {signal.label!r}: physical_min >= physical_max, "
                "the values will be swapped.",
            )

    phys_min = (
        _fit_number(low, ROUND_FLOOR)
        if signal.physical_min is None
        else _fit_number(signal.physical_min)
    )
    phys_max = (
        _fit_number(high, ROUND_CEILING)
        if signal.physical_max is None
        else _fit_number(signal.physical_max)
    )
    return phys_min, phys_max


def _prepare_signal(
    signal: EdfSignal,
    index: int,
    *,
    duration: Decimal,
    format_family: Literal["edf", "bdf"],
    digital: bool,
) -> _PreparedSignal:
    """
    Validate a signal and compute its samples per record.

    Parameters
    ----------
    signal : EdfSignal
        The signal description.
    index : int
        Position of the signal, used in error messages.
    duration : decimal.Decimal
        Data record duration in seconds.
    format_family : {"edf", "bdf"}
        Sample width family.
    digital : bool
        Whether ``signal.data`` already contains digital values.

    Returns
    -------
    _PreparedSignal
        The prepared signal with placeholder digital samples.

    Raises
    ------
    ValueError
        If any signal property is invalid.
    """
    name = f"Signal {index} ({signal.label!r})"
    data = np.asarray(signal.data)
    if data.ndim != 1:
        raise ValueError(f"{name}: data must be one-dimensional.")
    if data.size and not np.issubdtype(data.dtype, np.number):
        raise ValueError(f"{name}: data must be numeric.")
    if np.iscomplexobj(data):
        raise ValueError(f"{name}: complex data is not supported.")
    data = data.astype(np.float64) if not digital else data
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{name}: data must not contain NaN or infinite values.")

    if signal.label.strip() == "":
        raise ValueError(f"{name}: label must not be empty.")
    if signal.label.strip() in ("EDF Annotations", "BDF Annotations"):
        raise ValueError(f"{name}: label is reserved for annotation signals.")

    spr = _samples_per_record(signal.sample_frequency, duration, name)

    low, high = _DIGITAL_RANGES[format_family]
    dig_min = low if signal.digital_min is None else int(signal.digital_min)
    dig_max = high if signal.digital_max is None else int(signal.digital_max)
    if not (low <= dig_min < dig_max <= high):
        raise ValueError(
            f"{name}: digital range [{dig_min}, {dig_max}] must satisfy "
            f"{low} <= digital_min < digital_max <= {high}."
        )

    phys_min, phys_max = _physical_limits(signal, data, (dig_min, dig_max), digital)
    if Decimal(phys_min) == Decimal(phys_max):
        raise ValueError(f"{name}: physical_min and physical_max must differ.")

    return _PreparedSignal(
        label=signal.label,
        transducer=signal.transducer,
        dimension=signal.physical_dimension,
        prefilter=signal.prefilter,
        physical_min=phys_min,
        physical_max=phys_max,
        digital_min=dig_min,
        digital_max=dig_max,
        samples_per_record=spr,
        digital=data,
    )


def _digitise(prepared: _PreparedSignal, index: int, *, digital: bool) -> np.ndarray:
    """
    Convert samples to integer digital values.

    Parameters
    ----------
    prepared : _PreparedSignal
        The prepared signal holding the raw samples.
    index : int
        Position of the signal, used in warnings and errors.
    digital : bool
        Whether the raw samples already are digital values.

    Returns
    -------
    numpy.ndarray
        Digital samples as ``int32``.

    Raises
    ------
    ValueError
        If digital samples are not integral or lie outside the digital range.

    Warns
    -----
    DataClippedWarning
        If physical samples exceed the physical range and are clipped.
    """
    raw = prepared.digital
    dmin, dmax = prepared.digital_min, prepared.digital_max
    name = f"Signal {index} ({prepared.label!r})"
    if digital:
        if raw.size and not np.array_equal(raw, np.rint(raw)):
            raise ValueError(f"{name}: digital data must contain integer values.")
        if raw.size and (raw.min() < dmin or raw.max() > dmax):
            raise ValueError(
                f"{name}: digital data exceeds the range [{dmin}, {dmax}]."
            )
        return raw.astype(np.int32)

    pmin, pmax = float(prepared.physical_min), float(prepared.physical_max)
    scaled = dmin + (raw - pmin) * ((dmax - dmin) / (pmax - pmin))
    rounded = np.rint(scaled)
    if rounded.size and (rounded.min() < dmin or rounded.max() > dmax):
        warn(
            f"{name}: samples exceed the physical range [{prepared.physical_min}, "
            f"{prepared.physical_max}] and were clipped.",
            DataClippedWarning,
        )
    return np.clip(rounded, dmin, dmax).astype(np.int32)


def _encode_samples(values: np.ndarray, sample_bytes: int) -> np.ndarray:
    """
    Encode digital values as little-endian two's complement bytes.

    Parameters
    ----------
    values : numpy.ndarray
        Two-dimensional ``int32`` array of shape ``(n_records, samples)``.
    sample_bytes : int
        Width of a sample in bytes (2 for EDF, 3 for BDF).

    Returns
    -------
    numpy.ndarray
        ``uint8`` array of shape ``(n_records, samples * sample_bytes)``.
    """
    raw = np.ascontiguousarray(values.astype("<i4")).view(np.uint8)
    raw = raw.reshape(*values.shape, 4)[..., :sample_bytes]
    return raw.reshape(values.shape[0], -1)


def _normalise_annotations(
    annotations: Sequence[Sequence[EdfAnnotation | tuple]] | None,
) -> list[list[tuple[Decimal, Decimal | None, list[str]]]]:
    """
    Validate annotations and convert them to numeric form.

    Parameters
    ----------
    annotations : sequence of sequence of EdfAnnotation or tuple, optional
        Annotations or ``(onset, duration, descriptions)`` tuples per data record.

    Returns
    -------
    nested list of tuple
        Triples of onset, duration (or None) and list of descriptions per data record.

    Raises
    ------
    ValueError
        If an annotation is malformed.
    """
    annotations_per_record = []
    for record in annotations if annotations else []:
        result = []
        for item in record or ():
            if isinstance(item, EdfAnnotation):
                ann = item
            else:
                onset_value, duration_value, texts_value = item
                ann = EdfAnnotation(onset_value, texts_value, duration_value)
            onset = _to_decimal(ann.onset, "Annotation onset")
            duration = None
            if ann.duration is not None:
                duration = _to_decimal(ann.duration, "Annotation duration")
                if duration < 0:
                    raise ValueError("Annotation duration must be non-negative.")
            texts = (
                [ann.descriptions]
                if isinstance(ann.descriptions, str)
                else list(ann.descriptions)
            )
            if not texts or any(t == "" for t in texts):
                raise ValueError("Annotations need at least one non-empty description.")
            for text in texts:
                if any(char in text for char in _FORBIDDEN_TEXT_CHARS):
                    raise ValueError(
                        f"Annotation text {text!r} contains a reserved "
                        f"control character."
                    )
            result.append((onset, duration, texts))
        annotations_per_record.append(result)
    return annotations_per_record


def _encode_tal(onset: Decimal, duration: Decimal | None, texts: list[str]) -> bytes:
    """
    Encode a time-stamped annotation list.

    Parameters
    ----------
    onset : decimal.Decimal
        Onset in seconds.
    duration : decimal.Decimal or None
        Duration in seconds or None.
    texts : list of str
        Annotation texts. A single empty string yields a time-keeping TAL.

    Returns
    -------
    bytes
        The encoded TAL including the terminating NUL byte.
    """
    onset_text = _format_decimal(onset)
    sign = "-" if onset_text.startswith("-") else "+"
    text = sign + onset_text.lstrip("-")
    if duration is not None:
        text += "\x15" + _format_decimal(duration)
    body = "".join("\x14" + t for t in texts) + "\x14"
    return text.encode("utf-8") + body.encode("utf-8") + _NUL


def _pack_annotation_signals(
    records: list[list[bytes]], unit: int
) -> tuple[int, np.ndarray]:
    """
    Pack annotation signals into a single array.

    Parameters
    ----------
    records : list of list of bytes
        Encoded TALs per data record; the first TAL is the time-keeping TAL.
    unit : int
        Sample width in bytes; the capacity is a multiple of it.

    Returns
    -------
    tuple of (int, numpy.ndarray)
        Capacity in bytes and a ``uint8`` array of shape
        ``(n_records, capacity)``.
    """
    longest = max(sum(len(tal) for tal in tals) for tals in records)
    capacity = longest // unit
    if max(sum(len(tal) for tal in tals) for tals in records) % unit != 0:
        capacity += 1
    capacity = int(capacity * unit)

    out = np.zeros((len(records), capacity), dtype=np.uint8)
    for row, tals in enumerate(records):
        start = 0
        for tal in tals:
            content = tal
            out[row, start : start + len(content)] = np.frombuffer(
                bytes(content), dtype=np.uint8
            )
            start += len(content)
    return capacity, out


def _resolve_format(file_format: str) -> tuple[bool, Literal["edf", "bdf"]]:
    """
    Parse the requested file format.

    Parameters
    ----------
    file_format : str
        One of ``"edf"``, ``"edf+"``, ``"bdf"`` or ``"bdf+"`` (case-insensitive).

    Returns
    -------
    tuple of (bool, {"edf", "bdf"})
        Whether the format is a "plus" format and its sample width family.

    Raises
    ------
    ValueError
        If the format is not supported.
    """
    fmt = str(file_format).lower()
    if fmt not in ("edf", "edf+", "bdf", "bdf+"):
        raise ValueError(
            f"file_format must be 'edf', 'edf+', 'bdf' or 'bdf+', got {file_format!r}."
        )
    return fmt.endswith("+"), "bdf" if fmt.startswith("bdf") else "edf"


def _check_record_onsets(
    record_onsets: Sequence[float] | None, duration: Decimal
) -> list[Decimal] | None:
    """
    Validate the onsets of the data records of a discontinuous recording.

    Parameters
    ----------
    record_onsets : sequence of float or None
        Onsets in seconds or None for a contiguous recording.
    duration : decimal.Decimal
        Data record duration in seconds.

    Returns
    -------
    list of decimal.Decimal or None
        The converted onsets or None.

    Raises
    ------
    ValueError
        If onsets are negative, unordered or overlapping.
    """
    if record_onsets is None:
        return None
    onsets = [_to_decimal(o, "record onset") for o in record_onsets]
    if any(later < earlier + duration for earlier, later in pairwise(onsets)):
        raise ValueError(
            "record_onsets must be increasing and records must not overlap."
        )
    if onsets and onsets[0] < 0:
        raise ValueError("record_onsets must not be negative.")
    return onsets


def _count_records(
    prepared: list[_PreparedSignal],
    onsets: list[Decimal] | None,
    annotations: list[list[tuple[Decimal, Decimal | None, list[str]]]],
) -> int:
    """
    Determine the number of data records.

    Parameters
    ----------
    prepared : list of _PreparedSignal
        The prepared ordinary signals.
    onsets : list of decimal.Decimal or None
        Data record onsets of a discontinuous recording.
    annotations : nested list of tuple
        Normalised annotations.

    Returns
    -------
    int
        Number of data records.

    Raises
    ------
    ValueError
        If the count is outside the format limits or inconsistent with ``onsets``.
    """
    if prepared:
        n_records = max(p.digital.size // p.samples_per_record for p in prepared)
    elif onsets is not None:
        n_records = len(onsets)
    elif annotations:
        n_records = len(annotations)
    else:
        n_records = 1
    if n_records < 1:
        raise ValueError("The signals contain no samples.")
    if n_records > _MAX_RECORDS:
        raise ValueError(f"A file can hold at most {_MAX_RECORDS} data records.")
    if onsets is not None and len(onsets) != n_records:
        raise ValueError(
            f"record_onsets has {len(onsets)} entries but the data spans "
            f"{n_records} data records."
        )
    return n_records


def _sample_columns(
    prepared: list[_PreparedSignal],
    n_records: int,
    sample_bytes: int,
    *,
    digital: bool,
) -> list[np.ndarray]:
    """
    Digitise, pad and encode the samples of all ordinary signals.

    Parameters
    ----------
    prepared : list of _PreparedSignal
        The prepared ordinary signals.
    n_records : int
        Number of data records.
    sample_bytes : int
        Width of a sample in bytes.
    digital : bool
        Whether the samples already are digital values.

    Returns
    -------
    list of numpy.ndarray
        One ``uint8`` array of shape ``(n_records, bytes_per_record)`` per signal.
    """
    columns = []
    for i, prep in enumerate(prepared):
        digits = _digitise(prep, i, digital=digital)
        total = n_records * prep.samples_per_record
        if digits.size < total:
            pmin, pmax = float(prep.physical_min), float(prep.physical_max)
            zero = prep.digital_min - pmin * (
                (prep.digital_max - prep.digital_min) / (pmax - pmin)
            )
            pad_value = int(np.clip(round(zero), prep.digital_min, prep.digital_max))
            digits = np.concatenate(
                [digits, np.full(total - digits.size, pad_value, dtype=np.int32)]
            )
        columns.append(
            _encode_samples(
                digits.reshape(n_records, prep.samples_per_record), sample_bytes
            )
        )
    return columns


def _annotation_columns(
    record_starts: list[Decimal],
    annotations: list[list[tuple[Decimal, Decimal | None, list[str]]]],
    sample_bytes: int,
) -> tuple[int, np.ndarray]:
    """
    Build the annotation signal bytes of all data records.

    Parameters
    ----------
    record_starts : list of decimal.Decimal
        Onset of every data record, written as time-keeping TAL.
    annotations : nested list of tuple
        Normalised annotations, placed in the record corresponding to their nested
        list's index.
    sample_bytes : int
        Width of a sample in bytes.

    Returns
    -------
    tuple of (int, numpy.ndarray)
        Capacity in bytes and the encoded bytes.
    """
    per_record: list[list[bytes]] = [
        [_encode_tal(t, None, [""])] for t in record_starts
    ]
    for index, record in enumerate(annotations):
        record = sorted(record, key=lambda ann: ann[0])
        for onset, dur, texts in record:
            per_record[index].append(_encode_tal(onset, dur, texts))
    return _pack_annotation_signals(per_record, sample_bytes)


def _build_header(
    prepared: list[_PreparedSignal],
    *,
    family: Literal["edf", "bdf"],
    reserved: str,
    n_annotation_signals: int,
    annotation_samples: int,
    n_records: int,
    duration_text: str,
    start: tuple[str, str],
    identification: tuple[bytes, bytes],
) -> bytes:
    """
    Assemble the complete file header.

    Parameters
    ----------
    prepared : list of _PreparedSignal
        The prepared ordinary signals.
    family : {"edf", "bdf"}
        Sample width family.
    reserved : str
        Content of the reserved field, e.g. ``"EDF+C"`` or an empty string.
    n_annotation_signals : int
        Number of annotation signals.
    annotation_samples : int
        Samples per data record of each annotation signal.
    n_records : int
        Number of data records.
    duration_text : str
        Data record duration as stored in the header.
    start : tuple of (str, str)
        Header start date and time.
    identification : tuple of (bytes, bytes)
        Encoded patient and recording identification fields.

    Returns
    -------
    bytes
        The header of ``256 * (1 + number of signals)`` bytes.
    """
    low, high = _DIGITAL_RANGES[family]
    n_total = len(prepared) + n_annotation_signals
    header_bytes = 256 * (1 + n_total)
    header = bytearray()
    header += b"\xffBIOSEMI" if family == "bdf" else b"0".ljust(8)
    header += identification[0] + identification[1]
    header += _ascii_field(start[0], 8, "Start date")
    header += _ascii_field(start[1], 8, "Start time")
    header += _ascii_field(str(header_bytes), 8, "Header size")
    header += _ascii_field(reserved, 44, "Reserved")
    header += _ascii_field(str(n_records), 8, "Number of data records")
    header += _ascii_field(duration_text, 8, "Data record duration")
    header += _ascii_field(str(n_total), 4, "Number of signals")

    ann_label = f"{family.upper()} Annotations"
    rows = (
        ("Label", 16, [p.label for p in prepared], ann_label),
        ("Transducer type", 80, [p.transducer for p in prepared], ""),
        ("Physical dimension", 8, [p.dimension for p in prepared], ""),
        ("Physical minimum", 8, [p.physical_min for p in prepared], "-1"),
        ("Physical maximum", 8, [p.physical_max for p in prepared], "1"),
        ("Digital minimum", 8, [str(p.digital_min) for p in prepared], str(low)),
        ("Digital maximum", 8, [str(p.digital_max) for p in prepared], str(high)),
        ("Prefiltering", 80, [p.prefilter for p in prepared], ""),
        (
            "Samples per record",
            8,
            [str(p.samples_per_record) for p in prepared],
            str(annotation_samples),
        ),
        ("Reserved", 32, [""] * len(prepared), ""),
    )
    for name, width, values, annotation_value in rows:
        for value in [*values, *[annotation_value] * n_annotation_signals]:
            header += _ascii_field(value, width, name)
    if len(header) != header_bytes:
        raise ValueError("Internal error: inconsistent header size.")
    return bytes(header)


def write_edf_data(
    path: os.PathLike | str,
    signals: Sequence[EdfSignal],
    *,
    file_format: FileFormat = "edf+",
    start: dt.datetime | None = None,
    record_duration: float = 1.0,
    annotations: Sequence[Sequence[EdfAnnotation | tuple]] | None = None,
    record_onsets: Sequence[float] | None = None,
    patient: str | EdfPatient | None = None,
    recording: str | EdfRecording | None = None,
    digital: bool = False,
) -> pathlib.Path:
    """
    Write signals to an EDF, EDF+, BDF or BDF+ file.

    The function implements the complete file layout of the European Data Format
    (16-bit samples) and its BioSemi variant (24-bit samples), including the "plus"
    extensions with annotations, contiguous (``C``) and discontinuous (``D``)
    recordings, and signals with different sampling frequencies.

    Parameters
    ----------
    path : os.PathLike or str
        Destination file. An existing file is overwritten.
    signals : sequence of EdfSignal
        Ordinary signals of the file. May be empty for EDF+/BDF+ files that only
        contain annotations.
    file_format : {"edf+", "edf", "bdf+", "bdf"}, optional
        Target format. Default is ``"edf+"``.
    start : datetime.datetime, optional
        Start of the recording. Fractional seconds are stored in the first data
        record onset of EDF+/BDF+ files and are truncated otherwise. The start is
        unknown if None.
    record_duration : float, optional
        Duration of a data record in seconds. Default is 1.0. Every sampling
        frequency multiplied by this duration must be an integer.
    annotations : sequence of sequence of EdfAnnotation or tuple, optional
        Annotations as :py:class:`EdfAnnotation` or ``(onset, duration,
        descriptions)`` tuples. One sequence per data record. Only valid for EDF+/BDF+.
    record_onsets : sequence of float, optional
        Onset in seconds of every data record. If given, the file is written as
        discontinuous (``EDF+D``/``BDF+D``); otherwise as contiguous
        (``EDF+C``/``BDF+C``). Only valid for EDF+/BDF+.
    patient : str or EdfPatient, optional
        Patient identification. Free text for EDF/BDF; EDF+/BDF+ require the
        structure ``"code sex birthdate name"``, which :py:class:`EdfPatient`
        produces.
    recording : str or EdfRecording, optional
        Recording identification. Free text for EDF/BDF; EDF+/BDF+ require the
        structure ``"Startdate dd-MMM-yyyy admin technician equipment"``, which
        :py:class:`EdfRecording` produces.
    digital : bool, optional
        Whether the signal data already are integer digital values that are written
        without scaling. Default is False.

    Returns
    -------
    pathlib.Path
        The path of the written file.

    Raises
    ------
    ValueError
        If the format or any argument is invalid, header values do not fit their
        fields, data contains NaN or infinite values, or the file would exceed the
        format limits.
    OSError
        If the file cannot be written.

    Warns
    -----
    DataClippedWarning
        If samples exceed the physical range of a signal and are clipped.

    See Also
    --------
    :py:func:`~bidslab.utils.helpers.load_edf_data`
        Load signals from an EDF/BDF file.
    :py:class:`~bidslab.utils.edf.EdfSignal`
        Signal description.
    :py:class:`~bidslab.utils.edf.EdfAnnotation`
        Annotation description.

    Notes
    -----
    All times (annotation onsets, ``record_onsets``) are relative to ``start``
    including its fractional seconds. EDF+/BDF+ headers only store whole seconds, so
    the fraction is added to the stored onsets and reading software removes it again.

    Signals of different length are padded to a whole number of data records using
    the digital value closest to physical zero. In contiguous files the data
    record onsets are ``k * record_duration`` plus the fractional start offset; the
    time-keeping annotation required by EDF+/BDF+ is written automatically as the
    first annotation of the annotation signal in each data record. The relevant data
    record for User annotations is derived from the first dimension of ``annotations``.

    Digital values are linearly derived from the physical values using the stored
    (and possibly rounded) physical and digital limits. If the physical limits are
    omitted they are taken from the data and rounded outwards to fit the 8-character
    header field. The recommended maximum data record size of 61440 bytes (EDF) is
    not enforced.

    Examples
    --------
    >>> import datetime as dt
    >>> import numpy as np
    >>> sig = EdfSignal("EMG R ID1", np.sin(np.linspace(0, 6, 1000)), 500.0, "mV")
    >>> out = write_edf_data(
    ...     "recording.edf",
    ...     [sig],
    ...     start=dt.datetime(2025, 1, 2, 3, 4, 5),
    ...     annotations=[[EdfAnnotation(0.5, "Stimulus", duration=0.1)]],
    ... )  # doctest: +SKIP
    >>> out.suffix  # doctest: +SKIP
    '.edf'
    """
    plus, family = _resolve_format(file_format)
    sample_bytes = 3 if family == "bdf" else 2
    if not plus and (annotations or record_onsets):
        raise ValueError("Annotations and record_onsets require an EDF+/BDF+ format.")
    if plus and (annotations is None and record_onsets is None):
        warn(
            "EDF+/BDF+ files need at least one annotation signal. "
            "Onsets will be generated automatically.",
            AnnotationSignalMissingWarning,
        )
    signals = list(signals)
    if not plus and not signals:
        raise ValueError("At least one signal is required.")
    n_ann = 1 if plus else 0
    if len(signals) + n_ann > _MAX_SIGNALS:
        raise ValueError(f"A file can hold at most {_MAX_SIGNALS} signals.")

    duration = _to_decimal(record_duration, "record_duration")
    if duration <= 0:
        raise ValueError("record_duration must be positive.")
    duration_text = _fit_number(float(duration))
    if Decimal(duration_text) != duration:
        raise ValueError(
            f"record_duration {record_duration} does not fit in 8 characters."
        )

    prepared = [
        _prepare_signal(
            sig, i, duration=duration, format_family=family, digital=digital
        )
        for i, sig in enumerate(signals)
    ]
    parsed_annotations = _normalise_annotations(annotations)
    start_date, start_time, full_date = _header_start(start, plus=plus)
    offset = Decimal(0)
    if plus and start is not None:
        offset = Decimal(start.microsecond) / Decimal(10**6)

    onsets = _check_record_onsets(record_onsets, duration)
    n_records = _count_records(prepared, onsets, parsed_annotations)

    columns = _sample_columns(prepared, n_records, sample_bytes, digital=digital)
    annotation_capacity = 0
    if plus:
        record_starts = [
            offset + (onsets[i] if onsets is not None else i * duration)
            for i in range(n_records)
        ]
        parsed_annotations = [
            [(onset + offset, dur, texts) for onset, dur, texts in record]
            for record in parsed_annotations
        ]
        annotation_capacity, ann_bytes = _annotation_columns(
            record_starts, parsed_annotations, sample_bytes
        )
        columns.append(ann_bytes)

    patient_field, recording_field = _identification_fields(
        patient, recording, full_date, plus=plus
    )
    header = _build_header(
        prepared,
        family=family,
        reserved=f"{family.upper()}+{'D' if onsets is not None else 'C'}"
        if plus
        else "",
        n_annotation_signals=n_ann,
        annotation_samples=annotation_capacity // sample_bytes,
        n_records=n_records,
        duration_text=duration_text,
        start=(start_date, start_time),
        identification=(patient_field, recording_field),
    )

    body = np.concatenate(columns, axis=1) if columns else np.empty((n_records, 0))
    destination = pathlib.Path(path)
    with destination.open("wb") as handle:
        handle.write(header)
        handle.write(np.ascontiguousarray(body, dtype=np.uint8).tobytes())
    return destination


def _parse_record_onset(content: bytes) -> float:
    """
    Extract the onset of a data record from its first annotation signal.

    Parameters
    ----------
    content : bytes
        Raw bytes of the first annotation signal of one data record.

    Returns
    -------
    float
        Onset in seconds of the time-keeping annotation.

    Raises
    ------
    ValueError
        If the record does not start with a valid time-keeping annotation.
    """
    head = content.split(_DC4, 1)[0].split(b"\x15", 1)[0]
    try:
        return float(head.decode("ascii"))
    except ValueError as err:
        raise ValueError("Data record lacks a time-keeping annotation.") from err


def _decode_tal(tal: bytes) -> tuple[Decimal, list[str], Decimal | None]:
    """
    Decode a time-stamped annotation list.

    Parameters
    ----------
    tal : bytes
        The encoded TAL excluding the terminating NUL byte.

    Returns
    -------
    onset : decimal.Decimal
        Onset in seconds.
    duration : decimal.Decimal or None
        Duration in seconds or None.
    texts : list of str
        Annotation texts. A single empty string yields a time-keeping TAL.
    """
    parts = tal.split(_DC4)
    time = parts[0].split(b"\x15", 1)

    texts = []
    for part in parts[1:]:
        try:
            body = part.decode("utf-8")
            if body:
                texts.append(body)
        except UnicodeDecodeError as err:
            raise ValueError("TAL is not valid UTF-8.") from err

    time_text = [t.decode("ascii") for t in time]
    if time_text[0][0] not in ("+", "-"):
        raise ValueError("TAL must start with '+' or '-' for the onset.")
    onset = _to_decimal(float(time_text[0]), "Annotation onset")
    duration = (
        _to_decimal(float(time_text[1]), "Annotation duration")
        if len(time_text) > 1
        else None
    )
    return onset, texts, duration


def _parse_annotations(content: np.ndarray) -> list[list[EdfAnnotation]]:
    """
    Decode the raw bytes of the annotation signals into structured annotations.

    Parameters
    ----------
    content : numpy.ndarray
        ``uint8`` array of shape ``(n_records, samples * sample_bytes)``.

    Returns
    -------
    list of list of EdfAnnotation
        Annotations per data record. Each annotation is represented as an
        EdfAnnotation object.
    """
    per_record: list[list[EdfAnnotation]] = []
    for record in content:
        record = record.tobytes().strip(b"\x00")
        tals = record.split(_NUL)
        annotations = []
        for tal in tals:
            onset, descriptions, duration = _decode_tal(tal)
            annot = EdfAnnotation(onset, descriptions, duration)
            if annot.descriptions:
                annotations.append(annot)
        per_record.append(annotations)
    return per_record


def _to_physical(
    raw: np.ndarray,
    samples: int,
    sample_bytes: int,
    digital: tuple[int, int],
    physical: tuple[float, float],
    label: str,
) -> np.ndarray:
    """
    Decode the raw bytes of one signal into physical values.

    Parameters
    ----------
    raw : numpy.ndarray
        ``uint8`` array of shape ``(n_records, samples * sample_bytes)``.
    samples : int
        Samples per data record.
    sample_bytes : int
        Width of a sample in bytes (2 or 3).
    digital : tuple of (int, int)
        Digital minimum and maximum.
    physical : tuple of (float, float)
        Physical minimum and maximum.
    label : str
        Signal label used in error messages.

    Returns
    -------
    numpy.ndarray
        Physical values of shape ``(n_records, samples)``.

    Raises
    ------
    ValueError
        If the digital range is empty.
    """
    if digital[0] == digital[1]:
        raise ValueError(f"Signal {label!r} has an empty digital range.")
    chunk = raw.reshape(raw.shape[0], samples, sample_bytes).astype(np.int32)
    value = chunk[..., 0] | (chunk[..., 1] << 8)
    if sample_bytes == 3:
        value |= chunk[..., 2] << 16
        value = np.where(value >= 1 << 23, value - (1 << 24), value)
    else:
        value = np.where(value >= 1 << 15, value - (1 << 16), value)
    scale = (physical[1] - physical[0]) / (digital[1] - digital[0])
    return physical[0] + (value - digital[0]) * scale


def _format_identification(text: str) -> EdfPatient | EdfRecording:
    """
    Convert a free-text identification field to a structured object.

    Parameters
    ----------
    text : str
        Free text of the patient or recording identification field.

    Returns
    -------
    EdfPatient or EdfRecording
        Structured representation of the identification field.
    """

    def _parse_fields(text: list[str]) -> tuple[str, str, str, str, list[str]]:
        """
        Split the text into a fixed number of fields plus a remainder.

        Parameters
        ----------
        text : list[str]
            The text split into words.

        Returns
        -------
        tuple[str, str, str, str, list[str | None]]
            The extracted fields, with the last field containing the remainder
            of the text.
        """
        n_fields = 4
        text_out = ["X" for _ in range(n_fields)]
        for i in range(n_fields):
            try:
                text_out[i] = text[i]
            except IndexError:
                continue
        if len(text) > n_fields:
            extra_fields = text[n_fields:]
        else:
            extra_fields = []
        return text_out[0], text_out[1], text_out[2], text_out[3], extra_fields

    if text.startswith("Startdate"):
        fields = _parse_fields(text.split()[1:])
        return EdfRecording(*fields[1:])
    fields = _parse_fields(text.split())
    sex_field = fields[1].upper()
    sex: Literal["M", "F"] | None
    if sex_field in ("M", "F"):
        sex = sex_field  # type: ignore[assignment]
    else:
        sex = None
    if fields[2] != "X":
        birthdate = dt.datetime.strptime(fields[2], "%d-%b-%Y").date()
    else:
        birthdate = None
    return EdfPatient(fields[0], sex, birthdate, fields[3], fields[4])


def _parse_header(
    raw: bytes,
) -> tuple[dict[str, Any], list[EdfSignal]]:
    """
    Parse the fixed and signal-specific header of an EDF/BDF file.

    Parameters
    ----------
    raw : bytes
        Complete file content.

    Returns
    -------
    tuple
        A tuple containing the header information as a dictionary and the list
        of signal objects.

    Raises
    ------
    ValueError
        If the header is too short, malformed or inconsistent.
    """
    if len(raw) < 256:
        raise ValueError("File is too short to contain an EDF/BDF header.")
    try:
        version = raw[0:8]
        patient_text = raw[8:88].decode("ascii").strip()
        recording_text = raw[88:168].decode("ascii").strip()
        start_date = raw[168:176].decode("ascii").strip()
        start_time = raw[176:184].decode("ascii").strip()
        header_bytes = int(raw[184:192])
        reserved = raw[192:236].decode("ascii").strip()
        n_records = int(raw[236:244])
        duration = Decimal(raw[244:252].decode("ascii").strip())
        n_signals = int(raw[252:256])
    except (ValueError, ArithmeticError) as err:
        raise ValueError("Malformed EDF/BDF header.") from err
    if len(raw) < header_bytes or header_bytes != 256 * (1 + n_signals):
        raise ValueError("Header size is inconsistent with the number of signals.")

    pos, fields = 256, []
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
        fields.append(
            [
                raw[pos + i * width : pos + (i + 1) * width].decode("ascii").strip()
                for i in range(n_signals)
            ]
        )
        pos += n_signals * width

    patient = _format_identification(patient_text)
    recording = _format_identification(recording_text)
    header = {
        "version": version,
        "patient": patient,
        "recording": recording,
        "startdate": dt.datetime.strptime(start_date, "%d.%m.%y").date(),
        "starttime": dt.datetime.strptime(start_time, "%H.%M.%S").time(),
        "header_bytes": header_bytes,
        "reserved": reserved,
        "n_records": n_records,
        "duration": duration,
        "n_signals": n_signals,
    }
    signals = [
        EdfSignal(
            label=fields[0][i],
            transducer=fields[1][i],
            physical_dimension=fields[2][i],
            physical_min=float(fields[3][i]),
            physical_max=float(fields[4][i]),
            digital_min=int(fields[5][i]),
            digital_max=int(fields[6][i]),
            prefilter=fields[7][i],
            sample_frequency=(int(fields[8][i]) / float(duration)),
            data=[],
        )
        for i in range(n_signals)
    ]
    return header, signals


# ruff: ignore[C901]
def read_edf_data(path: os.PathLike | str) -> dict[str, Any]:
    """
    Read the ordinary signals of an EDF, EDF+, BDF or BDF+ file.

    The format is detected from the header: a leading ``0xFF`` byte marks BDF
    (24-bit samples), otherwise 16-bit EDF is assumed. Samples are converted to
    physical values. Contiguous recordings are concatenated record by record. In
    discontinuous recordings (``EDF+D``/``BDF+D``) every data record is placed on
    the time axis according to its time-keeping annotation and gaps are filled with
    ``NaN``; the time axis starts at the onset of the first record.

    Parameters
    ----------
    path : os.PathLike or str
        Path to the file.

    Returns
    -------
    dict
        A dictionary containing the following keys:
        - "patient": The patient ID.
        - "recording": The recording ID.
        - "start": The start time of the recording.
        - "duration": The duration of the recording.
        - "signals": A list of EdfSignal objects.
        - "annotations": A list of annotation objects.

    Raises
    ------
    ValueError
        If the header is malformed, the file is truncated, or a discontinuous
        recording lacks time-keeping annotations.
    OSError
        If the file cannot be read.

    See Also
    --------
    :py:func:`~bidslab.utils.edf.write_edf_data`
        Write signals to an EDF/BDF file.
    :py:func:`~bidslab.utils.helpers.load_edf_data`
        High-level loader built on this function.

    Notes
    -----
    A data record count of ``-1`` (unknown) is inferred from the file size. Signals
    without a valid digital or physical range are rejected.

    Examples
    --------
    >>> labels, data = read_edf_data("recording.bdf")  # doctest: +SKIP
    >>> len(labels) == len(data)  # doctest: +SKIP
    True
    """
    raw = pathlib.Path(path).read_bytes()
    header, signals = _parse_header(raw)
    if header["version"] == b"0       ":
        sample_bytes = 2
    elif header["version"] == b"\xffBIOSEMI":
        sample_bytes = 3
    else:
        raise ValueError(f"Unsupported file version {header['version']!r}.")
    n_records = header["n_records"]
    reserved = header["reserved"]
    duration = header["duration"]
    spr = [int(s.sample_frequency * float(duration)) for s in signals]
    labels = [s.label for s in signals]
    dmin = [s.digital_min for s in signals]
    dmax = [s.digital_max for s in signals]
    pmin = [s.physical_min for s in signals]
    pmax = [s.physical_max for s in signals]
    record_size = int(sum(spr) * sample_bytes)
    header_bytes = 256 * (1 + len(labels))
    if record_size == 0:
        raise ValueError("Data records contain no samples.")
    if n_records < 0:
        n_records = (len(raw) - header_bytes) // record_size
    if len(raw) - header_bytes < n_records * record_size:
        raise ValueError("File is truncated: fewer data records than declared.")

    body = np.frombuffer(
        raw, dtype=np.uint8, count=n_records * record_size, offset=header_bytes
    ).reshape(n_records, record_size)
    offsets = np.concatenate([[0], np.cumsum(spr)]) * sample_bytes
    annotation_signal_indices = [
        i
        for i, label in enumerate(labels)
        if label in ("EDF Annotations", "BDF Annotations")
    ]
    if len(annotation_signal_indices) > 1:
        raise ValueError(
            "Multiple annotation signals are not supported by theEDF+ or BDF+ format."
        )

    placement = np.arange(n_records, dtype=np.float64) * float(duration)
    discontinuous = "+D" in reserved and bool(annotation_signal_indices)
    if discontinuous:
        first = annotation_signal_indices[0]
        placement = np.array(
            [
                _parse_record_onset(bytes(body[r, offsets[first] : offsets[first + 1]]))
                for r in range(n_records)
            ]
        )
        placement -= placement[0] if n_records else 0.0

    annotations_out = []
    signals_out = []
    for i in range(len(labels)):
        if i in annotation_signal_indices:
            annotations_out = _parse_annotations(body[:, offsets[i] : offsets[i + 1]])
            continue
        dmin_i = dmin[i]
        dmax_i = dmax[i]
        pmin_i = pmin[i]
        pmax_i = pmax[i]
        if dmin_i is None or dmax_i is None or pmin_i is None or pmax_i is None:
            raise ValueError(
                f"Signal {labels[i]!r} has missing digital or physical limits."
            )
        physical = _to_physical(
            body[:, offsets[i] : offsets[i + 1]],
            spr[i],
            sample_bytes,
            (dmin_i, dmax_i),
            (pmin_i, pmax_i),
            labels[i],
        )

        if discontinuous:
            fs = spr[i] / float(duration)
            starts = np.rint(placement * fs).astype(np.int64)
            total = int(starts[-1]) + spr[i] if n_records else 0
            series = np.full(total, np.nan)
            for r in range(n_records):
                series[starts[r] : starts[r] + spr[i]] = physical[r]
        else:
            series = physical.reshape(-1)
        if signals[i].label is not labels[i]:
            raise ValueError(
                f"Signal label {signals[i].label!r} does not match header "
                f"label {labels[i]!r}."
            )
        signals_out.append(
            EdfSignal(
                label=signals[i].label,
                transducer=signals[i].transducer,
                physical_dimension=signals[i].physical_dimension,
                physical_min=signals[i].physical_min,
                physical_max=signals[i].physical_max,
                digital_min=signals[i].digital_min,
                digital_max=signals[i].digital_max,
                prefilter=signals[i].prefilter,
                sample_frequency=signals[i].sample_frequency,
                data=series.astype(np.float64),
            )
        )
    return {
        "patient": header["patient"],
        "recording": header["recording"],
        "start": dt.datetime.combine(header["startdate"], header["starttime"]),
        "duration": float(header["duration"]),
        "signals": signals_out,
        "annotations": annotations_out,
    }


def write_edf_frame(
    path: os.PathLike | str,
    frame: pd.DataFrame,
    sampling_frequency: float | Mapping[str, float],
    *,
    units: Mapping[str, str] | None = None,
    epoch_length: float | None = None,
    record_onsets: Sequence[float] | None = None,
    file_format: FileFormat = "edf+",
    start: dt.datetime | None = None,
    patient: str | EdfPatient | None = None,
    recording: str | EdfRecording | None = None,
    signals: Sequence[EdfSignal] | None = None,
    annotations: Sequence[Sequence[EdfAnnotation | tuple]] | None = None,
) -> pathlib.Path:
    """
    Write a data frame of channels to an EDF+ or BDF+ file.

    Every column becomes one signal and every row one sample. With an
    ``epoch_length`` the data are cut into data records of that duration; records
    that contain only ``NaN`` are dropped and the file is written as discontinuous
    (``EDF+D``/``BDF+D``) with the original record onsets. This is the inverse of
    :py:func:`~bidslab.utils.helpers.load_edf_data` for epoched recordings.

    Parameters
    ----------
    path : os.PathLike or str
        Destination file.
    frame : pandas.DataFrame
        Channel data in physical units. Columns are channels, rows are samples.
    sampling_frequency : float or mapping of str to float
        Sampling frequency in Hz, either common to all channels or per column name.
    units : mapping of str to str, optional
        Physical dimension per column name.
    epoch_length : float, optional
        Duration of an epoch in seconds. Writes continuous data if None.
    record_onsets : sequence of float, optional
        Onset in seconds of each epoch. If given, the rows of ``frame`` are
        consecutive epochs of ``epoch_length`` seconds (required) stored with these
        onsets as a discontinuous file and no ``NaN`` records are dropped.
    file_format : {"edf+", "bdf+", "edf", "bdf"}, optional
        Target format. Discontinuous data require a "plus" format. Default is
        ``"edf+"``.
    start : datetime.datetime, optional
        Start of the recording.
    patient : str or EdfPatient, optional
        Patient identification.
    recording : str or EdfRecording, optional
        Recording identification.
    signals : sequence of EdfSignal, optional
        Ordinary signals of the file. Only used for signal metadata, not for the
        data itself.
    annotations : sequence of sequence of EdfAnnotation or tuple, optional
        Annotations as :py:class:`EdfAnnotation` or ``(onset, duration, descriptions)``
        tuples. One sequence per data record. Only valid for EDF+/BDF+.

    Returns
    -------
    pathlib.Path
        The path of the written file.

    Raises
    ------
    ValueError
        If a sampling frequency is missing, a column is non-numeric, partially
        ``NaN`` records are present, ``epoch_length`` is missing for
        ``record_onsets``, or the arguments are rejected by
        :py:func:`write_edf_data`.

    See Also
    --------
    :py:func:`~bidslab.utils.edf.write_edf_data`
        Lower-level writer used internally.

    Notes
    -----
    A record is dropped only if all channels are ``NaN`` in it. Leading dropped
    records shift the time axis, because the reader starts the time axis at the first
    stored record.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"EMG": [0.0, 1.0, 0.5, 0.2]})
    >>> write_edf_frame("emg.edf", frame, 2.0, units={"EMG": "mV"})  # doctest: +SKIP
    PosixPath('emg.edf')
    """
    if record_onsets is not None and epoch_length is None:
        raise ValueError("`epoch_length` is required together with `record_onsets`.")
    duration = 1.0 if epoch_length is None else float(epoch_length)
    columns = {}
    for name in frame.columns:
        freq = (
            sampling_frequency[str(name)]
            if isinstance(sampling_frequency, Mapping)
            else sampling_frequency
        )
        columns[str(name)] = (np.asarray(frame[name], dtype=np.float64), float(freq))

    n_records = max(
        (math.ceil(len(v) / round(f * duration)) for v, f in columns.values()),
        default=0,
    )
    per_record = {name: round(freq * duration) for name, (_, freq) in columns.items()}
    keep = np.zeros(n_records, dtype=bool)
    padded = {}
    for name, (values, _) in columns.items():
        size = n_records * per_record[name]
        full = np.full(size, np.nan)
        full[: len(values)] = values
        padded[name] = full.reshape(n_records, per_record[name])
        keep |= ~np.all(np.isnan(padded[name]), axis=1)
    if record_onsets is not None:
        keep[:] = True

    if signals:
        signals_out = [
            EdfSignal(
                label=sig.label,
                transducer=sig.transducer,
                physical_dimension=sig.physical_dimension,
                physical_min=sig.physical_min,
                physical_max=sig.physical_max,
                digital_min=sig.digital_min,
                digital_max=sig.digital_max,
                prefilter=sig.prefilter,
                sample_frequency=(
                    columns[sig.label][1]
                    if sig.label in columns
                    else sig.sample_frequency
                ),
                data=padded[sig.label][keep].reshape(-1),
            )
            for sig in signals
        ]
    else:
        signals_out = [
            EdfSignal(
                label=name,
                data=padded[name][keep].reshape(-1),
                sample_frequency=freq,
                physical_dimension=(units or {}).get(name, ""),
            )
            for name, (_, freq) in columns.items()
        ]
    onsets = None if record_onsets is None else [float(o) for o in record_onsets]
    if onsets is None and epoch_length is not None and not keep.all():
        onsets = [float(i) * duration for i in np.flatnonzero(keep)]
    return write_edf_data(
        path,
        signals_out,
        file_format=file_format,
        start=start,
        record_duration=duration,
        record_onsets=onsets,
        patient=patient,
        recording=recording,
        annotations=annotations,
    )


def write_recording_data(
    output_path: os.PathLike | str,
    suffix: str,
    data: pd.DataFrame,
    sampling_frequency: float,
    channels: Sequence[Any] | None = None,
    meta: MutableMapping[str, Any] | None = None,
    *,
    epoch_length: float | None = None,
    record_onsets: Sequence[float] | None = None,
) -> pathlib.Path:
    """
    Write the sample data of a BIDS recording as EDF+ or BDF+ file.

    Parameters
    ----------
    output_path : os.PathLike or str
        Path stem of the recording without the suffix.
    suffix : str
        BIDS suffix, for example ``"emg"``, ``"eeg"`` or ``"ieeg"``.
    data : pandas.DataFrame
        Samples in physical units. Columns are channels.
    sampling_frequency : float
        Sampling frequency in Hz.
    channels : sequence, optional
        Channel objects with ``name`` and ``units`` attributes, used for the
        physical dimensions of the signals.
    meta : dict, optional
        Metadata of the recording, used for the patient and recording identification, as
        well as the start time of the recording and the duration of data records.
    epoch_length : float, optional
        Epoch duration in seconds for epoched recordings.
    record_onsets : sequence of float, optional
        Explicit epoch onsets in seconds, see :py:func:`write_edf_frame`.

    Returns
    -------
    pathlib.Path
        The path of the written file.

    See Also
    --------
    :py:func:`~bidslab.utils.edf.write_edf_frame`
        Underlying writer.

    Notes
    -----
    Preserving the source format keeps the 24-bit resolution of BDF recordings.

    Examples
    --------
    >>> write_recording_data(
    ...     "sub-01_task-x", "emg", frame, 2000.0
    ... )  # doctest: +SKIP
    PosixPath('sub-01_task-x_emg.edf')
    """
    fmt = get_settings_value("EDF_FILE_FORMAT")
    assert isinstance(fmt, str), "EDF_FILE_FORMAT must be a string."  # for mypy
    path = pathlib.Path(f"{output_path}_{suffix}.{fmt[:3]}")
    units = {str(c.name): str(c.units) for c in channels or [] if c.units}
    recording = meta["recording"] if meta and "recording" in meta else None
    patient = meta["patient"] if meta and "patient" in meta else None
    signals = meta["signals"] if meta and "signals" in meta else None
    annotations = meta["annotations"] if meta and "annotations" in meta else None
    start = meta["start"] if meta and "start" in meta else None
    if not epoch_length:
        epoch_length = meta["duration"] if meta and "duration" in meta else None
    return write_edf_frame(
        path,
        data,
        sampling_frequency,
        units=units,
        epoch_length=epoch_length,
        record_onsets=record_onsets,
        file_format=fmt,  # type: ignore[arg-type]
        start=start,
        patient=patient,
        recording=recording,
        signals=signals,
        annotations=annotations,
    )
