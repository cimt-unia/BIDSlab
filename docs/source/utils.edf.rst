EDF Module
==========

The EDF module writes and reads data to / from the European Data Format (EDF), its extension
EDF+, and the 24-bit BioSemi variants BDF and BDF+.

Overview
--------

The module supports the complete file layout of all four formats:

- **EDF / BDF** - fixed 256-byte header plus 256 bytes per signal, 16-bit (EDF) or
  24-bit (BDF) little-endian two's complement samples, free-text identification
- **EDF+ / BDF+** - structured patient and recording identification, annotation
  signals (``EDF Annotations`` / ``BDF Annotations``) holding time-stamped annotation
  lists (TALs) and the mandatory time-keeping TAL of every data record
- **Continuous (C) and discontinuous (D) recordings** - the latter via explicit data
  record onsets
- **Multiple sampling frequencies** - each signal has its own number of samples per
  data record

Architecture
------------

:py:func:`~bidslab.utils.edf.write_edf_data` and :py:func:`bidslab.utils.edf.read_edf_data`
are the single entry points. Their inputs and outputs are described by small dataclasses:

:py:class:`~bidslab.utils.edf.EdfSignal`
  Samples and header metadata of one ordinary signal.

:py:class:`~bidslab.utils.edf.EdfAnnotation`
  A time-stamped annotation for EDF+/BDF+.

:py:class:`~bidslab.utils.edf.EdfPatient` and :py:class:`~bidslab.utils.edf.EdfRecording`
  Structured identification fields required by EDF+/BDF+.

Key Concepts
------------

- Physical values are mapped linearly to digital values using the physical and digital
  limits of each signal. Missing physical limits are derived from the data.
  Values outside the physical range are clipped and reported with a
  :py:class:`~bidslab.utils.exceptions.DataClippedWarning`.
- The data record duration multiplied by each sampling frequency must be an integer.
- All times are relative to ``start``. Fractional seconds of ``start`` are stored in
  the onsets of EDF+/BDF+ files because the header only holds whole seconds.
- Unknown start times are stored as ``01.01.85 00.00.00`` and unknown identification
  subfields as ``X``, as defined by EDF+.

Usage Examples
--------------

.. code-block:: python

   import datetime as dt
   import numpy as np
   from bidslab.utils.edf import (
       EdfAnnotation,
       EdfPatient,
       EdfSignal,
       write_edf_data,
   )

   t = np.arange(5000) / 1000
   emg = EdfSignal("EMG R ID1", np.sin(2 * np.pi * 10 * t), 1000.0, "mV")
   eeg = EdfSignal("EEG Cz", np.cos(t[::10]), 100.0, "uV")

   # Continuous EDF+ with annotations
   write_edf_data(
       "sub-01_task-rest_emg.edf",
       [emg, eeg],
       file_format="edf+",
       start=dt.datetime(2025, 1, 2, 3, 4, 5),
       patient=EdfPatient(code="sub-01", sex="F"),
       annotations=[[EdfAnnotation(1.5, "Stimulus", duration=0.2)]],
   )

   # 24-bit BDF
   write_edf_data("sub-01_task-rest_emg.bdf", [emg, eeg], file_format="bdf")

   # Discontinuous BDF+: one onset per data record (here 1 s each)
   write_edf_data(
       "sub-01_task-gaps_emg.bdf",
       [emg],
       file_format="bdf+",
       record_onsets=[0, 1, 2, 10, 11],
   )


Modality Integration
--------------------

:py:func:`~bidslab.utils.edf.write_recording_data` is used by the ``write`` methods
of :py:class:`~bidslab.extensions.emg.EMGRecording`,
:py:class:`~bidslab.extensions.eeg.EEGRun` and
:py:class:`~bidslab.extensions.ieeg.IEEGRun` to store ``data`` as
``*_emg.[e|b]df``, ``*_eeg.[e|b]df`` or ``*_ieeg.[e|b]df``. Epoched data with onsets set via ``set_record_onsets`` are
written as discontinuous EDF+D/BDF+D.

Module API
----------

.. automodule:: bidslab.utils.edf
   :show-inheritance: True

See Also
--------

- :doc:`utils.helpers` - Loading of EDF/BDF files
- :doc:`utils.exceptions` - Warnings emitted by the writer
- `EDF+ specification <https://www.edfplus.info/specs/edfplus.html>`_
- `BDF specification <https://www.biosemi.com/faq/file_format.htm>`_
