File readers and instruments (tengri.io)
========================================

``read_spectrum`` is the one spectrum reader. It returns an F_nu record — wave
in Angstrom, flux and sigma in erg/s/cm^2/Hz, and ``meta`` — ready for ``Data``
and ``Spectroscopy``. Pass the instrument definition to
``Spectroscopy(instrument=...)``.

.. autofunction:: tengri.io.read_spectrum

Instruments
-----------

An :class:`~tengri.io.InstrumentDefinition` is the data that names the
wavelength, flux and error columns, the units, and the spectral resolution of
one spectrograph.

.. autoclass:: tengri.io.InstrumentDefinition
   :members:
   :show-inheritance:

.. autodata:: tengri.io.DESI
   :no-value:

.. autodata:: tengri.io.GENERIC
   :no-value:

.. autodata:: tengri.io.JWST_NIRSPEC_G140M
   :no-value:

.. autodata:: tengri.io.JWST_NIRSPEC_PRISM
   :no-value:

.. autodata:: tengri.io.SDSS
   :no-value:

Registry helpers
----------------

.. autofunction:: tengri.io.get_instrument

.. autofunction:: tengri.io.registered_instruments

Spectrum data
-------------

.. autoclass:: tengri.io.SpectrumData
   :members:
   :show-inheritance:

.. autofunction:: tengri.io.desi_resolution_matrix

.. autoclass:: tengri.io.DesiCamera
   :members:
   :show-inheritance:

Catalogs
--------

.. autofunction:: tengri.io.load_catalog

.. autodata:: tengri.io.catalog.CANDELS_TO_TENGRI
   :no-value:

.. autodata:: tengri.io.catalog.CIGALE_TO_TENGRI
   :no-value:
