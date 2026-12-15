:orphan:

.. _sphx_glr_auto_examples_nebular:

Nebular Emission
================

Emission lines are vacuum throughout: Hα is 6564.61 Å, not the 6562.8 Å air
value. Mixing the two shifts every line centroid.

``neb={'type': ...}`` takes ``ssp``, ``cue``, ``cb19``, ``cloudy`` or ``none``.
The default, ``ssp``, uses the emission already baked into a with-nebular (wNE)
SSP grid. The live backends instead compute it, and expect a bare stellar grid.
Feed a bare grid to the baked-in path and both continuum and line fluxes come
out low, with no error raised.

Gas-phase metallicity is its own knob and does not follow the stellar one. Shock emission examples include line-ratio diagnostics and a composable shock-group sweep across shock parameters.


.. raw:: html

  <div id='sg-tag-list' class='sphx-glr-tag-list'></div>


.. raw:: html

    <div class="sphx-glr-thumbnails">

.. thumbnail-parent-div-open

.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Emission lines are vacuum throughout: [OIII] = 5008.24 Å, [NII] = 6585.28 Å, Hα = 6564.61 Å, Hβ = 4862.68 Å. Overlays Kewley+2001 SF/AGN demarcation and Kauffmann+2003 SF/composite line.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_bpt_diagram_population_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_bpt_diagram_population`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">BPT diagram: star-forming, high-ionization, and shock models</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Cue (Li, Leja &amp; Speagle 2023) maps a four-dimensional HII region control space — ionization parameter log U, gas-phase metallicity log Z_gas, ionizing-spectrum shape, and dust-to-metal ratio — onto an emission-line spectrum. A two-dimensional sweep over the two knobs most users will turn (``log U`` and log Z_gas) is shown for four diagnostic line ratios.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_cue_parameter_atlas_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_cue_parameter_atlas`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Comprehensive 2D sweep of ionization parameter and metallicity (Cue)</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="We sweep the ionizing-photon escape fraction f_esc from 0 to 1.0 at fixed log U and metallicity. The left panel shows the full rest-frame SED (800–30000 Å); the right panel zooms on the Lyman continuum (800–1350 Å). Raising f_esc lets more ionizing photons escape, so the flux shortward of 912 Å rises. The optical continuum and lines change little across the sweep.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_fesc_sweep_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_fesc_sweep`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Escape fraction reshapes the SED from the Lyman continuum to optical lines</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The Murphy+2011 SFR-Hα relation assumes a population that has been forming stars long enough for its ionizing-photon output to settle. The figure compares the SFR recovered from the Hα luminosity of constant-SFR models (age 1–300 Myr, true SFR 10 M☉/yr) with the true value. Below about 3 Myr the ionizing output is still rising: at 1 Myr the recovered SFR is about 0.4 of the true value, and by 3 Myr it is within 20%. Above about 10 Myr the ratio is flat. The three stellar metallicities give nearly the same ratio, so the validity range is weakly sensitive to Z. The overall offset from unity is a property of the calibration constant against this model and is not removed here.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_halpha_sfr_calibration_age_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_halpha_sfr_calibration_age`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Hα SFR calibration: valid once the population reaches ionization equilibrium</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Lyα rest-frame wavelength is 1216 Å (vacuum). The equivalent width is the Lyα line luminosity divided by the continuum luminosity density at 1216 Å. We build constant-SFR populations of 1–30 Myr with full Lyα escape (fesc_lya = 1) and no Lyman-continuum escape. The width falls slowly with age over this range, and the three gas metallicities differ only slightly.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_lyalpha_ew_vs_age_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_lyalpha_ew_vs_age`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Lyman-alpha equivalent width versus population age and gas metallicity</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Compare two nebular emission treatments on the same star-formation history:">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_nebular_backends_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_nebular_backends`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Nebular backends: Cue and the SSP-embedded (BakedIn) lines</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Hydrogen-ionizing photon production (Q_H, photons/s per solar mass) depends strongly on stellar population age. For a bare-stellar population Q_H is nearly constant for about 2 Myr and then falls by about three orders of magnitude by 20 Myr. Lower metallicity gives a slightly higher Q_H at late ages. We show how this decline varies across metallicity Z = [-1.0, -0.5, 0.0, +0.3] (log10 Z/Z☉), using bare-stellar SSP templates, which keep the ionizing photons.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_qh_vs_age_metallicity_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_qh_vs_age_metallicity`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Ionizing photon rate Q_H falls steeply with stellar age</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="MAPPINGS V shocks: velocity, density, and magnetic field effects">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_shock_emission_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_shock_emission`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">MAPPINGS V shocks: velocity, density, and magnetic field effects</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="The shock group adds MAPPINGS V shock emission as an additive component to any photoionized nebular backend (Cue, CloudyGrid, CB19, or baked-in). Here we show how increasing shock contamination (shock_frac) moves a star-forming galaxy from the SF locus toward the LI(N)ER/shock region of the BPT diagnostic plane.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_shock_frac_sweep_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_shock_frac_sweep`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Shock-group sweep: composable shock contamination on the BPT diagram</div>
    </div>


.. raw:: html

    <div class="sphx-glr-thumbcontainer" tooltip="Five widely-used optical strong-line metallicity diagnostics evaluated across the Cue logZ_gas prior. Each one carries a different systematic. The [O III]/H-beta ratio depends on ionization as well as metallicity and peaks at intermediate Z. The N2 index ([N II]/Hα) is small in dynamic range and turns over at the highest Z in this model. The R23 ratio is double-valued in metallicity (Pagel+1979). The [O III]/[O II] (O32) diagnostic tracks ionization, and [S II]/[O II] is a low-ion proxy.">

.. only:: html

  .. image:: /auto_examples/nebular/images/thumb/sphx_glr_plot_strong_line_metallicity_diagnostics_thumb.png
    :alt:

  :doc:`/auto_examples/nebular/plot_strong_line_metallicity_diagnostics`

.. raw:: html

      <div class="sphx-glr-thumbnail-title">Strong-line gas-phase metallicity diagnostics</div>
    </div>


.. thumbnail-parent-div-close

.. raw:: html

    </div>


.. toctree::
   :hidden:

   /auto_examples/nebular/plot_bpt_diagram_population
   /auto_examples/nebular/plot_cue_parameter_atlas
   /auto_examples/nebular/plot_fesc_sweep
   /auto_examples/nebular/plot_halpha_sfr_calibration_age
   /auto_examples/nebular/plot_lyalpha_ew_vs_age
   /auto_examples/nebular/plot_nebular_backends
   /auto_examples/nebular/plot_qh_vs_age_metallicity
   /auto_examples/nebular/plot_shock_emission
   /auto_examples/nebular/plot_shock_frac_sweep
   /auto_examples/nebular/plot_strong_line_metallicity_diagnostics

