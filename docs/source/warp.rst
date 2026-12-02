Using JOLT with WarpTools
=========================

JOLT reads a WarpTools project (``jolt import --warp_dir``) whose tilt series are already aligned (an IMOD
``.xf`` and ``.tlt`` per tilt series, e.g. from ``ts_etomo_fiducials``, ``ts_etomo_patches`` or
``ts_import_alignments``). It refines the per-tilt shifts, not the tilt axis or the tilt angles, and writes
everything Warp needs to use that refined alignment and the particles.

Particles are written in the frame of Warp's tomograms (``--output_frame warp``, the default), which needs the
WarpTools settings file of those tomograms: its ``Tomo`` dimensions and pixel size set the tomogram center.
``jolt import`` records it, using ``--warp_settings <file>.settings`` or else the tilt-series ``.settings`` file in
``--warp_dir`` (the one that reads ``.tomostar`` files; ``warp_frameseries.settings`` is skipped) if there is
exactly one, or several that agree on these values. Pass the same settings file you use for ``ts_reconstruct``
and ``ts_export_particles``. JOLT only reads it and never changes it. A project imported without it can pass
``--warp_settings`` to ``joint_optimize``, which records it.

Which alignment JOLT starts from
--------------------------------

By default ``jolt import`` uses the ``.xf`` in each tilt-series folder, and stops if one is missing. To choose the
alignment yourself, give **one** of:

* ``--xf_path "<pattern>/{ts}.xf"``: these IMOD ``.xf`` files.
* ``--xml_path <folder of Warp XMLs>``: the alignment stored in the Warp XMLs (rotation and shifts per tilt), for
  every tilt series, e.g. after aligning in Warp, M or MissAlignment. JOLT writes it to
  ``<project>/alignments/<TS>_jolt_input.xf`` (and the XML's tilt angles to ``<TS>_jolt_input.tlt`` when there is
  no ``.tlt``). An XML that holds no alignment (every shift 0) is refused.

``import`` prints which alignment it used, and ``jolt.yaml`` records it for every tilt series.

**Local alignments** (the ``GridMovementX/Y`` and ``GridVolumeWarpX/Y/Z`` grids M and MissAlignment store in the XMLs)
are not fully supported yet and are ignored. Run ``joint_optimize --freeze_alignments`` to retain your current
alignments.

1. Import the refined alignment
-------------------------------

``joint_optimize`` writes ``<TS>/<TS>.xf`` and ``<TS>/<TS>.tlt`` for every tilt series in
``<project>/joint_optimize/``, which is the layout ``ts_import_alignments`` expects, so the folder is passed as
is. Import into a copy of the processing folder to keep the original alignment:

.. code-block:: bash

   mkdir warp_jolt && cp warp_tiltseries/*.xml warp_jolt/
   WarpTools ts_import_alignments --settings warp_tiltseries.settings \
       --input_processing warp_jolt --output_processing warp_jolt \
       --alignments <project>/joint_optimize --alignment_angpix <tilt-stack pixel size>

* ``--alignment_angpix`` is the pixel size of the tilt stacks JOLT used (recorded in ``jolt.yaml``).
* Warp takes its tilt angles from ``<TS>.tlt``, which JOLT copies unchanged from the stack's own ``.tlt``.
* Tilts deselected in Warp (``UseTilt``) are left out of both files, so Warp keeps them deselected. JOLT reads the
  current deselection from each Warp XML when ``joint_optimize`` runs.
* A tilt series without a refined alignment (bundle adjustment failed, or not processed) has no folder; Warp lists
  it in ``failed_items.json`` and keeps its previous alignment.

Alternatively, ``joint_optimize --write_xml`` writes the refined alignment into copies of the Warp XMLs, in
``<project>/joint_optimize/warp_xml``. Skip ``ts_import_alignments`` and use that folder in place of ``warp_jolt``
below. Add ``--input_data`` with the ``.tomostar`` files of the tilt series in it: Warp processes any other tilt
series as unaligned.

2. CTF and reconstruction
-------------------------

The defocus fit depends on the tilt geometry, so re-run ``ts_ctf`` before reconstructing:

.. code-block:: bash

   WarpTools ts_ctf --settings warp_tiltseries.settings --input_processing warp_jolt --output_processing warp_jolt ...
   WarpTools ts_reconstruct --settings warp_tiltseries.settings --input_processing warp_jolt --output_processing warp_jolt ...

3. Export the particles
-----------------------

Combine the particles of all tilt series into one STAR file (optionally with a figure-of-merit cut, see
:doc:`conventions`) and export them from the processing folder that holds the JOLT alignment:

.. code-block:: bash

   jolt filter <project>/joint_optimize -o particles.star --min_fom 0.4
   WarpTools ts_export_particles --settings warp_tiltseries.settings --input_processing warp_jolt \
       --input_star particles.star --coords_angpix <tilt-stack pixel size> \
       --output_star relion/particles.star --output_angpix <A/px> --box <px> --diameter <A> --2d   # or --3d

* Coordinates are tilt-stack pixels in the frame of Warp's tomograms (``joint_optimize --output_frame warp``, the
  default), so ``--coords_angpix`` is the tilt-stack pixel size.
* Export from the folder where you imported JOLT's alignment. Particles and tomograms from different alignments do
  not line up: a refined alignment can move the whole tomogram by several voxels.
* ``ts_export_particles --input_directory`` does not search sub-folders; use the combined STAR from ``jolt filter``.
