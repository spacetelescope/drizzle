.. _release_notes:

=============
Release Notes
=============


3.2.0 (unreleased)
==================

- ``drizzle.utils.calc_pixmap`` now accepts a ``frame_check`` option for
  handling celestial frame compatibility between WCS objects. Depending on
  the selected mode, mismatched or unverifiable frames can raise
  ``FrameMismatchError``, emit ``FrameMismatchWarning``, or fall back to the
  legacy unchecked behavior. [#249]
- build wheels for Linux ARM64 [#260]

- Fixed a bug in ``utils.estimate_pixel_scale_ratio`` (and the internal
  ``_estimate_pixel_scale``) due to which the pixel scale was grossly
  overestimated when the reference pixel straddles the 0/360 degree
  longitude discontinuity, because longitudes of the pixel corners were
  differenced without unwrapping. We now compute the area on the celestial
  sphere using a Cartesian unit-vector approximation for spherical-pixel
  area. This method is free of the 0/360 degree discontinuity problem. [#246]

- ``utils.estimate_pixel_scale_ratio`` now validates its inputs: both WCS
  must be two-dimensional, and a ``ValueError`` is raised if a WCS reports
  ``world_axis_units`` other than degrees. The default reference pixel
  derived from ``pixel_shape`` is now the exact image centre
  (``(n - 1) / 2``) rather than the floor-divided value. [#246]

- ``utils.calc_pixmap`` no longer re-assigns the ``bounding_box`` attribute of
  the input WCS objects unless it was temporarily disabled. The error
  message when the pixel map shape cannot be determined now mentions all
  ways of providing it. [#246]


3.1.0 (2026-11-12)
==================

- ``blot_image`` now fills output pixels whose ``pixmap`` entry contains NaN
  with ``fillval`` instead of raising an error. [#224]

- Fixed ``blot_image`` "poly3" and "poly5" interpolation near the upper edge
  of the input image, where "poly3" read outside its coefficient array and
  "poly5" used unreflected data rows.  Blotted data values would have been
  wrong before this fix for those top rows.  "nearest" interpolation read one
  pixel past the end of the input image for points in the outer half of its
  last row or column. [#238]

- Added a ``fillval_dq`` argument to the ``Drizzle`` initializer so that
  output DQ (data quality) pixels corresponding to locations receiving no
  input contribution are set to a user-specified fill value. [#250]

- Fixed memory leaks in ``cdrizzleapi.c`` where allocated arrays and
  Python object references were not released on error paths. [#250]

- Fixed a bug in reporting memory allocation errors in the C-level drizzle
  API. [#250]

- Dropped support for Python 3.10 and ``numpy < 2.0.1``. [#250]


3.0.0 (2026-09-23)
==================

- Fixed deprecation warning messages (incorrect version number) introduced in
  release 2.2.0. [#217]

- Removed 'sinc' interpolation from ``blot_image`` due to unresolved
  issues - see https://github.com/spacetelescope/drizzle/issues/209 for
  more details - and limited demand in this interpolation. [#220]

- Renamed interpolation methods "lan3" and "lan5" in ``blot_image`` to
  "lanczos3" and "lanczos5", respectively. Support for "lan3" and "lan5" will
  be removed in a future release. Support for "lan3" and "lan5" was removed
  from the C function ``cdrizzle.tblot()``. [#220]

- Fixed a crash (segfault on x86-64) when a corner of the input image maps
  just outside an edge of the output image, which made the bounding polygon
  used to scan the input image contain a duplicate vertex. [#235]


2.2.0 (2026-01-06)
==================

- Added support for resampling and co-adding images using squared weights.
  This can be helpful when resampling variance arrays for the purpose of
  performing propagation of uncertainties. [#163, #199]

- Fixed a bug in drizzle-resampling with Lanczos kernels that could result in
  decreased accuracy of resampled image. Improved discrete approximation to
  the Lanczos kernel. [#198]

- Fixed a bug in resampling using "blot" with Lanczos interpolation due to
  which kernel window for 5th-order kernel was incorrectly set to
  the same as for 3rd-order kernel. Improved discrete approximation
  to the Lanczos kernel. [#198]

- Argument ``scale`` of the ``Resample.add_image()`` method has been deprecated
  and split into two arguments: ``iscale`` that is multiplied with each input
  image before resampling and ``pixel_scale_ratio`` used to compute appropriate
  resampling kernel size. [#203]

- In ``tblot``, the arguments ``pix_ratio``, ``exptime``, and
  ``output_pixel_shape`` have been deprecated and will be removed in a future
  release. Use ``iscale`` instead of the deprecated ``pix_ratio`` and
  ``exptime``: ``iscale = exptime / pix_scale**2``. The argument
  ``output_pixel_shape`` is not needed because the output image shape
  can be inferred from ``pixmap``. Also, argument ``misval`` has been renamed
  to ``fillval`` (to match the name from ``tdriz``, ``Drizzle.resample``).

- Added parameter ``out_img`` to ``blot_image`` to allow caller to pass their
  own output image array. [#203]

- Added support for propagating DQ bitfields from input images to the output
  image using bitwise-OR. [#206]

- Added a warning when using "sinc" interpolation in ``tblot()``indicating
  that its use is not recommended while the interpolation is being investigated
  for possible issues. [#213]


2.1.1 (2025-08-14)
==================

- Fix a bug in the Cython code for ``tdriz()`` due to which the code would
  raise an error for sub-second exposure times. [#192]

- Fixed a numerical instability in the new and old "boxer" algorithm in #175
  (withdrawn release 2.1.0). [#191]

- Fixed a bug in polygon intersection algorithm that could result in
  incorrect output when the input polygons have nearly collinear edges. [#194]


2.1.0 (2025-02-20; withdrawn)
=============================

- Restored faster "boxer" overlap for square kernel, improving resample speed;
  optimized and simplified related code. [#175]


2.0.2 (unreleased)
==================

- Fixed a bug in ``resample.Drizzle`` due to which initially, before adding
  the first image, ``Drizzle.output_img`` is not filled with ``NaN`` when
  ``fillval`` is either ``INDEF``, ``NAN``, ``None`` *and* the ``Drizzle``
  object was initialized with ``out_img=None``. [#170]

- Fixes a crash when ``Drizzle`` is initialized with ``disable_ctx``
  set to ``True``. [#180]


2.0.1 (2025-01-28)
==================

- Update ``utils.calc_pixmap`` code to be ready for upcoming changes in GWCS
  due to which inverse WCS transformations will respect bounding box by
  allowing the caller of ``utils.calc_pixmap`` to disable the bounding box(es)
  on both or one of the input WCS when computing the pixel map. [#164]


2.0.0 (2024-10-23)
==================

- Backward incompatible major re-design of API to make the code I/O agnostic.
  Removed FITS-specific code. Backward compatibility was
  maintained with JWST and Roman pipelines only. [#134]

- Deprecated module ``util``. New software should not import from this
  module as it will be removed in a future release. [#134]

- Bug fix: exposure time was undefined when ``in_units`` were not "cps". [#134]

- BUG FIX: ``cdrizzle.tdriz`` signature was out of date. [#134]

- Removed support for the ``'tophat'`` kernel. [#134]


1.15.3 (2024-08-19)
===================

- Fixed return type of ``PyInit_cdrizzle``. [#150]

- Allow ``context`` to be ``None`` in ``tdriz``. [#151]


1.15.2 (2024-06-17)
===================

- build wheels with Numpy 2.0 release candidate [#149]


1.15.1 (2024-03-05)
===================

- Fixed the warning type for the "gaussian", "lanczos2", and "lanczos3" kernels
  (``DeprecationWarning`` to ``Warning``). [#141]


1.15.0 (2024-02-16)
===================

- Dropped Python 3.8. [#128]

- Fixed a bug in the pixmap coordinate inversion routine. [#137]

- Deprecated "tophat" kernel which will be remover in the next release. It is
  not working correctly and should not be used. [#140]

- Added warnings that "gaussian", "lanczos2", and "lanczos3" kernels are not
  flux conserving. [#140]


1.14.4 (2023-11-15)
===================

- N/A


1.14.3 (2023-10-02)
===================

- Disable logging to fix a segfault on some systems. [#119]


1.14.2 (2023-09-16)
===================

- Addressed test failures on big endian architectures. [#116]


1.14.1 (2023-09-16)
===================

- Duplicate re-release of 1.14.0.


1.14.0 (2023-09-15)
===================

- Fixed a bug in how drizzle would compute overlaps between input images and
  the output image. Due to this bug large parts of input image data may be
  missing in the resampled data when output image size was set by the
  caller to be smaller than size needed to hold *all* image data. [#104]

- Replace buggy polygon intersection algorithm with the Sutherland-Hodgman
  polygon-clipping algorithm. [#110]


1.13.7 (2023-02-09)
===================

- Fixed a bug in identification of lines in input images that should be skipped
  because they would not map to the output image. This bug may result in large
  chunks of input image incorrectly missing from the resampled image. [#89]


1.13.6 (2021-08-05)
===================

- Fixed a bug in how interpolation and pixel mapping was reporting invalid
  values. This bug may have resulted in resampled images containing all
  zeroes. [#85]


1.13.5 (2021-08-04)
===================

- Pin astropy min version to 5.0.4. [#81]

- Fix a bug in the interpolation algorithm used by the 'square' kernel that
  resulted in shifts of the resampled image typically by 0.5 pixels compared
  to the location indicated by the WCS. [#83]


1.13.4 (2021-12-23)
===================

- drizzle ignores the weight of input image pixels when the weight of the
  corresponding output pixel (onto which input pixel flux is to be dropped)
  is zero. [#79]


1.13.3 (2021-06-17)
===================

- Remove Cython as a runtime dependency [#72]


1.13.2 (2021-06-16)
===================

- Specify ``oldest-supported-numpy`` in pyproject.toml so that the built C
  code has the widest possible compatibility with runtime versions of
  ``numpy``. [#60]

- Fix a memory corruption issue in ``interpolate_bilinear()`` in
  ``cdrizzleblot.c`` which could result in segfault. [#66]

- Fix a context image bug when drizzling more than 32 images into a single
  output. [#69]
