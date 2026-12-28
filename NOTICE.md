# NOTICE

This repository combines components with different copyright holders and licenses.

1. **PRBonn code (MIT).** `src/util.py` and `src/particlefilter.py` are derived from the
   PRBonn pole-localization code base (`github.com/PRBonn/pole-localization`), MIT License,
   Copyright (c) 2021 Hao Dong, Xieyuanli Chen, Cyrill Stachniss, Photogrammetry and
   Robotics Lab, University of Bonn. `src/road_constrained_particlefilter.py` and
   `src/wall_constrained_particlefilter.py` extend that particle-filter class.

2. **New code and data (MIT).** All other code, the event manifests, per-event result
   tables, configuration files and documentation in this repository are released under
   the MIT License, Copyright (c) 2026 Gang Yang.

3. **OSM extract (ODbL).** `osm/karlsruhe.osm` is © OpenStreetMap contributors, available
   under the Open Database License (ODbL) 1.0,
   https://www.openstreetmap.org/copyright. It is the `karlsruhe.osm` file distributed
   with the OPAL repository (`github.com/kang-1-2-3/OPAL`); see `osm/README.md`.

4. **Third-party data and baselines.** KITTI odometry data are not redistributed; OPAL
   results come from the authors' released code and official checkpoint (see
   `RELEASE_CHECKLIST.md`).
