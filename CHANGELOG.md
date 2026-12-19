# Changelog

All notable changes to this project will be documented in this file.

## [2026-12-18]

### Changed
- Updated `calib/T_applanix_lidar.txt` and `calib/T_radar_lidar.txt` for older Boreas sequences with extrinsics rounded to 6 decimals, as already used for the newer sequences, for better numerical stability.

### Fixed
- Regenerated the ground truth with the rounded extrinsics, correcting the velocities in `applanix/radar_poses.csv` for:
    - `boreas-2021-10-05-15-35`, `boreas-2021-10-15-12-35`, `boreas-2021-10-22-11-36`, `boreas-2021-10-26-12-35`
    - `boreas-2021-11-02-11-16`, `boreas-2021-11-06-18-55`, `boreas-2021-11-14-09-47`, `boreas-2021-11-16-14-10`
    - `boreas-2021-11-23-14-27`, `boreas-2021-11-28-09-18`
- `boreas-2021-03-23-12-43`: corrected a 180 degree yaw error in all ground-truth files.

## [2026-08-07]

### Changed
- Updated camera intrinsic and camera-lidar extrinsic calibration for Boreas Road Trip sequences.
- Updated calibration procedure:
    - Collected new calibration data using a more rigid checkerboard to better satisfy the planar calibration-target assumption.
    - Used the [ROS1 camera_calibration](https://wiki.ros.org/camera_calibration) package during data collection to assess image coverage across the camera x-y plane, target skew, and scale.
        - Prioritized close-up, skewed views to maximize the information and constraints provided by checkerboard corners in each image.
    - Used MATLAB [Camera Calibrator](https://www.mathworks.com/help/vision/ref/cameracalibrator-app.html) and [Lidar Camera Calibrator](https://www.mathworks.com/help/lidar/ref/lidarcameracalibrator-app.html) packages to update the intrinsic and extrinsic calibrations.
- Images in BRT sequences have been be undistorted using the updated camera intrinsics.

## [2025-07-09]

### Added
- Added the `boreas-objects-v1` sequence to the dataset website's download page.
