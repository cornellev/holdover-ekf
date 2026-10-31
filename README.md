# holdover-ekf

Temporary planar EKF for the car. It subscribes to IMU and GPS over Zenoh and publishes pose.

## Topics

Payloads are JSON (`application/json`). `t` is seconds on one shared clock.

`cev/sensors/imu` is 6-DoF in the body frame (REP-103: +X forward, +Y left, +Z up). Gyro is rad/s, acceleration is specific force in m/s². The filter uses `gyro.z` and `accel.y` only. A level IMU is assumed, so gravity stays on Z and is ignored.

```json
{"t":0.01,"gyro":{"x":0.0,"y":0.0,"z":0.1},"accel":{"x":0.0,"y":1.0,"z":9.81}}
```

`cev/sensors/gps/position` is WGS84. Latitude and longitude are degrees, altitude is meters.

```json
{"t":0.0,"lat":37.4,"lon":-122.1,"alt":30.0}
```

`cev/localization/pose` is local ENU meters from the first GPS fix. `x` is east, `y` is north, and `heading` is radians from east toward north, so 0 faces +X. Nothing is published until two fixes are at least 10 m apart. This is the JSON `pure_pursuit` and `a_star` already read. It is not a surveyed map frame, so a costmap in another datum will not line up.

```json
{"location":{"x":0.0,"y":12.0},"heading":1.5708}
```

Samples are applied in arrival order. A late sample is dropped. Bad JSON and non-finite numbers are skipped.

## Run

The session uses Zenoh's default config, including multicast scouting, same as the other car nodes. Start the filter, then a 20 s fake drive:

```sh
cargo run
cargo run --example spoof
```

Poses log at info. Set `RUST_LOG` if you want a different level. The default when it is unset is info.

`cargo run --example sim` is the offline Monte Carlo. It does not open Zenoh.
