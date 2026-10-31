use crate::ekf::estimator::{EKF, Reject};
use crate::ekf::model::{StateEnum, Vec5};
use crate::ekf::msg::{GPSFix, IMU};
use crate::wire::{GpsPosition, Imu6, Location, Pose};

pub enum Ingress {
    Imu(Imu6),
    Gps(GpsPosition),
}

/// Apply one sample. Returns the pose once the filter is running, including when this
/// sample itself was rejected (the previous estimate is unchanged).
pub fn step(ekf: &mut EKF, sample: Ingress) -> Option<Pose> {
    let rejected = match &sample {
        Ingress::Imu(imu) => ekf.on_imu(&IMU {
            t: imu.t,
            gyro_z: imu.gyro.z,
            accel_x: imu.accel.x,
            accel_y: imu.accel.y,
        }),
        Ingress::Gps(gps) => ekf.on_gps(&GPSFix {
            t: gps.t,
            lat: gps.lat,
            lon: gps.lon,
            alt: gps.alt,
        }),
    };
    if let Err(reject) = rejected {
        match reject {
            Reject::NotRunning => tracing::debug!("filter not running"),
            other => tracing::warn!(?other, "rejected sample"),
        }
    }
    ekf.estimate().map(|(state, _)| pose_from(state))
}

fn pose_from(state: &Vec5) -> Pose {
    Pose {
        location: Location {
            x: state[StateEnum::Pe],
            y: state[StateEnum::Pn],
        },
        heading: state[StateEnum::Psi],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ekf::estimator::Tuning;
    use crate::wire::Vec3;
    use approx::assert_relative_eq;
    use map_3d::{Ellipsoid, enu2geodetic};
    use std::f64::consts::FRAC_PI_2;

    const LAT0: f64 = 37.4;
    const LON0: f64 = -122.1;
    const ALT0: f64 = 30.0;

    fn fix(t: f64, east: f64, north: f64) -> GpsPosition {
        let (lat, lon, alt) = enu2geodetic(
            east,
            north,
            0.0,
            LAT0.to_radians(),
            LON0.to_radians(),
            ALT0,
            Ellipsoid::WGS84,
        );
        GpsPosition {
            t,
            lat: lat.to_degrees(),
            lon: lon.to_degrees(),
            alt,
        }
    }

    #[test]
    fn second_fix_publishes_pose_along_chord() {
        let mut ekf = EKF::new(Tuning::default());
        assert!(step(&mut ekf, Ingress::Gps(fix(0.0, 0.0, 0.0))).is_none());

        let imu = Imu6 {
            t: 0.5,
            gyro: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            accel: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 9.81,
            },
        };
        assert!(step(&mut ekf, Ingress::Imu(imu)).is_none());

        // 12 m north in 1.2 s is past the 10 m baseline. Chord heading is +Y (north).
        let pose = step(&mut ekf, Ingress::Gps(fix(1.2, 0.0, 12.0))).expect("running");
        assert_relative_eq!(pose.location.x, 0.0, epsilon = 1e-2);
        assert_relative_eq!(pose.location.y, 12.0, epsilon = 1e-2);
        assert_relative_eq!(pose.heading, FRAC_PI_2, epsilon = 1e-3);

        let yawing = Imu6 {
            t: 1.3,
            gyro: Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.1,
            },
            accel: Vec3 {
                x: 0.0,
                y: 1.0,
                z: 9.81,
            },
        };
        assert!(step(&mut ekf, Ingress::Imu(yawing)).is_some());
    }
}
