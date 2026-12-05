use prost::Message;
use serde::{Deserialize, Serialize};

pub const IMU_KEY: &str = "cev/sensors/imu";
pub const GPS_KEY: &str = "cev/sensors/gps/position";
pub const POSE_KEY: &str = "cev/localization/pose";
pub const POSE_WORLD_KEY: &str = "cev/sensors/pose_world";
pub const STATE_KEY: &str = "cev/vehicle/state";
pub const SENSOR_KEY: &str = "cev/sensors/**";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

/// Body-frame specific force and angular rate. REP-103: +X forward, +Y left, +Z up.
/// Gyro is rad/s, accel is m/s². `t` is seconds on the same clock as [`GpsPosition`].
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Imu6 {
    pub t: f64,
    pub gyro: Vec3,
    pub accel: Vec3,
}

/// WGS84 fix. Latitude and longitude are degrees, altitude is meters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct GpsPosition {
    pub t: f64,
    pub lat: f64,
    pub lon: f64,
    pub alt: f64,
}

/// Local ENU meters. `x` is east, `y` is north, `heading` is radians from east toward north.
/// Field names match `pure_pursuit` and `a_star`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Location {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Pose {
    pub location: Location,
    pub heading: f64,
}

#[derive(Debug)]
pub enum DecodeError {
    Proto(&'static str),
    NonFinite,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Proto(what) => write!(f, "bad {what}"),
            DecodeError::NonFinite => write!(f, "non-finite number"),
        }
    }
}

impl std::error::Error for DecodeError {}

fn stamp_ns(t: f64) -> u64 {
    if t.is_finite() && t > 0.0 {
        (t * 1e9) as u64
    } else {
        0
    }
}

fn pose2(pose: &Pose) -> cev_interfaces::Pose2 {
    cev_interfaces::Pose2 {
        position: Some(cev_interfaces::Point2 {
            x: pose.location.x,
            y: pose.location.y,
        }),
        heading: pose.heading,
    }
}

fn header(frame_id: &str) -> cev_interfaces::Header {
    cev_interfaces::Header {
        stamp_ns: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0),
        frame_id: frame_id.into(),
        seq: 0,
    }
}

pub fn encode_imu(imu: &Imu6) -> Vec<u8> {
    cev_interfaces::Imu {
        stamp_ns: stamp_ns(imu.t),
        linear_acceleration: Some(cev_interfaces::Vector3 {
            x: imu.accel.x,
            y: imu.accel.y,
            z: imu.accel.z,
        }),
        angular_velocity: Some(cev_interfaces::Vector3 {
            x: imu.gyro.x,
            y: imu.gyro.y,
            z: imu.gyro.z,
        }),
    }
    .encode_to_vec()
}

pub fn encode_gps(gps: &GpsPosition) -> Vec<u8> {
    cev_interfaces::GpsFix {
        header: Some(cev_interfaces::Header {
            stamp_ns: stamp_ns(gps.t),
            frame_id: "wgs84".into(),
            seq: 0,
        }),
        position: Some(cev_interfaces::GeoPoint {
            latitude_deg: gps.lat,
            longitude_deg: gps.lon,
            altitude_m: Some(gps.alt),
        }),
    }
    .encode_to_vec()
}

pub fn encode_pose(pose: &Pose) -> Vec<u8> {
    cev_interfaces::Pose2Stamped {
        header: Some(header("world")),
        pose: Some(pose2(pose)),
        z_m: Some(0.0),
    }
    .encode_to_vec()
}

/// Lidar mount is not applied. This pose is the rear axle.
pub fn encode_pose_world(pose: &Pose) -> Vec<u8> {
    let half = pose.heading / 2.0;
    cev_interfaces::Transform {
        header: Some(header("world")),
        translation: Some(cev_interfaces::Vector3 {
            x: pose.location.x,
            y: pose.location.y,
            z: 0.0,
        }),
        rotation: Some(cev_interfaces::Quaternion {
            x: 0.0,
            y: 0.0,
            z: half.sin(),
            w: half.cos(),
        }),
    }
    .encode_to_vec()
}

/// Speed and steering stay 0. This filter does not estimate them.
pub fn encode_state(pose: &Pose) -> Vec<u8> {
    cev_interfaces::VehicleState {
        header: Some(header("world")),
        pose: Some(pose2(pose)),
        speed_mps: 0.0,
        steering_rad: 0.0,
    }
    .encode_to_vec()
}

pub fn decode_imu(bytes: &[u8]) -> Result<Imu6, DecodeError> {
    let msg = cev_interfaces::Imu::decode(bytes).map_err(|_| DecodeError::Proto("imu"))?;
    let accel = msg.linear_acceleration.ok_or(DecodeError::Proto("imu accel"))?;
    let gyro = msg.angular_velocity.ok_or(DecodeError::Proto("imu gyro"))?;
    let imu = Imu6 {
        t: msg.stamp_ns as f64 / 1e9,
        gyro: Vec3 { x: gyro.x, y: gyro.y, z: gyro.z },
        accel: Vec3 { x: accel.x, y: accel.y, z: accel.z },
    };
    finite(&[
        imu.t, imu.gyro.x, imu.gyro.y, imu.gyro.z, imu.accel.x, imu.accel.y, imu.accel.z,
    ])?;
    Ok(imu)
}

pub fn decode_gps(bytes: &[u8]) -> Result<GpsPosition, DecodeError> {
    let msg = cev_interfaces::GpsFix::decode(bytes).map_err(|_| DecodeError::Proto("gps"))?;
    let point = msg.position.ok_or(DecodeError::Proto("gps position"))?;
    let gps = GpsPosition {
        t: msg.header.map(|h| h.stamp_ns as f64 / 1e9).unwrap_or(0.0),
        lat: point.latitude_deg,
        lon: point.longitude_deg,
        alt: point.altitude_m.unwrap_or(0.0),
    };
    finite(&[gps.t, gps.lat, gps.lon, gps.alt])?;
    Ok(gps)
}

pub fn decode_pose(bytes: &[u8]) -> Result<Pose, DecodeError> {
    let msg = cev_interfaces::Pose2Stamped::decode(bytes).map_err(|_| DecodeError::Proto("pose"))?;
    let body = msg.pose.ok_or(DecodeError::Proto("pose"))?;
    let point = body.position.ok_or(DecodeError::Proto("pose position"))?;
    let pose = Pose {
        location: Location { x: point.x, y: point.y },
        heading: body.heading,
    };
    finite(&[pose.location.x, pose.location.y, pose.heading])?;
    Ok(pose)
}

fn finite(values: &[f64]) -> Result<(), DecodeError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(DecodeError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn imu() -> Imu6 {
        Imu6 {
            t: 0.01,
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
        }
    }

    fn gps() -> GpsPosition {
        GpsPosition {
            t: 1.0,
            lat: 37.4,
            lon: -122.1,
            alt: 30.0,
        }
    }

    #[test]
    fn pose_matches_pursuit_fields() {
        let pose = Pose {
            location: Location { x: 1.5, y: -2.0 },
            heading: 0.3,
        };
        let round = decode_pose(&encode_pose(&pose)).unwrap();
        assert_relative_eq!(round.location.x, pose.location.x);
        assert_relative_eq!(round.location.y, pose.location.y);
        assert_relative_eq!(round.heading, pose.heading);
    }

    #[test]
    fn imu_and_gps_round_trip() {
        let imu = imu();
        let gps = gps();
        let back_imu = decode_imu(&encode_imu(&imu)).unwrap();
        let back_gps = decode_gps(&encode_gps(&gps)).unwrap();
        assert_relative_eq!(back_imu.t, imu.t);
        assert_eq!(back_imu.gyro, imu.gyro);
        assert_eq!(back_imu.accel, imu.accel);
        assert_relative_eq!(back_gps.lat, gps.lat);
        assert_relative_eq!(back_gps.lon, gps.lon);
        assert_relative_eq!(back_gps.alt, gps.alt);
    }

    #[test]
    fn rejects_bad_bytes_and_non_finite() {
        assert!(decode_imu(b"{").is_err());
        assert!(decode_gps(b"[]").is_err());
        let mut bad = imu();
        bad.accel.x = f64::INFINITY;
        assert!(decode_imu(&encode_imu(&bad)).is_err());
        let mut bad_gps = gps();
        bad_gps.lat = f64::NAN;
        assert!(decode_gps(&encode_gps(&bad_gps)).is_err());
    }
}
