use serde::{Deserialize, Serialize};

pub const IMU_KEY: &str = "cev/sensors/imu";
pub const GPS_KEY: &str = "cev/sensors/gps/position";
pub const POSE_KEY: &str = "cev/localization/pose";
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
    Json(serde_json::Error),
    NonFinite,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Json(err) => write!(f, "{err}"),
            DecodeError::NonFinite => write!(f, "non-finite number"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub fn encode_imu(imu: &Imu6) -> Result<Vec<u8>, serde_json::Error> {
    serde_json::to_vec(imu)
}

pub fn encode_gps(gps: &GpsPosition) -> Result<Vec<u8>, serde_json::Error> {
    serde_json::to_vec(gps)
}

pub fn encode_pose(pose: &Pose) -> Result<Vec<u8>, serde_json::Error> {
    serde_json::to_vec(pose)
}

pub fn decode_imu(bytes: &[u8]) -> Result<Imu6, DecodeError> {
    let imu: Imu6 = serde_json::from_slice(bytes).map_err(DecodeError::Json)?;
    finite(&[
        imu.t,
        imu.gyro.x,
        imu.gyro.y,
        imu.gyro.z,
        imu.accel.x,
        imu.accel.y,
        imu.accel.z,
    ])?;
    Ok(imu)
}

pub fn decode_gps(bytes: &[u8]) -> Result<GpsPosition, DecodeError> {
    let gps: GpsPosition = serde_json::from_slice(bytes).map_err(DecodeError::Json)?;
    finite(&[gps.t, gps.lat, gps.lon, gps.alt])?;
    Ok(gps)
}

pub fn decode_pose(bytes: &[u8]) -> Result<Pose, DecodeError> {
    let pose: Pose = serde_json::from_slice(bytes).map_err(DecodeError::Json)?;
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

    /// Same private field names as `pure_pursuit::loc::Pose`.
    #[derive(Debug, Deserialize)]
    struct PursuitLocation {
        x: f64,
        y: f64,
    }

    #[derive(Debug, Deserialize)]
    struct PursuitPose {
        location: PursuitLocation,
        heading: f64,
    }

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
        let bytes = encode_pose(&pose).unwrap();
        let pursuit: PursuitPose = serde_json::from_slice(&bytes).unwrap();
        assert_relative_eq!(pursuit.location.x, 1.5);
        assert_relative_eq!(pursuit.location.y, -2.0);
        assert_relative_eq!(pursuit.heading, 0.3);
        let round = decode_pose(&bytes).unwrap();
        assert_relative_eq!(round.location.x, pose.location.x);
        assert_relative_eq!(round.location.y, pose.location.y);
        assert_relative_eq!(round.heading, pose.heading);
    }

    #[test]
    fn imu_and_gps_round_trip() {
        let imu_bytes = encode_imu(&imu()).unwrap();
        let gps_bytes = encode_gps(&gps()).unwrap();
        assert_eq!(decode_imu(&imu_bytes).unwrap(), imu());
        assert_eq!(decode_gps(&gps_bytes).unwrap(), gps());
    }

    #[test]
    fn rejects_bad_json_and_non_finite() {
        assert!(decode_imu(b"{").is_err());
        assert!(decode_gps(b"[]").is_err());
        let overflow = br#"{"t":1e309,"gyro":{"x":0,"y":0,"z":0},"accel":{"x":0,"y":0,"z":0}}"#;
        assert!(decode_imu(overflow).is_err());
        let overflow_gps = br#"{"t":0,"lat":1e309,"lon":0,"alt":0}"#;
        assert!(decode_gps(overflow_gps).is_err());
    }
}
