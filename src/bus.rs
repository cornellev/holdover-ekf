use zenoh::Wait;
use zenoh::bytes::Encoding;

use crate::ekf::estimator::{EKF, Tuning};
use crate::node::{Ingress, step};
use crate::wire::{GPS_KEY, IMU_KEY, POSE_KEY, SENSOR_KEY, decode_gps, decode_imu, encode_pose};

/// Zenoh's error is `Box<dyn Error>`, which does not convert into `anyhow::Error`.
fn ze(err: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{err}")
}

/// Subscribe to `cev/sensors/**`, run the filter, publish `cev/localization/pose`.
/// Blocks until the session closes.
pub fn run(session: &zenoh::Session) -> anyhow::Result<()> {
    let subscriber = session.declare_subscriber(SENSOR_KEY).wait().map_err(ze)?;
    let pose = session.declare_publisher(POSE_KEY).wait().map_err(ze)?;
    let mut ekf = EKF::new(Tuning::default());
    tracing::info!(imu = IMU_KEY, gps = GPS_KEY, pose = POSE_KEY, "listening");

    let mut published = 0u64;
    loop {
        let sample = subscriber.recv().map_err(ze)?;
        let key = sample.key_expr().as_str();
        let payload = sample.payload().to_bytes();
        let ingress = if key == IMU_KEY {
            match decode_imu(&payload) {
                Ok(imu) => Ingress::Imu(imu),
                Err(err) => {
                    tracing::warn!(%err, key, "dropping imu");
                    continue;
                }
            }
        } else if key == GPS_KEY {
            match decode_gps(&payload) {
                Ok(gps) => Ingress::Gps(gps),
                Err(err) => {
                    tracing::warn!(%err, key, "dropping gps");
                    continue;
                }
            }
        } else {
            continue;
        };

        let Some(pose_msg) = step(&mut ekf, ingress) else {
            continue;
        };
        let bytes = match encode_pose(&pose_msg) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(%err, "dropping pose");
                continue;
            }
        };
        published += 1;
        if published == 1 || published % 100 == 0 {
            tracing::info!(
                east = pose_msg.location.x,
                north = pose_msg.location.y,
                heading = pose_msg.heading,
                "pose"
            );
        }
        pose.put(bytes)
            .encoding(Encoding::APPLICATION_JSON)
            .wait()
            .map_err(ze)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::{GpsPosition, Imu6, Vec3, encode_gps, encode_imu};
    use approx::assert_relative_eq;
    use map_3d::{Ellipsoid, enu2geodetic};
    use std::f64::consts::FRAC_PI_2;
    use std::time::{Duration, Instant};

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

    fn listen_config(endpoint: &str) -> zenoh::Config {
        let mut config = zenoh::Config::default();
        config
            .insert_json5("scouting/multicast/enabled", "false")
            .unwrap();
        config
            .insert_json5("listen/endpoints", &format!("[\"{endpoint}\"]"))
            .unwrap();
        config.insert_json5("connect/endpoints", "[]").unwrap();
        config
    }

    fn connect_config(endpoint: &str) -> zenoh::Config {
        let mut config = zenoh::Config::default();
        config.insert_json5("mode", r#""client""#).unwrap();
        config
            .insert_json5("scouting/multicast/enabled", "false")
            .unwrap();
        config
            .insert_json5("connect/endpoints", &format!("[\"{endpoint}\"]"))
            .unwrap();
        config
    }

    /// `tcp/127.0.0.1:0` binds, but the stable session API cannot report that
    /// loopback port back. Take a free port, drop the socket, let zenoh bind it.
    /// shortcut: the port can be stolen before zenoh binds it, rerun the test.
    fn free_tcp() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        format!("tcp/127.0.0.1:{port}")
    }

    #[test]
    fn pose_crosses_the_session() {
        let endpoint = free_tcp();
        let node = zenoh::open(listen_config(&endpoint)).wait().unwrap();
        let (err_tx, err_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            if let Err(err) = run(&node) {
                let _ = err_tx.send(err.to_string());
            }
        });

        let client = zenoh::open(connect_config(&endpoint)).wait().unwrap();
        let pose_sub = client.declare_subscriber(POSE_KEY).wait().unwrap();
        let imu_pub = client.declare_publisher(IMU_KEY).wait().unwrap();
        let gps_pub = client.declare_publisher(GPS_KEY).wait().unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        while !imu_pub.matching_status().wait().unwrap().matching() {
            if let Ok(err) = err_rx.try_recv() {
                panic!("node exited: {err}");
            }
            assert!(Instant::now() < deadline, "filter never subscribed");
            std::thread::sleep(Duration::from_millis(20));
        }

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
        gps_pub
            .put(encode_gps(&fix(0.0, 0.0, 0.0)).unwrap())
            .encoding(Encoding::APPLICATION_JSON)
            .wait()
            .unwrap();
        imu_pub
            .put(encode_imu(&imu).unwrap())
            .encoding(Encoding::APPLICATION_JSON)
            .wait()
            .unwrap();
        gps_pub
            .put(encode_gps(&fix(1.2, 0.0, 12.0)).unwrap())
            .encoding(Encoding::APPLICATION_JSON)
            .wait()
            .unwrap();

        let sample = pose_sub
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .expect("no pose");
        let pose = crate::wire::decode_pose(&sample.payload().to_bytes()).unwrap();
        assert_relative_eq!(pose.location.x, 0.0, epsilon = 1e-2);
        assert_relative_eq!(pose.location.y, 12.0, epsilon = 1e-2);
        assert_relative_eq!(pose.heading, FRAC_PI_2, epsilon = 1e-3);
    }
}
