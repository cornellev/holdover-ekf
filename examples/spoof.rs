#![recursion_limit = "512"] // zenoh's Wait/Resolve chains overflow the default 128

//! Publish 20 s of planar IMU and GPS on the live keys. Does not run the filter.
//! Kinematics match `examples/sim.rs` with the noise and bias left out.

use std::thread;
use std::time::{Duration, Instant};

use holdover_ekf::ekf::model::wrap_pi;
use holdover_ekf::wire::{GPS_KEY, GpsPosition, IMU_KEY, Imu6, Vec3, encode_gps, encode_imu};
use map_3d::{Ellipsoid, enu2geodetic};
use zenoh::Wait;
use zenoh::bytes::Encoding;

const LAT0: f64 = 37.4;
const LON0: f64 = -122.1;
const ALT0: f64 = 30.0;

const DT: f64 = 0.01;
const GPS_EVERY: usize = 10;
const T_END: f64 = 20.0;
const V: f64 = 10.0;

fn yaw_rate(t: f64) -> f64 {
    0.1 * (std::f64::consts::TAU * t / 60.0).sin()
}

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

fn ze(err: impl std::fmt::Display) -> anyhow::Error {
    anyhow::anyhow!("{err}")
}

fn main() -> anyhow::Result<()> {
    let session = zenoh::open(zenoh::Config::default()).wait().map_err(ze)?;
    let imu_pub = session.declare_publisher(IMU_KEY).wait().map_err(ze)?;
    let gps_pub = session.declare_publisher(GPS_KEY).wait().map_err(ze)?;

    println!("waiting for a subscriber on {IMU_KEY}");
    let deadline = Instant::now() + Duration::from_secs(30);
    while !imu_pub.matching_status().wait().map_err(ze)?.matching() {
        if Instant::now() > deadline {
            anyhow::bail!("no subscriber on {IMU_KEY}; start `cargo run` first");
        }
        thread::sleep(Duration::from_millis(50));
    }

    let mut east: f64 = 0.0;
    let mut north: f64 = 0.0;
    let mut yaw: f64 = 0.0;
    let n_steps = (T_END / DT) as usize;
    let mut n_gps = 0usize;

    for k in 0..n_steps {
        let t = k as f64 * DT;
        let omega = yaw_rate(t);
        if k > 0 {
            let (s, c) = yaw.sin_cos();
            east += V * c * DT;
            north += V * s * DT;
            yaw = wrap_pi(yaw + omega * DT);
        }

        let imu = Imu6 {
            t,
            gyro: Vec3 {
                x: 0.0,
                y: 0.0,
                z: omega,
            },
            accel: Vec3 {
                x: 0.0,
                y: V * omega,
                z: 9.81,
            },
        };
        imu_pub
            .put(encode_imu(&imu)?)
            .encoding(Encoding::APPLICATION_JSON)
            .wait()
            .map_err(ze)?;

        if k % GPS_EVERY == 0 {
            gps_pub
                .put(encode_gps(&fix(t, east, north))?)
                .encoding(Encoding::APPLICATION_JSON)
                .wait()
                .map_err(ze)?;
            n_gps += 1;
        }
    }

    println!("published {n_steps} imu and {n_gps} gps samples over {T_END:.0} s of track");
    Ok(())
}
