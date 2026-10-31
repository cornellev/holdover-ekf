#![recursion_limit = "512"] // zenoh's Wait/Resolve chains overflow the default 128

use zenoh::Wait;

fn main() -> anyhow::Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let session = zenoh::open(zenoh::Config::default())
        .wait()
        .map_err(|err| anyhow::anyhow!("{err}"))?;
    holdover_ekf::bus::run(&session)
}
