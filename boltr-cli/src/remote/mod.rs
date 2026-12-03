use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use clap::{parser::ValueSource, ArgAction, ArgMatches, CommandFactory};
use tokio::process::Command;
use tokio::time::timeout;

mod inputs;
#[cfg(feature = "tch")]
pub(crate) use inputs::{input_type, stage_local_fasta};

#[derive(Debug)]
pub struct WorkerExit(pub u8, PathBuf);

impl std::fmt::Display for WorkerExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "worker exited with status {}; diagnostics are in {}",
            self.0,
            self.1.display()
        )
    }
}
impl std::error::Error for WorkerExit {}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

pub fn running_on_worker() -> bool {
    env("BOLTR_RUNPOD_WORKER").as_deref() == Some("1") || env("RUNPOD_POD_ID").is_some()
}

pub fn cuda_device(device: &str) -> Result<String> {
    let device = device.trim().to_ascii_lowercase();
    match device.as_str() {
        "auto" | "gpu" | "cuda" => Ok("cuda".into()),
        _ if device
            .strip_prefix("cuda:")
            .and_then(|s| s.parse::<usize>().ok())
            .is_some() =>
        {
            Ok(device)
        }
        _ => bail!("prediction requires a Runpod CUDA worker; invalid device {device:?}"),
    }
}

fn quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

struct Worker {
    ssh_args: Vec<String>,
    workdir: String,
    binary: String,
    cache: String,
    preflight: Duration,
    upload: Duration,
    predict: Duration,
    download: Duration,
    retries: u32,
}

impl Worker {
    fn from_env() -> Result<Self> {
        let host = env("BOLTR_RUNPOD_HOST").context(
            "set BOLTR_RUNPOD_HOST or source your Runpod connection profile to submit predictions",
        )?;
        let user = env("BOLTR_RUNPOD_USER").unwrap_or_else(|| "root".into());
        ensure!(
            !host.starts_with('-')
                && host
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || ".-_:[]".contains(c)),
            "invalid Runpod SSH host"
        );
        ensure!(
            !user.starts_with('-')
                && user
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)),
            "invalid Runpod SSH user"
        );
        let port: u16 = env("BOLTR_RUNPOD_PORT")
            .as_deref()
            .unwrap_or("22")
            .parse()
            .context("invalid BOLTR_RUNPOD_PORT")?;
        ensure!(port > 0, "invalid SSH port");
        let mut ssh_args = vec![
            "-p".into(),
            port.to_string(),
            "-oBatchMode=yes".into(),
            "-oConnectTimeout=10".into(),
            "-oStrictHostKeyChecking=accept-new".into(),
            "-oServerAliveInterval=15".into(),
            "-oServerAliveCountMax=3".into(),
        ];
        if let Some(key) = env("BOLTR_RUNPOD_KEY") {
            ssh_args.extend(["-oIdentitiesOnly=yes".into(), "-i".into(), key]);
        }
        ssh_args.push(format!("{user}@{host}"));
        let workdir = env("BOLTR_RUNPOD_WORKDIR").unwrap_or_else(|| "/workspace/boltr".into());
        ensure!(
            Path::new(&workdir).is_absolute(),
            "BOLTR_RUNPOD_WORKDIR must be absolute"
        );
        let limit = |name, default| -> Result<Duration> {
            let secs: u64 = env(name)
                .map(|s| s.parse())
                .transpose()
                .with_context(|| format!("invalid {name}"))?
                .unwrap_or(default);
            ensure!(secs > 0, "{name} must be positive");
            Ok(Duration::from_secs(secs))
        };
        Ok(Self {
            ssh_args,
            binary: env("BOLTR_RUNPOD_BOLTR").unwrap_or_else(|| "boltr".into()),
            cache: env("BOLTR_RUNPOD_CACHE").unwrap_or_else(|| format!("{workdir}/cache")),
            workdir,
            preflight: limit("BOLTR_RUNPOD_PREFLIGHT_TIMEOUT_SECS", 45)?,
            upload: limit("BOLTR_RUNPOD_UPLOAD_TIMEOUT_SECS", 300)?,
            predict: limit("BOLTR_RUNPOD_PREDICT_TIMEOUT_SECS", 21600)?,
            download: limit("BOLTR_RUNPOD_DOWNLOAD_TIMEOUT_SECS", 300)?,
            retries: env("BOLTR_RUNPOD_TRANSFER_RETRIES")
                .map(|s| s.parse())
                .transpose()
                .context("invalid transfer retry count")?
                .unwrap_or(1),
        })
    }

    fn ssh(&self, script: &str) -> Command {
        let mut command = Command::new("ssh");
        command
            .args(&self.ssh_args)
            .arg(script)
            .kill_on_drop(true)
            .stdin(Stdio::null());
        command
    }

    async fn run(
        &self,
        operation: &str,
        command: &mut Command,
        limit: Duration,
    ) -> Result<ExitStatus> {
        timeout(limit, command.status())
            .await
            .with_context(|| format!("{operation} timed out"))?
            .with_context(|| format!("{operation}: execute ssh"))
    }

    async fn check(&self, operation: &str, script: &str, limit: Duration) -> Result<()> {
        let status = self.run(operation, &mut self.ssh(script), limit).await?;
        ensure!(status.success(), "{operation} failed ({status})");
        Ok(())
    }

    async fn doctor(&self, json: bool, device: &str) -> Result<()> {
        let cmd = format!(
            "cd {} && {} doctor {} --require-device {}",
            quote(&self.workdir),
            quote(&self.binary),
            if json { "--json" } else { "" },
            quote(device)
        );
        self.check("remote CUDA preflight", &cmd, self.preflight)
            .await
    }

    fn job_dir(&self, id: &str) -> Result<String> {
        ensure!(
            id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid BoltR job id"
        );
        Ok(format!("{}/jobs/{id}", self.workdir))
    }

    async fn transfer(
        &self,
        operation: &str,
        script: &str,
        path: &Path,
        upload: bool,
    ) -> Result<()> {
        for attempt in 0..=self.retries {
            let mut command = self.ssh(script);
            let limit = if upload {
                command.stdin(File::open(path)?);
                self.upload
            } else {
                command.stdout(File::create(path)?);
                self.download
            };
            let result = self
                .run(operation, &mut command, limit)
                .await
                .and_then(|status| {
                    ensure!(status.success(), "{operation} failed ({status})");
                    Ok(())
                });
            if attempt == self.retries || result.is_ok() {
                return result;
            }
            eprintln!("Retrying {operation}: {}", result.unwrap_err());
        }
        unreachable!()
    }

    async fn fetch(&self, id: &str, output: &Path) -> Result<()> {
        let dest = output_parent(output)?;
        let job = quote(&self.job_dir(id)?);
        let exit = timeout(
            self.preflight,
            self.ssh(&format!("cd {job} && cat exit.code")).output(),
        )
        .await
        .context("read job status timed out")??;
        ensure!(
            exit.status.success(),
            "job {id} has no completion status yet; retry boltr fetch after the worker finishes"
        );
        let code: u8 = std::str::from_utf8(&exit.stdout)?
            .trim()
            .parse()
            .context("invalid worker exit receipt")?;
        let archive = tempfile::NamedTempFile::new_in(&dest)?;
        self.transfer(
            "download",
            &format!("cd {job}/output && tar -cf - ."),
            archive.path(),
            false,
        )
        .await?;
        let staging = tempfile::tempdir_in(&dest)?;
        let mut result = tar::Archive::new(File::open(archive.path())?);
        for entry in result.entries()? {
            let mut entry = entry?;
            let path = entry.path()?;
            ensure!(
                path.components()
                    .all(|part| matches!(part, Component::Normal(_) | Component::CurDir)),
                "invalid worker artifact path"
            );
            let kind = entry.header().entry_type();
            ensure!(
                kind.is_dir() || kind.is_file(),
                "unexpected worker artifact type at {}",
                path.display()
            );
            ensure!(
                entry.unpack_in(staging.path())?,
                "invalid worker archive entry"
            );
        }
        // A single same-filesystem rename publishes the result only after a complete transfer.
        fs::rename(staging.path(), output)
            .with_context(|| format!("publish outputs to {}", output.display()))?;
        eprintln!("Fetched job {id} into {}", output.display());
        if code != 0 {
            return Err(WorkerExit(code, output.to_owned()).into());
        }
        Ok(())
    }
}

fn output_parent(output: &Path) -> Result<PathBuf> {
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    match fs::symlink_metadata(output) {
        Ok(metadata) => ensure!(
            metadata.is_dir() && fs::read_dir(output)?.next().is_none(),
            "output must be a new or empty directory: {}",
            output.display()
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
    }
    Ok(parent.to_owned())
}

pub async fn doctor(json: bool, device: Option<&str>) -> Result<()> {
    Worker::from_env()?
        .doctor(json, &cuda_device(device.unwrap_or("cuda"))?)
        .await
}

pub async fn fetch(id: &str, output: &Path) -> Result<()> {
    Worker::from_env()?.fetch(id, output).await
}

fn worker_options(matches: &ArgMatches, worker: &Worker, device: &str) -> Result<Vec<String>> {
    let cli = crate::Cli::command();
    let predict = cli
        .find_subcommand("predict")
        .context("missing predict schema")?;
    let mut options = vec![
        format!("--device={device}"),
        format!(
            "--cache-dir={}",
            matches
                .get_one::<PathBuf>("cache_dir")
                .map_or_else(|| worker.cache.clone(), |p| p.display().to_string())
        ),
    ];
    for arg in predict.get_arguments() {
        let id = arg.get_id().as_str();
        if matches.value_source(id) != Some(ValueSource::CommandLine)
            || matches!(
                id,
                "input" | "output" | "device" | "cache_dir" | "extra_mols_dir" | "constraints_dir"
            )
        {
            continue;
        }
        let long = arg
            .get_long()
            .context("unsupported positional prediction argument")?;
        if matches!(arg.get_action(), ArgAction::SetTrue) {
            options.push(format!("--{long}"));
        } else if let Some(values) = matches.get_raw(id) {
            for value in values {
                options.push(format!(
                    "--{long}={}",
                    value.to_str().context("worker arguments require UTF-8")?
                ));
            }
        }
    }
    Ok(options)
}

pub async fn submit(
    matches: &ArgMatches,
    options: &crate::PredictOptions,
    device: &str,
    auto_requested: bool,
) -> Result<()> {
    let output = Path::new(&options.output);
    let worker = Worker::from_env()?;
    output_parent(output)?;
    let id = format!("{:032x}", rand::random::<u128>());
    let job = worker.job_dir(&id)?;
    let mut flags = worker_options(matches, &worker, device)?;
    let staging = tempfile::tempdir()?;
    let items = inputs::stage(options, staging.path(), &job, &mut flags)?;
    let flags = flags.iter().map(|s| quote(s)).collect::<Vec<_>>().join(" ");
    let mut script = File::create(staging.path().join("run.sh"))?;
    writeln!(script, "set -e\ncd {}", quote(&worker.workdir))?;
    writeln!(
        script,
        "export BOLTR_RUNPOD_AUTO_DEVICE={}",
        u8::from(auto_requested)
    )?;
    if env("BOLTR_EVAL_RAW_SAMPLES").as_deref() == Some("1") {
        writeln!(script, "export BOLTR_EVAL_RAW_SAMPLES=1")?;
    }
    for (yaml, subdir) in items {
        let yaml = Path::new(&job).join("input").join(yaml);
        let out = Path::new(&job).join("output").join(subdir);
        writeln!(
            script,
            "BOLTR_RUNPOD_WORKER=1 BOLTR_DEVICE={} {} predict {} --output {} {flags}",
            quote(device),
            quote(&worker.binary),
            quote(yaml.to_str().context("input filename requires UTF-8")?),
            quote(out.to_str().context("output filename requires UTF-8")?)
        )?;
    }
    worker.doctor(true, device).await?;
    let archive = tempfile::NamedTempFile::new()?;
    let mut tar = tar::Builder::new(archive.reopen()?);
    tar.append_dir_all(".", staging.path())?;
    tar.finish()?;
    let qjob = quote(&job);
    worker
        .check(
            "create job",
            &format!(
                "umask 077 && mkdir -p {}/jobs && mkdir {qjob} && mkdir {qjob}/output {qjob}/input",
                quote(&worker.workdir)
            ),
            worker.preflight,
        )
        .await?;
    eprintln!(
        "BoltR job {id}\nRetrieve this job with: boltr fetch {id} --output {}",
        output.display()
    );
    worker
        .transfer(
            "upload",
            &format!("cd {qjob}/input && tar --no-same-owner --no-same-permissions -xf -"),
            archive.path(),
            true,
        )
        .await?;
    // A detached runner publishes its exit code only after every output has been closed.
    let runner = format!(
        r#"timeout -k 10 {} sh input/run.sh > output/worker.log 2>&1
rc=$?
printf '%s\n' "$rc" > exit.tmp && mv exit.tmp exit.code"#,
        worker.predict.as_secs()
    );
    let start = format!(
        "cd {qjob} && touch output/worker.log && (nohup sh -c {} </dev/null >/dev/null 2>&1 &)",
        quote(&runner)
    );
    worker
        .check("launch prediction", &start, worker.preflight)
        .await?;
    let follow = format!(
        r#"cd {qjob} || exit 1
(while [ ! -f exit.code ]; do sleep 1; done) & monitor=$!
tail -n +1 --pid="$monitor" -f output/worker.log
wait "$monitor""#
    );
    worker
        .check(
            "follow worker log",
            &follow,
            worker.predict.saturating_add(Duration::from_secs(30)),
        )
        .await?;
    worker.fetch(&id, output).await
}
