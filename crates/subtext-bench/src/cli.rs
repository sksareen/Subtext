//! Command line. Plain `std` argument parsing.
//!
//! ```text
//! subtext-bench run --manifest PATH --backend NAME [--limit N] [--out FILE] [--quick]
//! subtext-bench translate --pairs PATH --backend hymt2|nllb [--limit N] [--out FILE]
//! subtext-bench compare BASE.json NEW.json [--thresholds PATH]
//! subtext-bench render SCORECARD.json
//! subtext-bench make-golden --out DIR
//! ```
//! Exit codes: 0 success, 1 regression found by `compare`, 2 usage or runtime error.

use crate::compare::{compare, Thresholds};
use crate::golden::make_golden;
use crate::manifest::Manifest;
use crate::runner::{run_manifest, BACKENDS};
use crate::scorecard::{git_sha, Scorecard};
use std::collections::HashMap;
use subtext_core::{Error, Result};

const USAGE: &str = "usage:
  subtext-bench run --manifest PATH --backend NAME [--limit N] [--out FILE] [--quick]
  subtext-bench translate --pairs PATH --backend hymt2|nllb [--limit N] [--out FILE]   (text-only chrF eval)
  subtext-bench compare BASE.json NEW.json [--thresholds PATH]   (default bench/thresholds.json)
  subtext-bench render SCORECARD.json
  subtext-bench make-golden --out DIR";

struct Args {
    positional: Vec<String>,
    options: HashMap<String, String>,
    flags: Vec<String>,
}

fn parse(args: &[String], value_opts: &[&str], flag_opts: &[&str]) -> Result<Args> {
    let mut a = Args {
        positional: vec![],
        options: HashMap::new(),
        flags: vec![],
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if let Some(name) = arg.strip_prefix("--") {
            if flag_opts.contains(&name) {
                a.flags.push(name.to_string());
            } else if value_opts.contains(&name) {
                let v = it
                    .next()
                    .ok_or_else(|| Error::Config(format!("--{name} needs a value")))?;
                a.options.insert(name.to_string(), v.clone());
            } else {
                return Err(Error::Config(format!("unknown option --{name}")));
            }
        } else {
            a.positional.push(arg.clone());
        }
    }
    Ok(a)
}

impl Args {
    fn require(&self, name: &str) -> Result<&str> {
        self.options
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| Error::Config(format!("--{name} is required")))
    }
    fn flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name)
    }
}

/// Runs the CLI and returns the process exit code.
pub fn run(args: &[String]) -> i32 {
    match dispatch(args) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}\n\n{USAGE}");
            2
        }
    }
}

fn dispatch(args: &[String]) -> Result<i32> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(Error::Config("missing command".into()));
    };
    match cmd.as_str() {
        "run" => cmd_run(rest),
        "compare" => cmd_compare(rest),
        "translate" => cmd_translate(rest),
        "render" => {
            let a = parse(rest, &[], &[])?;
            let path = a
                .positional
                .first()
                .ok_or_else(|| Error::Config("render needs a scorecard path".into()))?;
            print!("{}", Scorecard::load(path)?.to_markdown());
            Ok(0)
        }
        "make-golden" => {
            let a = parse(rest, &["out"], &[])?;
            let out = a.require("out")?;
            let clips = make_golden(std::path::Path::new(out))?;
            eprintln!("wrote {} golden clips and manifest.jsonl to {out}", clips.len());
            Ok(0)
        }
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(0)
        }
        other => Err(Error::Config(format!("unknown command '{other}'"))),
    }
}

fn cmd_run(args: &[String]) -> Result<i32> {
    let a = parse(args, &["manifest", "backend", "limit", "out"], &["quick"])?;
    let manifest_path = a.require("manifest")?;
    let backend = a.require("backend")?;
    if !BACKENDS.contains(&backend) {
        return Err(Error::Config(format!(
            "unknown backend '{backend}' (available: {})",
            BACKENDS.join(", ")
        )));
    }
    let limit = a
        .options
        .get("limit")
        .map(|v| {
            v.parse::<usize>()
                .map_err(|_| Error::Config(format!("--limit expects a number, got '{v}'")))
        })
        .transpose()?;
    let quick = a.flag("quick");
    let manifest = Manifest::load(manifest_path)?;
    let results = run_manifest(&manifest, backend, limit, |i, clip| {
        if !quick {
            eprintln!("[{}/{}] {}", i + 1, manifest.clips.len(), clip.id);
        }
    })?;
    let card = Scorecard::build(&results, backend, manifest_path, git_sha());
    if let Some(out) = a.options.get("out") {
        card.save(out)?;
    }
    if quick {
        println!("{}", card.quick_line());
    } else {
        print!("{}", card.to_markdown());
        println!("\n{}", card.quick_line());
    }
    Ok(0)
}

fn cmd_translate(args: &[String]) -> Result<i32> {
    let a = parse(args, &["pairs", "backend", "limit", "out"], &[])?;
    let limit = a
        .options
        .get("limit")
        .map(|v| {
            v.parse::<usize>()
                .map_err(|_| Error::Config(format!("--limit expects a number, got '{v}'")))
        })
        .transpose()?;
    let card = crate::translate::run_translate(
        a.require("pairs")?,
        a.require("backend")?,
        limit,
        a.options.get("out").map(String::as_str),
    )?;
    print!("{}", crate::translate::report(&card));
    Ok(0)
}

fn cmd_compare(args: &[String]) -> Result<i32> {
    let a = parse(args, &["thresholds"], &[])?;
    let [base, new] = a.positional.as_slice() else {
        return Err(Error::Config("compare needs BASE.json and NEW.json".into()));
    };
    let thresholds = Thresholds::load(
        a.options
            .get("thresholds")
            .map(String::as_str)
            .unwrap_or("bench/thresholds.json"),
    )?;
    let result = compare(&Scorecard::load(base)?, &Scorecard::load(new)?, &thresholds);
    print!("{}", result.report());
    Ok(if result.regressions().is_empty() { 0 } else { 1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_options_and_flags() {
        let a = parse(&s(&["--manifest", "m", "--quick", "pos"]), &["manifest"], &["quick"]).unwrap();
        assert_eq!(a.require("manifest").unwrap(), "m");
        assert!(a.flag("quick"));
        assert_eq!(a.positional, ["pos"]);
        assert!(parse(&s(&["--bogus"]), &[], &[]).is_err());
        assert!(parse(&s(&["--manifest"]), &["manifest"], &[]).is_err());
    }

    #[test]
    fn bad_usage_exits_2() {
        assert_eq!(run(&s(&[])), 2);
        assert_eq!(run(&s(&["run", "--manifest", "x", "--backend", "nope"])), 2);
        assert_eq!(run(&s(&["run", "--manifest", "/no/such", "--backend", "fake"])), 2);
    }
}
