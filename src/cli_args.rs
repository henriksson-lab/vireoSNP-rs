//! Small helpers shared by the command-line programs.

use std::io::{self, Write};

/// Split long value options once, rejecting attached values on switches.
pub(crate) fn split_equals(args: &[String]) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        match arg.split_once('=') {
            Some((option, value)) if option.starts_with("--") => {
                if matches!(
                    option,
                    "--noPlot"
                        | "--noHomoAlt"
                        | "--noDoublet"
                        | "--forceLearnGT"
                        | "--ASEmode"
                        | "--callAmbientRNAs"
                        | "--noregionFile"
                        | "--shuffle"
                ) {
                    return Err(arg.clone());
                }
                out.push(option.to_string());
                out.push(value.to_string());
            }
            _ => out.push(arg.clone()),
        }
    }
    Ok(out)
}

pub(crate) fn missing(text: &str) -> bool {
    text.is_empty()
        || text.starts_with("--")
        || text
            .strip_prefix('-')
            .is_some_and(|s| s.starts_with(char::is_alphabetic))
}

/// The value following the option at `args[*index]`, moving `index` onto it.
pub(crate) fn value(args: &[String], index: &mut usize) -> Result<String, String> {
    let option = &args[*index];
    *index += 1;
    args.get(*index)
        .filter(|text| !missing(text))
        .cloned()
        .ok_or_else(|| format!("missing value for option {option}"))
}

/// Like [`value`], converted to the wanted type.
pub(crate) fn parsed<T: std::str::FromStr>(
    args: &[String],
    index: &mut usize,
) -> Result<T, String> {
    let option = &args[*index];
    let text = value(args, index)?;
    text.parse()
        .map_err(|_| format!("invalid value {text} for option {option}"))
}

pub(crate) fn warning(message: &str) {
    let _ = writeln!(io::stderr(), "Warning: {message}");
}

/// Run a program: show help on request, and end with status 1 after an error.
pub(crate) fn run_program(
    name: &str,
    usage: &str,
    run: impl FnOnce(&[String]) -> Result<(), String>,
) {
    let result = (|| {
        let args = std::env::args_os()
            .skip(1)
            .map(|arg| {
                arg.into_string()
                    .map_err(|_| "arguments must be valid UTF-8".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        if args.is_empty() {
            let _ = writeln!(
                io::stdout(),
                "Welcome to {name} v{}!\n\nuse -h or --help for help on argument.",
                env!("CARGO_PKG_VERSION")
            );
            std::process::exit(1);
        }
        if args.iter().any(|a| a == "-h" || a == "--help") {
            let mut out = io::stdout().lock();
            return writeln!(out, "{usage}")
                .and_then(|_| out.flush())
                .map_err(|e| e.to_string());
        }
        run(&args)
    })();
    if let Err(message) = result {
        let _ = writeln!(io::stderr(), "Error: {message}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attached_switch_values_and_missing_values_are_errors() {
        assert!(split_equals(&["--noPlot=--noDoublet".into()]).is_err());
        assert_eq!(
            split_equals(&["--outFile=x=y".into()]).unwrap(),
            ["--outFile", "x=y"]
        );
        for next in ["", "--noPlot", "-i"] {
            assert!(value(&["-o".into(), next.into()], &mut 0).is_err());
        }
    }
}
