//! Small helpers shared by the command-line programs.

/// Split `--option=value` into two arguments, as Python's optparse accepts both.
pub(crate) fn split_equals(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    for arg in args {
        match arg.split_once('=') {
            Some((option, value)) if option.starts_with("--") => {
                out.push(option.to_string());
                out.push(value.to_string());
            }
            _ => out.push(arg.clone()),
        }
    }
    out
}

/// The value following the option at `args[*index]`, moving `index` onto it.
pub(crate) fn value(args: &[String], index: &mut usize) -> Result<String, String> {
    let option = &args[*index];
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| format!("missing value for option {option}"))
}

/// Like [`value`], converted to the wanted type.
pub(crate) fn parsed<T: std::str::FromStr>(
    args: &[String],
    index: &mut usize,
) -> Result<T, String> {
    let option = args[*index].clone();
    let text = value(args, index)?;
    text.parse()
        .map_err(|_| format!("invalid value {text} for option {option}"))
}

/// Run a program: show help on request, and end with status 1 after an error.
pub(crate) fn run_program(
    name: &str,
    usage: &str,
    run: impl FnOnce(&[String]) -> Result<(), String>,
) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        println!("Welcome to {name} v{}!\n", env!("CARGO_PKG_VERSION"));
        println!("use -h or --help for help on argument.");
        std::process::exit(1);
    }
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{usage}");
        return;
    }
    if let Err(message) = run(&split_equals(&args)) {
        eprintln!("Error: {message}");
        std::process::exit(1);
    }
}
