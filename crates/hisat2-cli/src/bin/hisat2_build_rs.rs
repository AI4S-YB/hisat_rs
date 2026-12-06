use hisat2_cli::builder_cli::{
    BUILDER_USAGE, BuilderCliAction, parse_builder_args, render_build_summary, run_builder, version,
};
use std::process::ExitCode;

fn main() -> ExitCode {
    match parse_builder_args(std::env::args_os()) {
        Ok(BuilderCliAction::Help) => {
            print!("{BUILDER_USAGE}");
            ExitCode::SUCCESS
        }
        Ok(BuilderCliAction::Version) => {
            print!("{}", version());
            ExitCode::SUCCESS
        }
        Ok(BuilderCliAction::Build(options)) => {
            if !options.quiet {
                eprint!("{}", render_build_summary(&options));
            }
            match run_builder(&options) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("hisat2-build-rs: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Err(error) => {
            eprintln!("hisat2-build-rs: {error}");
            eprint!("{BUILDER_USAGE}");
            ExitCode::FAILURE
        }
    }
}
