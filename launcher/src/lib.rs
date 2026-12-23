//! Desktop-independent engine control, telemetry, and evaluation.
pub mod api;
pub mod benchmark;
pub mod core;
pub mod i18n;
pub mod platform;
pub mod telemetry;

pub use api::{Health, health};
pub use core::{
    config, parameters,
    process::{Service, tail},
    recommend,
};
