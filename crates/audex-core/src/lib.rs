#![deny(unsafe_code)]

//! Pure domain logic, configuration, versioned migrations, storage helpers,
//! cache management, and adapter port traits for Audex.

pub mod cache;
pub mod catalog;
pub mod config;
pub(crate) mod fs_util;
pub mod hardware;
pub mod migrations;
pub mod pipeline;
pub mod ports;
pub mod storage;
