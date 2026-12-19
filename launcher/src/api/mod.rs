mod client;
pub mod endpoints;
mod stream;
pub mod types;
pub use client::{Evaluation, health};
pub use endpoints::encode;
pub use stream::{Feed, Snapshot};
pub use types::Health;
