//! Incremental previews of Minecraft Anvil region sets.
//!
//! A session keeps the region files and a bounded column cache open and
//! produces mesh batches for requested spatial chunks on demand. The first use
//! of every texture addresses a pack-wide atlas, so batches stay valid as new
//! chunks enter and leave the preview.

mod atlas;
mod chunk;
mod mesh;
mod records;
mod session;

pub use atlas::PackAtlas;
pub use records::RegionSource;
pub use session::{RegionSession, RegionSessionOptions, RegionStep};
