//! Gravitational Lensing 2D Visualization
//!
//! A standalone application that demonstrates gravitational lensing effects
//! by showing light ray trajectories around a black hole in 2D.
//!
//! Controls:
//! - Middle mouse + drag: Pan the view
//! - Mouse wheel: Zoom in/out  
//! - Space: Add a new light ray
//! - C: Clear all rays
//! - ESC: Exit

// Include the lensing module
#[path = "../lensing.rs"]
mod lensing;

use pollster;

fn main() -> anyhow::Result<()> {
    println!("🌌 Gravitational Lensing 2D Visualization");
    println!();
    println!("Controls:");
    println!("  Middle mouse + drag: Pan the view");
    println!("  Mouse wheel: Zoom in/out");
    println!("  Space: Add a new light ray");
    println!("  C: Clear all rays");
    println!("  ESC: Exit");
    println!();
    
    pollster::block_on(lensing::run())
}
