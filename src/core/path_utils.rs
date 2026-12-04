use std::env;
use std::path::PathBuf;

/// Returns the path to the 'models' directory relative to the executable's location.
pub fn get_models_dir() -> PathBuf {
    let mut path = env::current_exe()
        .expect("Failed to get current executable path")
        .parent()
        .expect("Failed to get executable directory")
        .to_path_buf();
    
    path.push("models");
    path
}
