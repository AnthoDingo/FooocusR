use std::fs;
use std::path::PathBuf;
use anyhow::Context;
use crate::core::config::{Config, DeviceType};
use crate::core::path_utils::get_models_dir;

pub const CONFIG_FILE: &str = "config.json";

pub fn load_or_create_config() -> anyhow::Result<Config> {
    let path = PathBuf::from(CONFIG_FILE);

    if path.exists() {
        let content = fs::read_to_string(&path).context("Failed to read config file")?;
        let config: Config = serde_json::from_str(&content).context("Failed to parse config file")?;
        println!("Loaded configuration from {}", CONFIG_FILE);
        return Ok(config);
    }

    println!("No config file found. Detecting hardware and creating default config...");
    
    // Detection logic
    let mut config = Config::default();
    
    // Use path_utils to get the correct models directory
    config.models_dir = get_models_dir();
    
    // Ensure output directory exists
    if !config.output_dir.exists() {
        fs::create_dir_all(&config.output_dir).context("Failed to create output directory")?;
    }

    // Save the new config
    let content = serde_json::to_string_pretty(&config).context("Failed to serialize config")?;
    fs::write(&path, content).context("Failed to write config file")?;
    
    println!("Configuration saved to {}", CONFIG_FILE);
    Ok(config)
}
