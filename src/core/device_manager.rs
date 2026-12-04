use candle_core::{Device, Result};

pub struct DeviceManager;

impl DeviceManager {
    /// Liste tous les appareils disponibles (CPU, CUDA, Metal).
    pub fn list_devices() -> Vec<Device> {
        let mut devices = Vec::new();
        
        // Ajouter le CPU par défaut
        devices.push(Device::Cpu);

        // Vérifier CUDA (NVIDIA)
        if let Ok(cuda_device) = Device::new_cuda(0) {
            devices.push(cuda_device);
        }

        // Vérifier Metal (Apple Silicon)
        #[cfg(target_os = "macos")]
        if let Ok(metal_device) = Device::new_metal(0) {
            devices.push(metal_device);
        }

        devices
    }

    /// Récupère l'appareil par son index (ex: 0 pour le premier GPU).
    pub fn get_device(index: usize) -> Result<Device> {
        let devices = Self::list_devices();
        if index < devices.len() {
            Ok(devices[index])
        } else {
            Err(candle_core::Error::Msg(format!(
                "Device index {} non disponible. Disponibles: {}", 
                index, 
                devices.len()
            )))
        }
    }
}
