use candle_core::{Device, Result};

pub struct DeviceManager;

impl DeviceManager {
    /// Liste tous les appareils disponibles (CPU, CUDA).
    pub fn list_devices() -> Vec<Device> {
        let mut devices = vec![Device::Cpu];
        if let Ok(cuda_device) = Device::new_cuda(0) {
            devices.push(cuda_device);
        }
        devices
    }

    /// Récupère l'appareil par son index (0 = CPU, 1 = premier GPU...).
    pub fn get_device(index: usize) -> Result<Device> {
        let devices = Self::list_devices();
        devices.get(index).cloned().ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "Device index {} non disponible. Disponibles: {}",
                index,
                devices.len()
            ))
        })
    }
}
