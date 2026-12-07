use candle_core::{Device, Result};

pub struct DeviceManager;

impl DeviceManager {
    /// Liste les appareils disponibles, accélérateurs en premier, CPU en dernier.
    ///
    /// Compilé avec `--features cuda` (ou `metal`), l'index 0 désigne donc le premier
    /// GPU s'il est utilisable ; sinon (build CPU, ou pas de GPU) l'index 0 est le CPU.
    pub fn list_devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut devices = Vec::new();
        #[cfg(feature = "cuda")]
        for i in 0..16 {
            match Device::new_cuda(i) {
                Ok(d) => devices.push(d),
                Err(e) => {
                    if i == 0 {
                        log::warn!("CUDA indisponible, repli sur le CPU : {}", e);
                    }
                    break;
                }
            }
        }
        #[cfg(feature = "metal")]
        match Device::new_metal(0) {
            Ok(d) => devices.push(d),
            Err(e) => log::warn!("Metal indisponible, repli sur le CPU : {}", e),
        }
        devices.push(Device::Cpu);
        devices
    }

    /// Indices des appareils à utiliser : `ids` tels quels, ou, si `ids` est vide,
    /// tous les accélérateurs détectés (à défaut, le CPU seul).
    pub fn resolve_ids(ids: &[usize]) -> Vec<usize> {
        if !ids.is_empty() {
            return ids.to_vec();
        }
        let n = Self::list_devices().iter().filter(|d| !d.is_cpu()).count();
        if n == 0 { vec![0] } else { (0..n).collect() }
    }

    /// Récupère l'appareil par son index dans `list_devices`.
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
