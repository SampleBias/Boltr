pub fn golden_device() -> tch::Device {
    match std::env::var("BOLTR_TEST_DEVICE").as_deref() {
        Ok("cuda") => {
            assert!(
                tch::Cuda::is_available(),
                "CUDA golden requested without a GPU"
            );
            tch::Device::Cuda(0)
        }
        Ok("cpu") | Err(std::env::VarError::NotPresent) => tch::Device::Cpu,
        other => panic!("invalid BOLTR_TEST_DEVICE: {other:?}"),
    }
}
