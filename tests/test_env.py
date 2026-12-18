import pytest
import sys, torch

@pytest.mark.gpu
def test_gpu_compatibility():

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
        
    assert torch.cuda.get_device_capability(0) == (12,0), "Device not capable"
    assert torch.version.cuda is not None
    cuda_version = torch.version.cuda.split(".")
    assert tuple(map(int,cuda_version))[:2] >= (12, 8), "Invalid CUDA version"
    
    a = torch.randn((64,64), device="cuda")
    b = torch.randn((64,64), device="cuda")
    result = a @ b
    
    assert result.shape == (64,64), "Incorrect Tensor Matmul"
    assert result.device.type == "cuda"

def test_python_version():
    assert sys.version_info[:2] == (3, 12), "Invalid Python Version"