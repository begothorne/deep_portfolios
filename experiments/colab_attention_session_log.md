# Colab Session: deep-portfolios

## Session Created: 2026-12-13 12:00:07
- Endpoint: `tpu-v5e1-s-r-usw4a0-lcbeabem1fv`

### Execution (2026-12-13 12:00:23)
```python
import torch, platform; print(f'Device: {torch.cuda.is_available() and "CUDA" or "CPU"}, Cores: {platform.processor()}')

```

**Output**:
```
Device: CPU, Cores: x86_64
```

**Output**:
```
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-13 12:00:29)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

## Session Created: 2026-12-13 12:12:35
- Endpoint: `tpu-v5e1-s-usc1a0-nq57op2gqjth`

### Execution (2026-12-13 12:12:48)
```python
import torch, platform; print(f'Device: {torch.cuda.is_available() and "CUDA" or "CPU"}, Cores: {platform.processor()}')

```

**Output**:
```
Device: CPU, Cores: x86_64
```

**Output**:
```
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-13 12:12:53)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

## Session Created: 2026-12-13 12:17:02
- Endpoint: `tpu-v5e1-s-r-usw4a0-25q1ygnybrx9v`

### Execution (2026-12-13 12:17:13)
```python
import torch, platform; print(f'Device: {torch.cuda.is_available() and "CUDA" or "CPU"}, Cores: {platform.processor()}')

```

**Output**:
```
Device: CPU, Cores: x86_64
```

**Output**:
```
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-13 12:17:20)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

### Execution (2026-12-13 12:17:25)
```python
!python -c 'import torch_tpu' 2>/dev/null || pip install -q torch_tpu

```

## Session Created: 2026-12-13 12:21:08
- Endpoint: `tpu-v5e1-s-r-usw4a0-2lnbgt644rz62`

### Execution (2026-12-13 12:21:19)
```python
import torch, platform; print(f'Device: {torch.cuda.is_available() and "CUDA" or "CPU"}, Cores: {platform.processor()}')

```

**Output**:
```
Device: CPU, Cores: x86_64
```

**Output**:
```
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-13 12:21:26)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

### Execution (2026-12-13 12:21:37)
```python
!python -c 'import torch_tpu' 2>/dev/null || pip install -q torch_tpu

```

### Execution (2026-12-13 12:30:35)
```python
!cd /content/deep_portfolios && DEVICE=tpu python code/run_mlp.py

```

**Output**:
```
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797164501.799546     942 pjrt_api.cc:119] GetPjrtApi was found for TPU at /usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so
```

**Output**:
```
I0000 00:00:1797164502.609505     942 device_rt.cc:166] PjRt runtime initialization deferred for tpu
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
I0000 00:00:1797164502.612513     942 libtpu_version.cc:63] Setting libtpu version to: 0.0.50
```

**Output**:
```
I0000 00:00:1797164505.657443     942 pjrt_api.cc:168] The PJRT plugin has PJRT API version 0.116. The framework PJRT API version is 0.116.
```

**Output**:
```
I0000 00:00:1797164506.259462     942 pjrt_c_api_client.cc:187] PjRtCApiClient created.
/content/deep_portfolios/code/training.py:83: UserWarning: <TorchTpu/ApiStage/ExperimentalApi/> manual_seed_all is experimental and subject to change: manual_seed_all() is experimental and may change or be removed without notice.
  torch.tpu.manual_seed_all(seed)
Using device: tpu
Training model 1 (sharpe) of 8
I0000 00:00:1797164506.371696    1156 compilation_cache_utils.cc:218] Tier-3 compilation cache root directory: 
I0000 00:00:1797164506.371716    1156 tier2_compilation_cache.cc:80] Tier-2 compilation cache is disabled for world size 1.
I0000 00:00:1797164506.371719    1156 tier3_compilation_cache.cc:50] Backup compilation for tier-3 cache read is disabled as tier-3 cache is disabled.
```

**Output**:
```
/content/deep_portfolios/code/training.py:241: UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be populated during autograd.backward(). If you indeed want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor. If you access the non-leaf Tensor by mistake, make sure you access the leaf Tensor instead. See github.com/pytorch/pytorch/pull/30531 for more information. (Triggered internally at external/rules_python++pip+torch_tpu_pypi_2_14_0_314_torch/site-packages/torch/include/ATen/core/TensorBody.h:494.)
  train_epoch_loss.append(loss.item())
```

**Output**:
```
Epoch 25/100, Train loss (sharpe): -0.0017, Validation loss (sharpe): 0.0005
```

**Output**:
```
Epoch 50/100, Train loss (sharpe): -0.0027, Validation loss (sharpe): 0.0007
```

**Output**:
```
Epoch 75/100, Train loss (sharpe): -0.0026, Validation loss (sharpe): 0.0030
```

**Output**:
```
Epoch 100/100, Train loss (sharpe): -0.0027, Validation loss (sharpe): -0.0001
Training finished after 100 epochs (MLP (sharpe)).
Training model 2 (sharpe_u) of 8
/content/deep_portfolios/code/training.py:241: UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be populated during autograd.backward(). If you indeed want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor. If you access the non-leaf Tensor by mistake, make sure you access the leaf Tensor instead. See github.com/pytorch/pytorch/pull/30531 for more information. (Triggered internally at external/rules_python++pip+torch_tpu_pypi_2_14_0_314_torch/site-packages/torch/include/ATen/core/TensorBody.h:494.)
  train_epoch_loss.append(loss.item())
```

**Output**:
```
Epoch 25/100, Train loss (sharpe_u): -0.0334, Validation loss (sharpe_u): -0.0066
```

**Output**:
```
Epoch 50/100, Train loss (sharpe_u): -0.0326, Validation loss (sharpe_u): -0.0669
```

**Output**:
```
Epoch 75/100, Train loss (sharpe_u): -0.0341, Validation loss (sharpe_u): -0.0532
```

**Output**:
```
Epoch 100/100, Train loss (sharpe_u): -0.0348, Validation loss (sharpe_u): -0.0703
Training finished after 100 epochs (MLP (sharpe_u)).
Training model 3 (creturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn): -0.0009, Validation loss (creturn): -0.0009
```

**Output**:
```
Epoch 50/100, Train loss (creturn): -0.0016, Validation loss (creturn): -0.0015
```

**Output**:
```
Epoch 75/100, Train loss (creturn): -0.0022, Validation loss (creturn): -0.0023
```

**Output**:
```
Epoch 100/100, Train loss (creturn): -0.0030, Validation loss (creturn): -0.0034
Training finished after 100 epochs (MLP (creturn)).
Training model 4 (creturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn_u): -0.0208, Validation loss (creturn_u): -0.0147
```

**Output**:
```
Epoch 50/100, Train loss (creturn_u): -0.0215, Validation loss (creturn_u): -0.0155
```

**Output**:
```
Epoch 75/100, Train loss (creturn_u): -0.0222, Validation loss (creturn_u): -0.0163
```

**Output**:
```
Epoch 100/100, Train loss (creturn_u): -0.0229, Validation loss (creturn_u): -0.0174
Training finished after 100 epochs (MLP (creturn_u)).
Training model 5 (vol) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
```

**Output**:
```
Epoch 50/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
```

**Output**:
```
Epoch 75/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
```

**Output**:
```
Epoch 100/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
Training finished after 100 epochs (MLP (vol)).
Training model 6 (vol_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
```

**Output**:
```
Epoch 50/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
```

**Output**:
```
Epoch 75/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
```

**Output**:
```
Epoch 100/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
Training finished after 100 epochs (MLP (vol_u)).
Training model 7 (areturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn): -0.0000, Validation loss (areturn): -0.0000
```

**Output**:
```
Epoch 50/100, Train loss (areturn): 0.0000, Validation loss (areturn): -0.0000
```

**Output**:
```
Epoch 75/100, Train loss (areturn): 0.0000, Validation loss (areturn): -0.0000
```

**Output**:
```
Epoch 100/100, Train loss (areturn): 0.0000, Validation loss (areturn): 0.0000
Training finished after 100 epochs (MLP (areturn)).
Training model 8 (areturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): -0.0000
```

**Output**:
```
Epoch 50/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): -0.0000
```

**Output**:
```
Epoch 75/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): -0.0000
```

**Output**:
```
Epoch 100/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): 0.0000
Training finished after 100 epochs (MLP (areturn_u)).
```

**Output**:
```
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(1600x800)
```

**Output**:
```
Figure(1600x800)
```

**Output**:
```
I0000 00:00:1797165034.179159     942 compilation_cache.cc:356] Compilation cache evicted.
I0000 00:00:1797165034.179297     942 compilation_cache.cc:203] CompilationCache final stats: num_cache_reqs=4624956
num_cache_hits=4624894 {99.9%}
num_compilations=62
peak_compilation_memory_bytes=unknown

```

### Execution (2026-12-13 12:30:37)
```python
!cd /content/deep_portfolios && zip -r /content/results_mlp_20261213_133036.zip results/

```

**Output**:
```
  adding: results/ (stored 0%)
  adding: results/mlp/ (stored 0%)
  adding: results/mlp/b32_w20_e100_evals_mlp.csv (deflated 58%)
  adding: results/mlp/b32_w20_e100_alphas_mlp.csv (deflated 51%)
  adding: results/mlp/b32_w20_e100_evals_mlp.tex (deflated 71%)
  adding: results/mlp/b32_w20_e100_mlp_portfolios.csv (deflated 55%)
  adding: results/mlp/b32_w20_e100_returns_mlp.pdf (deflated 10%)
  adding: results/mlp/b32_w20_e100_correlations_mlp.tex (deflated 78%)
  adding: results/mlp/b32_w20_e100_comparisons_mlp.csv (deflated 64%)
  adding: results/mlp/b32_w20_e100_simp_returns_mlp.png (deflated 4%)
  adding: results/mlp/b32_w20_e100_alphas_mlp.tex (deflated 74%)
  adding: results/mlp/b32_w20_e100_correlations_mlp.csv (deflated 69%)
  adding: results/mlp/b32_w20_e100_comparisons_mlp.tex (deflated 64%)
  adding: results/mlp/b32_w20_e100_returns_mlp.png (deflated 4%)
  adding: results/mlp/b32_w20_e100_simp_returns_mlp.pdf (deflated 11%)
```

*File Operation*: `download` on `/content/results_mlp_20261213_133036.zip`

## Session Created: 2026-12-13 13:47:10
- Endpoint: `tpu-v5e1-s-r-usw4a0-2nc51mhpx83du`

### Execution (2026-12-13 13:47:22)
```python
import torch, platform; print(f'Device: {torch.cuda.is_available() and "CUDA" or "CPU"}, Cores: {platform.processor()}')

```

**Output**:
```
Device: CPU, Cores: x86_64
```

**Output**:
```
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-13 13:47:34)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

### Execution (2026-12-13 13:47:43)
```python
!python -c 'import torch_tpu' 2>/dev/null || pip install -q torch_tpu

```

### Execution (2026-12-13 14:00:54)
```python
!cd /content/deep_portfolios && DEVICE=tpu python code/run_attention.py

```

**Output**:
```
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797169668.860112     819 pjrt_api.cc:119] GetPjrtApi was found for TPU at /usr/local/lib/python3.13/dist-packages/libtpu/libtpu.so
```

**Output**:
```
I0000 00:00:1797169669.674914     819 device_rt.cc:166] PjRt runtime initialization deferred for tpu
Successfully renamed PrivateUse1 backend to 'tpu'. Device: device(type='tpu')
Registered Python module for 'tpu'.
Device type: tpu, Device index: default
Initializing TPU distributed runtime
I0000 00:00:1797169669.677966     819 libtpu_version.cc:63] Setting libtpu version to: 0.0.50
```

**Output**:
```
I0000 00:00:1797169672.703107     819 pjrt_api.cc:168] The PJRT plugin has PJRT API version 0.116. The framework PJRT API version is 0.116.
```

**Output**:
```
I0000 00:00:1797169673.291855     819 pjrt_c_api_client.cc:187] PjRtCApiClient created.
/content/deep_portfolios/code/training.py:83: UserWarning: <TorchTpu/ApiStage/ExperimentalApi/> manual_seed_all is experimental and subject to change: manual_seed_all() is experimental and may change or be removed without notice.
  torch.tpu.manual_seed_all(seed)
Using device: tpu
Training model 1 (sharpe) of 8
```

**Output**:
```
I0000 00:00:1797169673.538257    1048 compilation_cache_utils.cc:218] Tier-3 compilation cache root directory: 
I0000 00:00:1797169673.538276    1048 tier2_compilation_cache.cc:80] Tier-2 compilation cache is disabled for world size 1.
I0000 00:00:1797169673.538279    1048 tier3_compilation_cache.cc:50] Backup compilation for tier-3 cache read is disabled as tier-3 cache is disabled.
```

**Output**:
```
/content/deep_portfolios/code/training.py:241: UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be populated during autograd.backward(). If you indeed want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor. If you access the non-leaf Tensor by mistake, make sure you access the leaf Tensor instead. See github.com/pytorch/pytorch/pull/30531 for more information. (Triggered internally at external/rules_python++pip+torch_tpu_pypi_2_14_0_314_torch/site-packages/torch/include/ATen/core/TensorBody.h:494.)
  train_epoch_loss.append(loss.item())
```

**Output**:
```
Epoch 25/100, Train loss (sharpe): -0.0008, Validation loss (sharpe): 0.0012
```

**Output**:
```
Epoch 50/100, Train loss (sharpe): -0.0011, Validation loss (sharpe): 0.0009
```

**Output**:
```
Epoch 75/100, Train loss (sharpe): -0.0015, Validation loss (sharpe): 0.0025
```

**Output**:
```
Epoch 100/100, Train loss (sharpe): -0.0017, Validation loss (sharpe): 0.0002
Training finished after 100 epochs (Attention (sharpe)).
```

**Output**:
```
Training model 2 (sharpe_u) of 8
/content/deep_portfolios/code/training.py:241: UserWarning: The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad attribute won't be populated during autograd.backward(). If you indeed want the .grad field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor. If you access the non-leaf Tensor by mistake, make sure you access the leaf Tensor instead. See github.com/pytorch/pytorch/pull/30531 for more information. (Triggered internally at external/rules_python++pip+torch_tpu_pypi_2_14_0_314_torch/site-packages/torch/include/ATen/core/TensorBody.h:494.)
  train_epoch_loss.append(loss.item())
```

**Output**:
```
Epoch 25/100, Train loss (sharpe_u): -0.0319, Validation loss (sharpe_u): -0.0070
```

**Output**:
```
Epoch 50/100, Train loss (sharpe_u): -0.0309, Validation loss (sharpe_u): -0.0664
```

**Output**:
```
Epoch 75/100, Train loss (sharpe_u): -0.0325, Validation loss (sharpe_u): -0.0525
```

**Output**:
```
Epoch 100/100, Train loss (sharpe_u): -0.0335, Validation loss (sharpe_u): -0.0684
Training finished after 100 epochs (Attention (sharpe_u)).
Training model 3 (creturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn): -0.0006, Validation loss (creturn): -0.0008
```

**Output**:
```
Epoch 50/100, Train loss (creturn): -0.0155, Validation loss (creturn): -0.0262
```

**Output**:
```
Epoch 75/100, Train loss (creturn): -0.0150, Validation loss (creturn): -0.0269
```

**Output**:
```
Epoch 100/100, Train loss (creturn): -0.0150, Validation loss (creturn): -0.0269
Training finished after 100 epochs (Attention (creturn)).
Training model 4 (creturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn_u): -0.0205, Validation loss (creturn_u): -0.0143
```

**Output**:
```
Epoch 50/100, Train loss (creturn_u): -0.0348, Validation loss (creturn_u): -0.0406
```

**Output**:
```
Epoch 75/100, Train loss (creturn_u): -0.0351, Validation loss (creturn_u): -0.0403
```

**Output**:
```
Epoch 100/100, Train loss (creturn_u): -0.0347, Validation loss (creturn_u): -0.0410
Training finished after 100 epochs (Attention (creturn_u)).
Training model 5 (vol) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
```

**Output**:
```
Epoch 50/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
```

**Output**:
```
Epoch 75/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
```

**Output**:
```
Epoch 100/100, Train loss (vol): -0.0000, Validation loss (vol): -0.0000
Training finished after 100 epochs (Attention (vol)).
Training model 6 (vol_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
```

**Output**:
```
Epoch 50/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
```

**Output**:
```
Epoch 75/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
```

**Output**:
```
Epoch 100/100, Train loss (vol_u): 0.0010, Validation loss (vol_u): 0.0008
Training finished after 100 epochs (Attention (vol_u)).
Training model 7 (areturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn): -0.0000, Validation loss (areturn): -0.0000
```

**Output**:
```
Epoch 50/100, Train loss (areturn): 0.0000, Validation loss (areturn): -0.0000
```

**Output**:
```
Epoch 75/100, Train loss (areturn): 0.0000, Validation loss (areturn): -0.0000
```

**Output**:
```
Epoch 100/100, Train loss (areturn): -0.0000, Validation loss (areturn): -0.0000
Training finished after 100 epochs (Attention (areturn)).
Training model 8 (areturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): -0.0000
```

**Output**:
```
Epoch 50/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): -0.0000
```

**Output**:
```
Epoch 75/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): -0.0000
```

**Output**:
```
Epoch 100/100, Train loss (areturn_u): -0.0000, Validation loss (areturn_u): 0.0000
Training finished after 100 epochs (Attention (areturn_u)).
```

**Output**:
```
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(1600x800)
```

**Output**:
```
Figure(1600x800)
```

**Output**:
```
I0000 00:00:1797170453.176976     819 compilation_cache.cc:356] Compilation cache evicted.
I0000 00:00:1797170453.177236     819 compilation_cache.cc:203] CompilationCache final stats: num_cache_reqs=7564316
num_cache_hits=7564227 {99.9%}
num_compilations=89
peak_compilation_memory_bytes=unknown

```

### Execution (2026-12-13 14:00:56)
```python
!cd /content/deep_portfolios && zip -r /content/results_attention_20261213_150054.zip results/

```

**Output**:
```
  adding: results/ (stored 0%)
  adding: results/attention/ (stored 0%)
  adding: results/attention/b32_w20_e100_attention_portfolios.csv (deflated 54%)
  adding: results/attention/b32_w20_e100_returns_attention.pdf (deflated 10%)
  adding: results/attention/b32_w20_e100_alphas_attention.csv (deflated 51%)
  adding: results/attention/b32_w20_e100_returns_attention.png (deflated 4%)
  adding: results/attention/b32_w20_e100_evals_attention.tex (deflated 71%)
  adding: results/attention/b32_w20_e100_simp_returns_attention.png (deflated 4%)
  adding: results/attention/b32_w20_e100_comparisons_attention.tex (deflated 63%)
  adding: results/attention/b32_w20_e100_alphas_attention.tex (deflated 74%)
  adding: results/attention/b32_w20_e100_comparisons_attention.csv (deflated 64%)
  adding: results/attention/b32_w20_e100_simp_returns_attention.pdf (deflated 11%)
  adding: results/attention/b32_w20_e100_correlations_attention.tex (deflated 77%)
  adding: results/attention/b32_w20_e100_evals_attention.csv (deflated 61%)
  adding: results/attention/b32_w20_e100_correlations_attention.csv (deflated 69%)
```

*File Operation*: `download` on `/content/results_attention_20261213_150054.zip`

## Session Created: 2026-12-14 12:45:29
- Endpoint: `gpu-t4-s-ft-usc1f0-t8skvskc25f4`

### Execution (2026-12-14 12:45:32)
```python
!nvidia-smi

```

**Output**:
```
Mon Dec 14 12:45:31 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
| N/A   58C    P8             10W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-14 12:45:37)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

### Execution (2026-12-14 12:51:21)
```python
!cd /content/deep_portfolios && python code/run_mlp.py

```

**Output**:
```
Using device: cuda
```

**Output**:
```
Training model 1 (sharpe) of 8
/usr/local/lib/python3.13/dist-packages/torch/nn/modules/linear.py:134: UserWarning: Requested unified CUBLASLT workspace size of 1048576 bytes exceeds CUBLAS workspace size of 131072 bytes. Please increase CUBLAS workspace size via CUBLAS_WORKSPACE_CONFIG or decrease requested CUBLASLT_WORKSPACE_SIZE. Otherwise CUBLASLT workspace size will be limited to the CUBLAS workspace size. (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/cuda/CublasHandlePool.cpp:294.)
  return F.linear(input, self.weight, self.bias)
```

**Output**:
```
Epoch 25/100, Train loss (sharpe): 0.0420, Validation loss (sharpe): 0.0501
```

**Output**:
```
Epoch 50/100, Train loss (sharpe): 0.0402, Validation loss (sharpe): 0.0549
```

**Output**:
```
Epoch 75/100, Train loss (sharpe): 0.0406, Validation loss (sharpe): 0.0882
```

**Output**:
```
Epoch 100/100, Train loss (sharpe): 0.0399, Validation loss (sharpe): 0.0518
Training finished after 100 epochs (MLP (sharpe)).
```

**Output**:
```
Training model 2 (sharpe_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (sharpe_u): -0.0718, Validation loss (sharpe_u): -0.0175
```

**Output**:
```
Epoch 50/100, Train loss (sharpe_u): -0.0716, Validation loss (sharpe_u): -0.1112
```

**Output**:
```
Epoch 75/100, Train loss (sharpe_u): -0.0793, Validation loss (sharpe_u): -0.1579
```

**Output**:
```
Epoch 100/100, Train loss (sharpe_u): -0.0826, Validation loss (sharpe_u): -0.1797
Training finished after 100 epochs (MLP (sharpe_u)).
Training model 3 (creturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
```

**Output**:
```
Epoch 50/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
```

**Output**:
```
Epoch 75/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
```

**Output**:
```
Epoch 100/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
Training finished after 100 epochs (MLP (creturn)).
Training model 4 (creturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0003
```

**Output**:
```
Epoch 50/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0004
```

**Output**:
```
Epoch 75/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0003
```

**Output**:
```
Epoch 100/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0004
Training finished after 100 epochs (MLP (creturn_u)).
Training model 5 (vol) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
```

**Output**:
```
Epoch 50/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
```

**Output**:
```
Epoch 75/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
```

**Output**:
```
Epoch 100/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
Training finished after 100 epochs (MLP (vol)).
Training model 6 (vol_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol_u): 0.0100, Validation loss (vol_u): 0.0078
```

**Output**:
```
Epoch 50/100, Train loss (vol_u): 0.0100, Validation loss (vol_u): 0.0080
```

**Output**:
```
Epoch 75/100, Train loss (vol_u): 0.0101, Validation loss (vol_u): 0.0079
```

**Output**:
```
Epoch 100/100, Train loss (vol_u): 0.0100, Validation loss (vol_u): 0.0080
Training finished after 100 epochs (MLP (vol_u)).
Training model 7 (areturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
```

**Output**:
```
Epoch 50/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
```

**Output**:
```
Epoch 75/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
```

**Output**:
```
Epoch 100/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
Training finished after 100 epochs (MLP (areturn)).
Training model 8 (areturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): -0.0009
```

**Output**:
```
Epoch 50/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): -0.0004
```

**Output**:
```
Epoch 75/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): -0.0002
```

**Output**:
```
Epoch 100/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): 0.0002
Training finished after 100 epochs (MLP (areturn_u)).
```

**Output**:
```
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(1600x800)
```

**Output**:
```
Figure(1600x800)
```

### Execution (2026-12-14 12:51:22)
```python
!cd /content/deep_portfolios && zip -r /content/results_mlp_20261214_135121.zip results/

```

**Output**:
```
  adding: results/ (stored 0%)
  adding: results/mlp/ (stored 0%)
  adding: results/mlp/b32_w20_e100_alphas_mlp.csv (deflated 51%)
  adding: results/mlp/b32_w20_e100_comparisons_mlp.csv (deflated 64%)
  adding: results/mlp/b32_w20_e100_mlp_portfolios.csv (deflated 55%)
  adding: results/mlp/b32_w20_e100_correlations_mlp.tex (deflated 79%)
  adding: results/mlp/b32_w20_e100_evals_mlp.csv (deflated 57%)
  adding: results/mlp/b32_w20_e100_returns_mlp.png (deflated 4%)
  adding: results/mlp/b32_w20_e100_returns_mlp.pdf (deflated 10%)
  adding: results/mlp/b32_w20_e100_comparisons_mlp.tex (deflated 64%)
  adding: results/mlp/b32_w20_e100_simp_returns_mlp.pdf (deflated 11%)
  adding: results/mlp/b32_w20_e100_evals_mlp.tex (deflated 70%)
  adding: results/mlp/b32_w20_e100_correlations_mlp.csv (deflated 69%)
  adding: results/mlp/b32_w20_e100_simp_returns_mlp.png (deflated 4%)
  adding: results/mlp/b32_w20_e100_alphas_mlp.tex (deflated 74%)
```

*File Operation*: `download` on `/content/results_mlp_20261214_135121.zip`

## Session Created: 2026-12-14 12:51:46
- Endpoint: `gpu-t4-s-ft-usc1b1-37ik090lk3iwq`

### Execution (2026-12-14 12:51:48)
```python
!nvidia-smi

```

**Output**:
```
Mon Dec 14 12:51:48 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla T4                       Off |   00000000:00:04.0 Off |                    0 |
| N/A   49C    P8             10W /   70W |       0MiB /  15360MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

*File Operation*: `upload` on `/content/deep_portfolios.tar.gz`

### Execution (2026-12-14 12:51:54)
```python
!rm -rf /content/deep_portfolios && mkdir -p /content/deep_portfolios && tar -xzf /content/deep_portfolios.tar.gz -C /content/deep_portfolios

```

**Output**:
```
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.provenance'
tar: Ignoring unknown extended header keyword 'LIBARCHIVE.xattr.com.apple.macl'
```

### Execution (2026-12-14 13:00:41)
```python
!cd /content/deep_portfolios && python code/run_attention.py

```

**Output**:
```
Using device: cuda
```

**Output**:
```
Training model 1 (sharpe) of 8
/usr/local/lib/python3.13/dist-packages/torch/nn/modules/linear.py:134: UserWarning: Requested unified CUBLASLT workspace size of 1048576 bytes exceeds CUBLAS workspace size of 131072 bytes. Please increase CUBLAS workspace size via CUBLAS_WORKSPACE_CONFIG or decrease requested CUBLASLT_WORKSPACE_SIZE. Otherwise CUBLASLT workspace size will be limited to the CUBLAS workspace size. (Triggered internally at /__w/pytorch/pytorch/aten/src/ATen/cuda/CublasHandlePool.cpp:294.)
  return F.linear(input, self.weight, self.bias)
```

**Output**:
```
Epoch 25/100, Train loss (sharpe): 0.0461, Validation loss (sharpe): 0.0514
```

**Output**:
```
Epoch 50/100, Train loss (sharpe): 0.0457, Validation loss (sharpe): 0.0680
```

**Output**:
```
Epoch 75/100, Train loss (sharpe): 0.0465, Validation loss (sharpe): 0.0947
```

**Output**:
```
Epoch 100/100, Train loss (sharpe): 0.0464, Validation loss (sharpe): 0.0533
Training finished after 100 epochs (Attention (sharpe)).
```

**Output**:
```
Training model 2 (sharpe_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (sharpe_u): -0.0778, Validation loss (sharpe_u): 0.0011
```

**Output**:
```
Epoch 50/100, Train loss (sharpe_u): -0.0874, Validation loss (sharpe_u): -0.0715
```

**Output**:
```
Epoch 75/100, Train loss (sharpe_u): -0.0919, Validation loss (sharpe_u): -0.1101
```

**Output**:
```
Epoch 100/100, Train loss (sharpe_u): -0.0963, Validation loss (sharpe_u): -0.1611
Training finished after 100 epochs (Attention (sharpe_u)).
Training model 3 (creturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
```

**Output**:
```
Epoch 50/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
```

**Output**:
```
Epoch 75/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
```

**Output**:
```
Epoch 100/100, Train loss (creturn): 0.0005, Validation loss (creturn): 0.0004
Training finished after 100 epochs (Attention (creturn)).
Training model 4 (creturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0003
```

**Output**:
```
Epoch 50/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0004
```

**Output**:
```
Epoch 75/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0003
```

**Output**:
```
Epoch 100/100, Train loss (creturn_u): -0.0006, Validation loss (creturn_u): -0.0004
Training finished after 100 epochs (Attention (creturn_u)).
Training model 5 (vol) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
```

**Output**:
```
Epoch 50/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
```

**Output**:
```
Epoch 75/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
```

**Output**:
```
Epoch 100/100, Train loss (vol): 0.0003, Validation loss (vol): 0.0002
Training finished after 100 epochs (Attention (vol)).
Training model 6 (vol_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (vol_u): 0.0100, Validation loss (vol_u): 0.0078
```

**Output**:
```
Epoch 50/100, Train loss (vol_u): 0.0100, Validation loss (vol_u): 0.0080
```

**Output**:
```
Epoch 75/100, Train loss (vol_u): 0.0101, Validation loss (vol_u): 0.0079
```

**Output**:
```
Epoch 100/100, Train loss (vol_u): 0.0100, Validation loss (vol_u): 0.0080
Training finished after 100 epochs (Attention (vol_u)).
Training model 7 (areturn) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
```

**Output**:
```
Epoch 50/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
```

**Output**:
```
Epoch 75/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
```

**Output**:
```
Epoch 100/100, Train loss (areturn): 0.0005, Validation loss (areturn): 0.0004
Training finished after 100 epochs (Attention (areturn)).
Training model 8 (areturn_u) of 8
```

**Output**:
```
Epoch 25/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): -0.0009
```

**Output**:
```
Epoch 50/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): -0.0004
```

**Output**:
```
Epoch 75/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): -0.0002
```

**Output**:
```
Epoch 100/100, Train loss (areturn_u): -0.0006, Validation loss (areturn_u): 0.0002
Training finished after 100 epochs (Attention (areturn_u)).
```

**Output**:
```
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(600x300)
Figure(1600x800)
```

**Output**:
```
Figure(1600x800)
```

### Execution (2026-12-14 13:00:43)
```python
!cd /content/deep_portfolios && zip -r /content/results_attention_20261214_140042.zip results/

```

**Output**:
```
  adding: results/ (stored 0%)
  adding: results/attention/ (stored 0%)
  adding: results/attention/b32_w20_e100_simp_returns_attention.pdf (deflated 11%)
  adding: results/attention/b32_w20_e100_simp_returns_attention.png (deflated 5%)
  adding: results/attention/b32_w20_e100_attention_portfolios.csv (deflated 55%)
  adding: results/attention/b32_w20_e100_alphas_attention.tex (deflated 73%)
  adding: results/attention/b32_w20_e100_comparisons_attention.csv (deflated 64%)
  adding: results/attention/b32_w20_e100_evals_attention.csv (deflated 62%)
  adding: results/attention/b32_w20_e100_returns_attention.png (deflated 4%)
  adding: results/attention/b32_w20_e100_alphas_attention.csv (deflated 51%)
  adding: results/attention/b32_w20_e100_returns_attention.pdf (deflated 10%)
  adding: results/attention/b32_w20_e100_evals_attention.tex (deflated 72%)
  adding: results/attention/b32_w20_e100_correlations_attention.tex (deflated 79%)
  adding: results/attention/b32_w20_e100_comparisons_attention.tex (deflated 64%)
  adding: results/attention/b32_w20_e100_correlations_attention.csv (deflated 69%)
```

*File Operation*: `download` on `/content/results_attention_20261214_140042.zip`

