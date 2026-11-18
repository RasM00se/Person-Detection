# Author: Hannes Ovrén <hannes.ovren@foi.se>

from warnings import warn
from functools import reduce
from typing import Optional, Any
from dataclasses import dataclass

import sinabs.layers as sl
from sinabs.backend.dynapcnn.chip_factory import ChipFactory
from sinabs.backend.dynapcnn import DynapcnnNetwork
import sinabs.activation
from sinabs.hooks import conv_layer_synops_hook, linear_layer_synops_hook, get_hook_data_dict
import torch.nn as nn

backend = sl  # can't get exodus working at the moment

class SpeckNetBase(nn.Module):
    @dataclass
    class SpeckCoreMeta:
        conv: int
        iaf: int
        pool: int
        bn: int

    def __init__(self, i_am_ok_with_biases=False):
        super().__init__()
        self.speck_core_modules = nn.ModuleList()
        self._speck_core_meta = []
        self.i_am_ok_with_biases = i_am_ok_with_biases

    def _add_speck_core(self, batch_size, in_ch, out_ch, ksize, stride, padding, pool, use_batch_norm=False):
        if use_batch_norm and not self.i_am_ok_with_biases:
            raise ValueError(f"Using BatchNorm layers implicitly activates Conv2d bias, but {self.i_am_ok_with_biases=}")
        
        def add_mod(m):
            idx = len(self.speck_core_modules)
            self.speck_core_modules.append(m)
            return idx

        # Convolution
        conv = nn.Conv2d(
            in_ch, 
            out_ch, 
            ksize, 
            stride, 
            padding, 
            bias=False  # NOTE: Must be False to be compatible with Speck without external clock
        )
        conv_idx = add_mod(conv)

        # BatchNorm (optional, and not recommended)
        # Note: BatchNorm implicitly activates biases in the resulting conv layer, which we generally do not want
        if use_batch_norm:
            bn = nn.BatchNorm2d(out_ch)
            bn_idx = add_mod(bn)
        else:
            bn_idx = None

        # Spiking
        iaf = backend.IAFSqueeze(
                batch_size=batch_size, 
                min_v_mem=-1,
                spike_threshold=1.0,
                spike_fn=sinabs.activation.MultiSpike,
                surrogate_grad_fn=sinabs.activation.PeriodicExponential())
        iaf_idx = add_mod(iaf)

        # Pooling (optional)
        if pool > 0:
            pool = backend.SumPool2d(pool)
            pool_idx = add_mod(pool)            
        else:
            pool_idx = None

        core_idx = len(self._speck_core_meta)
        self._speck_core_meta.append(self.SpeckCoreMeta(conv_idx, iaf_idx, pool_idx, bn=bn_idx))
        return core_idx
        

    def _execute_speck_core(self, core, x):
        # Find correct module
        identity = lambda x: x
        conv = self.speck_core_modules[core.conv]
        iaf = self.speck_core_modules[core.iaf]
        pool = self.speck_core_modules[core.pool] if core.pool else identity
        bn = self.speck_core_modules[core.bn] if core.bn else identity

        # Apply core logic
        conv_out = conv(x)
        bn_out = bn(conv_out)
        iaf_out = iaf(bn_out)
        pool_out = pool(iaf_out)

        return pool_out

    def register_synops_hooks(self):
        register_synops_hooks_patched(self)

    @property
    def is_speck2e_compatible(self):
        return is_valid_speck_model(self)

    def reset_states(self):
        for layer in self.modules():
            if isinstance(layer, sinabs.layers.StatefulLayer):
                layer.reset_states()                

    def init_weights(self):
        for name, layer in self.named_modules():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight.data)

    def forward(self, x):
        for core in self._speck_core_meta:
            x = self._execute_speck_core(core, x)

        return x


def _to_dynapcnn(model, input_shape):
    try:
        from sinabs.exodus.conversion import exodus_to_sinabs
        sinabs_model = exodus_to_sinabs(model)
    except ImportError:
        sinabs_model = model

    sinabs_model.cpu()

    dynapcnn_net = DynapcnnNetwork(
        sinabs_model,
        input_shape=input_shape,
        discretize=True,
        dvs_input=False
    )

    return dynapcnn_net

def check_valid_speck_model(model, *, input_shape=(2, 128, 128), bias_ok=False, speck_device="speck2edevkit"):    
    dynapcnn_net = _to_dynapcnn(model, input_shape)
    valid = dynapcnn_net.is_compatible_with(speck_device)
    layers_with_bias = [ name for name, lyr in dynapcnn_net.all_layers.items()
                        if lyr.memory_summary()['bias'] > 0 ]
    if not valid:
        raise RuntimeError(f"Not a valid speck model. Run explain_invalid_model() to get hint")
    if layers_with_bias and not bias_ok:
        raise RuntimeError(f"Network layers {layers_with_bias} use bias but {bias_ok=}")

def is_valid_speck_model(model, *, input_shape=(2, 128, 128), bias_ok=False, speck_device="speck2edevkit"):    
    try:
        check_valid_speck_model(model, input_shape=input_shape, bias_ok=bias_ok, speck_device=speck_device)
        return True
    except RuntimeError:
        return False

def explain_invalid_model(model, *, input_shape=(2, 128, 128), speck_device="speck2edevkit"):
    dynapcnn_net = _to_dynapcnn(model, input_shape)
    factory = ChipFactory(speck_device)
    builder = factory.get_config_builder()

    print('Core constraints:')
    print(f'{"Kernel":<9s} {"Neuron":<10s} {"Bias":<6s}')
    max_kernel = max((cstr.kernel_memory for cstr in builder.get_constraints()))
    max_neuron = max((cstr.neuron_memory for cstr in builder.get_constraints()))
    max_bias = max((cstr.bias_memory for cstr in builder.get_constraints()))
    for cstr in builder.get_constraints():
        #print(dir(cstr))
        print(f'{cstr.kernel_memory:<9.1f} {cstr.neuron_memory:<10.1f} {cstr.bias_memory:<6.1f}')
    print('\nLayer memory usage:')
    print(f'    {"Kernel":<9s} {"Neuron":<10s} {"Bias":<6s}')
    for idx, lyr in dynapcnn_net.all_layers.items():
        summary = lyr.memory_summary()
        #print(summary)
        look_at = summary["kernel"] > max_kernel or summary["neuron"] > max_neuron or summary["bias"] > max_bias
        look_at_str = '<< WARNING >>' if look_at else ''
        print(f'{idx:<4d}{summary["kernel"]:<9.1f} {summary["neuron"]:<10.1f} {summary["bias"]:<6.1f}   {look_at_str}')


@dataclass
class ModelSynopsHookPatched:
    """Forwared hook to be registered with a Sequential.

    Calculate the mean synaptic operations per timestep for the
    Conv2d and Linear layers inside the Sequential.
    Synaptic operations are summed over neurons, but averaged across
    batches / timesteps.
    Other than the layer-wise synops hook, this hook accounts for
    preceeding average pooling layers, which scale the data.

    To use this hook, the `conv_layer_synops_hook` and
    `linear_layer_synops_hook` need to be registered with the layers
    inside the Sequential first.  The hook should then be instantiated
    with or without a `dt` and registered with the Sequential using
    `torch.register_forward_hook`.
    Alternatively, refer to the function `register_synops_hooks` for
    a more convenient way of setting up the hooks.

    The hook will be called automatically at each forward pass. Afterwards
    the data can be accessed in several ways:

    - Each layer that has a synops hook registered, will have an entry
      'synops_per_timestep' in its `hook_data`. Other than the
      'layer_synops_per_timestep', this entry takes preceding average
      pooling layers into account.

    - The same values can be accessed through a dict inside the `hook_data`
      of the Sequential, under the key `synops_per_timestep`. The keys
      inside this dict correspond to the layer indices within the Sequential,
      e.g.: `sequential.hook_data['synops_per_timestep'][1]`

    - The `hook_data` of the sequential also contains a scalar entry
      'total_synops_per_timestep' which sums the synops over all layers.

    - If `dt` is not None, for each of the entries listed above, there
      will be a corresponding 'synops_per_second' entry, indicating
      the synaptic operations per second, under the assumption that `dt`
      is the time step in seconds.

    Attributes:
      dt: If not None, should be a float that indicates the simulation
          time step in seconds. The synaptic operations will be also
          provided in terms of synops per second.
    """

    dt: Optional[float] = None

    def __call__(self, module: nn.Module, input_: Any, output: Any):
        """Forward call of the synops model hook. Should not be called manually but only by PyTorch
        during a forward pass.

        Args:
            module: A torch.nn.Sequential
            input_: List of inputs to the module.
            output: The module output.
        Effect:
            If `module` does not already have a `hook_data` attribute, it
            will be added and synaptic operations will be calculated and logged
            for all layers that have a layer-level synops hook registered.
        """
        module_data = get_hook_data_dict(module)
        module_data["total_synops_per_timestep"] = 0.0
        module_data["synops_per_timestep"] = dict()
        if self.dt is not None:
            module_data["total_synops_per_second"] = 0.0
            module_data["synops_per_second"] = dict()

        scale_factors = []
        for lyr_idx, lyr in enumerate(module.modules()):
            if isinstance(lyr, nn.AvgPool2d):
                # Average pooling scales down the number of counted synops due to the averaging.
                # We need to correct for that by accumulating the scaling factors and multiplying
                # them to the counted Synops in the next conv or linear layer
                if lyr.kernel_size != lyr.stride:
                    warn(
                        "In order for the Synops counter to work accurately the pooling "
                        f"layers kernel size should match their strides. At the moment at layer {lyr_idx}, "
                        f"the kernel_size = {lyr.kernel_size}, the stride = {lyr.stride}."
                    )
                ks = lyr.kernel_size
                scaling = ks**2 if isinstance(ks, int) else ks[0] * ks[1]
                scale_factors.append(scaling)
            if hasattr(lyr, "weight"):
                if (
                    hasattr(lyr, "hook_data")
                    and "layer_synops_per_timestep" in lyr.hook_data
                ):
                    layer_data = lyr.hook_data
                    # Multiply all scale factors (or use 1 if empty)
                    scaling = reduce(lambda x, y: x * y, scale_factors, 1)
                    synops = layer_data["layer_synops_per_timestep"] * scaling
                    layer_data["synops_per_timestep"] = synops
                    module_data["synops_per_timestep"][lyr_idx] = synops
                    module_data["total_synops_per_timestep"] += synops
                    if self.dt is not None:
                        synops_per_sec = layer_data["synops_per_timestep"] / self.dt
                        layer_data["synops_per_second"] = synops_per_sec
                        module_data["synops_per_second"][lyr_idx] = synops_per_sec
                        module_data["total_synops_per_second"] += synops_per_sec

                # For any module with weight: Reset `scale_factors` even if it doesn't count synops
                scale_factors = []

def register_synops_hooks_patched(module: nn.Module, dt: Optional[float] = None):
    """Convenience function to register all the necessary hooks to collect synops statistics in a
    sequential model.

    This can be used instead of calling the torch function
    `register_forward_hook` on all layers.

    Args:
        module: Sequential model for which the hooks should be registered.
        dt: If not None, should be a float indicating the simulation
            time step in seconds. Will also calculate synaptic operations per second.
    """
    for lyr in module.modules():
        if isinstance(lyr, nn.Conv2d):
            lyr.register_forward_hook(conv_layer_synops_hook)
        elif isinstance(lyr, nn.Linear):
            lyr.register_forward_hook(linear_layer_synops_hook)
    model_hook = ModelSynopsHookPatched(dt)
    module.register_forward_hook(model_hook)