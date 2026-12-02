"""Attribution entry points and explicit allocation ownership accounting."""
from sec.approximation import divergence_intervals, evaluate_approximate_controls


def kv_ownership(caches):
    """Enumerate live unquantized KV tensors, retaining shared-owner aliases.

    nbytes is tensor capacity, not rounded allocator storage or resident pages.
    NumPy base ownership is observable; MLX exposes object identity but no
    supported backing-storage/physical-page identity.
    """
    import numpy as np
    seen_caches=set();owners={};allocations=[];geometry=[]
    for cache in caches:
        if id(cache) in seen_caches:continue
        seen_caches.add(id(cache))
        if not all(hasattr(cache,name) for name in ('keys','values','offset')):
            raise TypeError('KV ownership requires explicit unquantized keys/values/offset')
        used=capacity=0;tensors=[]
        for name in ('keys','values'):
            tensor=getattr(cache,name)
            if tensor is None:continue
            owner=tensor
            while isinstance(owner,np.ndarray) and isinstance(owner.base,np.ndarray):owner=owner.base
            if id(owner) not in owners:
                owners[id(owner)]=f'kv-owner-{len(owners)}'
                allocations.append({'name':f'live KV {len(geometry)} {name}',
                    'allocation_id':owners[id(owner)],'bytes':int(owner.nbytes)})
            identity=owners[id(owner)]
            shape=list(tensor.shape);positions=int(cache.offset)
            if len(shape)!=4 or not 0<=positions<=shape[2]:raise ValueError('unsupported KV tensor geometry')
            logical=int(tensor.nbytes)*positions//shape[2] if shape[2] else 0
            used+=logical;capacity+=int(tensor.nbytes)
            tensors.append({'name':name,'shape':shape,'dtype':str(tensor.dtype),'owner':identity,
                            'tensor_capacity_bytes':int(tensor.nbytes),'logical_used_bytes':logical})
        geometry.append({'cache_class':type(cache).__module__+'.'+type(cache).__name__,
            'used_positions':int(cache.offset),'logical_used_tensor_bytes':used,
            'retained_tensor_capacity_bytes':capacity,'tensors':tensors})
    return {'allocations':allocations,'cache_geometry':geometry,'cache_count':len(geometry),
        'tensor_owner_count':len(owners),'allocated_bytes':None,
        'allocated_bytes_reason':'MLX exposes tensor capacity, not per-tensor rounded allocation or backing-store alias identity',
        'scope':'deduplicated observable tensor owners; logical used prefixes and retained capacities are separate from physical allocation/residency'}


def resource_ledger(allocations):
    owners = {}
    for item in allocations:
        key = item['allocation_id']
        if key in owners and owners[key] != item['bytes']:
            raise ValueError('alias allocation sizes disagree')
        owners[key] = item['bytes']
    return {'allocations': allocations, 'unique_owned_bytes': sum(owners.values()),
            'hardware_counters': None, 'hardware_counters_reason': 'no MTLCounterSampleBuffer instrumentation; logical traffic is not measured bandwidth',
            'resident_bytes': None, 'resident_bytes_reason': 'individual mapping resident pages and Metal driver heaps are not exposed',
            'scope': 'enumerated live mappings and requested buffers, deduplicated by explicit ownership; not physical residency'}


def run_attribution_controls(config, out, resume_manifest=None, config_path=None):
    from sec.attribution import run_controls
    return run_controls(config, out, resume_manifest, config_path)
