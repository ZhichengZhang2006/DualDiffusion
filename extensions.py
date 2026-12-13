"""Additional models in timing order, loaded lazily by the queue and evaluators."""
from importlib import import_module

# name: (queue flag, module, class)
MODELS = {
    'paired_refine': ('refine', 'paired_refine', 'PairedRefine'),
    'tone_projection': ('projection', 'tone_projection', 'ToneProjection'),
    'error_diffusion': ('error', 'error_diffusion', 'ErrorDiffusion'),
    'contrast_profile': ('profile', 'contrast_profile', 'ContrastProfile'),
    'profile_gate': ('gate', 'profile_gate', 'ProfileGate'),
    'orbit_refine': ('orbit', 'orbit_refine', 'OrbitRefine'),
    'clip_preference': ('preference', 'clip_preference', 'Preference'),
    'scene_policy': ('policy', 'scene_policy', 'ScenePolicy'),
    'trajectory_patch': ('trajectory', 'trajectory_patch', 'TrajectoryPatch'),
    'water_order': ('order', 'water_order', 'WaterOrder'),
    'bounded_path': ('bounded', 'bounded_path', 'BoundedPath'),
    'lean_path': ('lean', 'lean_path', 'LeanPath'),
    'cast_path': ('cast', 'cast_path', 'CastPath'),
    'radiance_path': ('radiance', 'radiance_path', 'RadiancePath'),
    'graph_path': ('graph', 'graph_path', 'GraphPath'),
    'consensus_path': ('consensus', 'consensus_path', 'ConsensusPath'),
    'response_path': ('response', 'response_path', 'ResponsePath'),
    'decoded_path': ('decoded', 'response_path', 'ResponsePath'),
    'bridge_path': ('bridge', 'bridge_path', 'BridgePath'),
    'gradient_path': ('gradient', 'gradient_path', 'GradientPath'),
    'selective_path': ('selective', 'selective_path', 'SelectivePath'),
    'balance_path': ('balance', 'balance_path', 'BalancePath'),
    'reflow_path': ('reflow', 'bridge_path', 'BridgePath'),
    'flow_prior': ('prior', 'flow_prior', 'FlowPrior'),
    'veil_path': ('veil', 'veil_path', 'VeilPath'),
    'tail_path': ('tail', 'tail_path', 'TailPath'),
    'relief_path': ('relief', 'relief_path', 'ReliefPath'),
    'tide_path': ('tide', 'bridge_path', 'BridgePath'),
    'support_path': ('support', 'support_path', 'SupportPath'),
    'field_projection': ('field-projection', 'project_field', 'FieldProjection'),
    'tangent_path': ('tangent', 'bridge_path', 'BridgePath'),
    'prism_path': ('prism', 'prism_path', 'PrismPath'),
    'current_path': ('current', 'current_path', 'CurrentPath'),
    'slope_path': ('slope', 'slope_path', 'SlopePath'),
    'choice_path': ('choice', 'choice_path', 'ChoicePath'),
    'band_path': ('band', 'band_path', 'BandPath'),
}


def resolve(name, fallback):
    if name not in MODELS:
        return fallback
    _, module, cls = MODELS[name]
    return getattr(import_module(module), cls)
