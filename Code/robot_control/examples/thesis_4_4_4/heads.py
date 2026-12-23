"""Read-only actor, critic and encoder checks on a trusted short PPO checkpoint."""
import sys
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from records import DATA, verify as verify_files
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drl_baseline.policy import MengFigure2Features
from drl_baseline.evaluation_manifest import file_sha256

# Detach and copy tensors before comparing them. A live reference would change with the model.
def weights(model):
    return {k: v.detach().cpu().clone() for k, v in model.policy.named_parameters()}


def fingerprint(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(f'{name}:{value.dtype}:{tuple(value.shape)}:'.encode())
        h.update(value.contiguous().numpy().tobytes())
    return h.hexdigest()


def verify(folder):
    checkpoint = folder / 'turtlebot4_ppo.zip'
    assert file_sha256(checkpoint) == '71bab472e31d8d279985321f5af2499d90624e5169c932190934b0b2a022b87e'
    m = PPO.load(checkpoint, device='cpu')
    expected = json.loads((folder / 'weights.json').read_text())
    assert fingerprint(weights(m)) == expected['after']
    assert (m.n_steps, m.batch_size, m.n_epochs, m.gamma, m.ent_coef, m.vf_coef) == (512, 128, 10, .99, 0, .5)
    assert m.num_timesteps == 1024 and m.seed == 10 and m.clip_range(1.) == .2
    p = m.policy
    assert isinstance(p.features_extractor, MengFigure2Features) and p.share_features_extractor
    assert p.mlp_extractor.latent_dim_pi == 256 and p.mlp_extractor.latent_dim_vf == 128
    p.set_training_mode(False)
    with np.load(folder / 'inputs.npz') as inputs:
        obs = {k: torch.as_tensor(x) for k, x in inputs.items()}
    assert set(obs) == {'goal', 'lidar'} and obs['lidar'].shape == (16, 1, 80, 80)
    # Follow thesis Fig. 4.3 explicitly. A shared batch of 256 features feeds a two-mean actor and a
    # one-value critic.
    features = p.extract_features(obs)
    assert features.shape == (16, 256)
    actor, critic = p.mlp_extractor(features)
    mu = p.action_net(actor)
    value = p.value_net(critic)
    assert mu.shape == (16, 2) and value.shape == (16, 1)
    assert torch.isfinite(mu).all() and torch.isfinite(value).all()
    assert mu.std(dim=0).min() > 0 and value.std() > 0
    torch.testing.assert_close(mu.detach().clip(-1, 1), torch.tensor(expected['actions'][-1]),
                               rtol=0, atol=1e-6)
    with torch.no_grad():
        torch.testing.assert_close(value, p.predict_values(obs))
        # Verify PPO's joint action likelihood and entropy against a diagonal Gaussian.
        actions = mu + mu.new_tensor([.12, -.07])
        values, logp, entropy = p.evaluate_actions(obs, actions)
        torch.testing.assert_close(values, value)
        # Standardise each component with the learned, state-independent deviation. Sum log
        # densities for the two independent Gaussian coordinates.
        z = (actions - mu) / p.log_std.exp()
        manual = (-.5 * (z.square() + math.log(2 * math.pi)) - p.log_std).sum(1)
        torch.testing.assert_close(logp, manual)
        h = (p.log_std + .5 * math.log(2 * math.pi * math.e)).sum()
        torch.testing.assert_close(entropy, h.expand_as(entropy))

    # Probe the two computational paths separately without backpropagating an update.
    params = dict(p.named_parameters())
    groups = {'conv_ema': ('features_extractor.convolution.', 'features_extractor.ema.'),
              'mobile_cbam': ('features_extractor.mobile', 'features_extractor.cbam.'),
              'goal': ('features_extractor.goal.',), 'fusion': ('features_extractor.fusion.',),
              'actor': ('mlp_extractor.policy_net.', 'action_net.', 'log_std'),
              'critic': ('mlp_extractor.value_net.', 'value_net.')}
    report = {}
    # A head must reach its own parameters and all shared feature groups, while leaving the other
    # head unused. No optimiser step is taken.
    for kind, out in [('actor', mu), ('critic', value)]:
        grads = torch.autograd.grad(out.square().mean(), list(params.values()),
                                    retain_graph=kind == 'actor', allow_unused=True)
        norms = {}
        for group, prefixes in groups.items():
            n = sum(g.detach().double().square().sum().item() for k, g in zip(params, grads)
                    if g is not None and k.startswith(prefixes))
            assert math.isfinite(n)
            assert (n > 0) == (group == kind or group not in ('actor', 'critic'))
            norms[group] = math.sqrt(n)
        report[kind] = dict(gradient_norm=norms, outputs=out.detach().tolist())
    for name, par in params.items():
        state = p.optimizer.state[par]
        # Two rollouts × ten epochs × four minibatches give 80 Adam steps for each parameter tensor.
        assert int(state['step'].item()) == 80
        assert torch.isfinite(state['exp_avg']).all() and torch.isfinite(state['exp_avg_sq']).all()
        assert expected['tensors'][name]['changed'] > 0
    assert fingerprint(weights(m)) == expected['after']
    report['checkpoint'] = expected['checkpoint']
    report['gaussian_logp_max_error'] = (logp - manual).abs().max().item()
    report['value_max_error'] = (values - value).abs().max().item()
    # Optional independent re-creation of initialization. Numeric libraries may differ.
    set_random_seed(m.seed)
    init = type(p)(m.observation_space, m.action_space, m.lr_schedule, **m.policy_kwargs)
    state = {k: v.detach() for k, v in init.named_parameters()}
    report['initial_hash_reproduced'] = fingerprint(state) == expected['before']
    if report['initial_hash_reproduced']:
        init.set_training_mode(False)
        with torch.no_grad():
            initial_mu = init.get_distribution(obs).distribution.mean
            initial_value = init.predict_values(obs)
            torch.testing.assert_close(initial_mu.clip(-1, 1), torch.tensor(expected['actions'][0]),
                                       rtol=0, atol=1e-6)
            report['actor_change'] = (initial_mu - mu).abs().max().item()
            report['critic_change'] = (initial_value - value).abs().max().item()
            assert report['actor_change'] > 0 and report['critic_change'] > 0
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify_files()
    verify(DATA)
