import math

import torch


@torch.no_grad()
def gap_summary(public_gradients, training_gradients):
    """Return aggregate gap/decomposition only; same fixed coordinates required."""
    public_gradients = tuple(public_gradients)
    training_gradients = tuple(training_gradients)
    if not public_gradients or len(public_gradients) != len(training_gradients):
        raise ValueError('Matching nonempty coordinate lists required.')
    pub2 = pri2 = dot = gap2 = 0.
    for public, private in zip(public_gradients, training_gradients):
        if public.shape != private.shape or not public.numel():
            raise ValueError('Coordinate shape mismatch.')
        for a, b in zip(public.detach().reshape(-1).split(2**18),
                        private.detach().reshape(-1).split(2**18)):
            a, b = a.double(), b.double()
            if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise ValueError('Expected finite gradients.')
            pub2 += float(a.square().sum())
            pri2 += float(b.square().sum())
            dot += float((a*b).sum())
            gap2 += float((a-b).square().sum())
    magnitude = (math.sqrt(pub2)-math.sqrt(pri2))**2
    direction = gap2-magnitude
    tolerance = 1e-10*max(1., gap2, pub2, pri2)
    if direction < -tolerance:
        raise ValueError('Invalid squared-gap decomposition.')
    direction = max(0., direction)
    if not math.isclose(magnitude+direction, gap2, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError('Squared-gap identity failed.')
    cosine = min(1., max(-1., dot/math.sqrt(pub2*pri2))) if pub2 and pri2 else None
    return {'kappa': math.sqrt(gap2), 'kappa_squared': gap2,
            'magnitude_contribution': magnitude, 'direction_contribution': direction,
            'cosine': cosine, 'cosine_defined': cosine is not None,
            'mechanism': 'unclipped, unnoised objective-gradient diagnostic; not DP release'}
