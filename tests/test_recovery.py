"""Committee-member failures recovered within the same attempt (tau = 2)."""

import numpy as np
import pytest

from ppfl import codec
from ppfl.protocol import Behavior, Params, System

N, P = 16, 47


def make(**kw):
    params = dict(n_users=N, length=P, L=1, c_min=5, tau=2, max_retries=6)
    params.update(kw)
    s = System(Params(**params))
    rng = np.random.default_rng(3)
    return s, {i: rng.normal(0, 1, P) for i in range(N)}


def first_committee(s, t=1):
    for a in range(s.p.max_retries + 1):
        c = s.preview_committee(t, a)
        if len(c) >= s.p.c_min:
            return a, c
    pytest.skip("no committee reaches c_min for this key draw")


def exact(x, ids):
    out = np.zeros(P, dtype=np.uint32)
    for i in ids:
        out += codec.encode(x[i], 16)
    return out


def test_no_failure_with_sharing():
    s, x = make()
    res = s.run_round(1, x)
    assert res.status == "ok" and np.array_equal(res.encoded_sum, exact(x, range(N)))
    assert any(e.kind == "share" for e in s.bb.entries)


@pytest.mark.parametrize("drops", [
    {0: "before_subsum"},
    {0: "before_reveal"},
    {0: "before_subsum", 1: "before_subsum"},
    {0: "before_reveal", 1: "before_reveal"},
    {0: "before_subsum", 1: "before_reveal"},
    {0: "before_shares", 1: "before_subsum"},
    {0: "before_ack"},
    {0: "before_subsum", 1: "before_ack"},
    {0: "before_ack", 1: "before_reveal"},
])
def test_up_to_tau_failures_recovered_in_same_attempt(drops):
    s, x = make()
    a0, c = first_committee(s)
    victims = {c[k]: when for k, when in drops.items()}
    res = s.run_round(1, x, Behavior(member_drop=victims))
    assert res.status == "ok"
    last = res.attempts[-1]
    assert last.attempt == a0 and last.outcome == "ok" and sorted(last.recovered) == sorted(victims)
    assert res.participants == list(range(N))  # failed members still contributed as clients
    assert np.array_equal(res.encoded_sum, exact(x, range(N)))
    for v in victims:
        assert s.cooldown_until[v] == 1 + s.p.cooldown_rounds
    if any(w != "before_shares" for w in victims.values()):
        assert any(e.kind == "release" for e in s.bb.entries)


@pytest.mark.parametrize("drops", [
    {0: "before_subsum", 1: "before_subsum", 2: "before_subsum"},  # abort before any reveal
    {0: "before_shares", 1: "before_shares", 2: "before_shares"},  # abort before masking
    {0: "before_subsum", 1: "before_ack", 2: "before_ack"},  # abort at the acknowledgment, no seed public
    {0: "before_reveal", 1: "before_reveal", 2: "before_reveal"},  # after the reveal, only non-revealers leave
])
def test_more_than_tau_failures_abort_then_retry(drops):
    s, x = make()
    a0, c = first_committee(s)
    victims = {c[k]: when for k, when in drops.items()}
    res = s.run_round(1, x, Behavior(member_drop=victims))
    assert res.attempts[[a.attempt for a in res.attempts].index(a0)].outcome == "member_dropout"
    assert res.status == "ok"
    ids = [i for i in range(N) if i not in victims]
    assert res.participants == ids and np.array_equal(res.encoded_sum, exact(x, ids))


@pytest.mark.parametrize("drops", [
    {0: "before_subsum", 1: "before_reveal", 2: "before_reveal"},
    {0: "before_shares", 1: "before_subsum", 2: "before_reveal"},
])
def test_after_a_reveal_members_refuse_to_drop_revealed_contributors(drops):
    """The attempt aborts after honest seeds are public. A member that failed before its sub-sum
    (or before sharing) still contributed as a client; leaving it out of a retry would let the
    coalition subtract the two aggregates, so members refuse and the round fails instead."""
    s, x = make()
    a0, c = first_committee(s)
    victims = {c[k]: when for k, when in drops.items()}
    res = s.run_round(1, x, Behavior(member_drop=victims))
    outcomes = [a.outcome for a in res.attempts]
    assert outcomes[[a.attempt for a in res.attempts].index(a0)] == "member_dropout"
    assert res.status == "failed" and "delta_mismatch" in outcomes and "ok" not in outcomes


@pytest.mark.parametrize("tau", [0, 2])
def test_server_cannot_isolate_a_user_after_an_abort_that_follows_the_reveal(tau):
    """tau + 1 corrupted members withhold their seeds after the honest ones are public (the
    coalition then knows the aggregate of the attempt); the server lists one more honest user as
    dropped in the retry. Members refuse every such retry."""
    s, x = make(tau=tau)
    a0, c = first_committee(s)
    withhold = {j: "before_reveal" for j in c[:tau + 1]}
    victim = next(i for i in range(N) if i not in c)
    res = s.run_round(1, x, Behavior(member_drop=withhold, server_exclude_retry={victim}))
    outcomes = [a.outcome for a in res.attempts]
    assert outcomes[[a.attempt for a in res.attempts].index(a0)] == "member_dropout"
    assert res.status == "failed" and "ok" not in outcomes and "delta_mismatch" in outcomes
    # the same abort without the extra exclusion: the retry leaves out only the withholders
    s, x = make(tau=tau)
    a0, c = first_committee(s)
    withhold = {j: "before_reveal" for j in c[:tau + 1]}
    res = s.run_round(1, x, Behavior(member_drop=withhold))
    assert res.status == "ok" and res.participants == [i for i in range(N) if i not in withhold]


def test_released_esk_does_not_open_shares_addressed_to_that_member():
    """Case 3 publishes the failed member's esk; its recovery shares stay encrypted, since the
    bundles are keyed by the separate share keys."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from ppfl import prg, vrf
    from ppfl.keys import KAKey
    from ppfl.protocol import HDR, HDR_LEN, reconstruct_secret
    import struct

    s, x = make()
    a0, c = first_committee(s)
    h = c[0]
    res = s.run_round(1, x, Behavior(member_drop={h: "before_subsum"}))
    assert res.status == "ok" and h in res.attempts[-1].recovered
    t_s = len(c) - s.p.tau
    rel = {}
    for e in s.bb.entries:
        if e.kind == "release" and e.attempt == a0:
            owner, which = struct.unpack(">IB", e.payload[HDR_LEN:HDR_LEN + 5])
            if owner == h and which == 0:
                rel[e.author] = e.payload[HDR_LEN + 5:]
    esk_h = KAKey(reconstruct_secret(rel, t_s))  # public after Case 3
    off = HDR_LEN + vrf.PROOF_LEN
    posts = {e.author: e.payload for e in s.bb.entries if e.kind == "election" and e.attempt == a0}
    assert esk_h.pk == posts[h][off:off + 32]
    opened = 0
    for e in s.bb.entries:
        if e.kind != "share" or e.attempt != a0 or struct.unpack(">I", e.payload[HDR_LEN:HDR_LEN + 4])[0] != h:
            continue
        j = HDR.unpack(e.payload[:HDR_LEN])[0]
        hdr, nonce, ct = e.payload[:HDR_LEN + 4], e.payload[HDR_LEN + 4:HDR_LEN + 16], e.payload[HDR_LEN + 16:]
        for peer in (posts[j][off:off + 32], posts[j][off + 32:off + 64]):  # j's epk and spk
            for label in (b"ppfl/member-share/v1", b"ppfl/member-share/v2"):
                key = prg.hkdf(esk_h.agree(peer), s.digest, label + struct.pack(">IBII", 1, a0, j, h), 16)
                with pytest.raises(InvalidTag):
                    AESGCM(key).decrypt(nonce, ct, hdr)
        opened += 1
    assert opened == len(c) - 1


def test_failures_before_the_acknowledgment_abort_with_no_seed_public():
    """Honest members that crash before acknowledging push the attempt over tau before the reveal:
    no seed is posted, so the retry may use any participation set."""
    s, x = make(max_retries=0)
    a0, c = first_committee(s)
    if a0 != 0:
        pytest.skip("first election too small")
    res = s.run_round(1, x, Behavior(member_drop={c[0]: "before_subsum", c[1]: "before_ack",
                                                  c[2]: "before_ack"}))
    assert res.attempts[0].outcome == "member_dropout"
    assert not any(e.kind == "reveal" for e in s.bb.entries)


def test_no_secret_released_when_aborting():
    """Above tau the attempt aborts before any share is released."""
    s, x = make(max_retries=0)
    a0, c = first_committee(s)
    if a0 != 0:
        pytest.skip("first election too small")
    s.run_round(1, x, Behavior(member_drop={c[0]: "before_subsum", c[1]: "before_subsum",
                                              c[2]: "before_subsum"}))
    assert not any(e.kind == "release" for e in s.bb.entries)


def test_recovery_requires_ephemeral_keys():
    with pytest.raises(ValueError):
        Params(n_users=N, length=P, L=1, c_min=5, tau=2, fs="static")


def test_lhh_still_detects_tampering_with_recovery():
    s, x = make()
    a0, c = first_committee(s)
    delta = np.zeros(P, dtype=np.int64)
    delta[1] = 7
    res = s.run_round(1, x, Behavior(member_drop={c[0]: "before_subsum"}, server_delta=delta))
    assert res.status == "detected" and "aggregate_tamper" in res.detections
