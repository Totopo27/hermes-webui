"""#8950: lineage evidence around a deleted or unreadable compression session.

Two contracts for the share link that a compression chain inherits:

* Deleting an intermediate session of a chain A -> B -> C must not strand A's
  public link. After "Stop sharing" on C, no token that C's share ever pointed
  to may stay publicly readable. Refreshing from C keeps the original token,
  and a missing link without a succession record defers the refresh (409)
  instead of minting a replacement and leaving the original link live.
* On the final hop of the forward succession walk, only a confirmed-absent
  sidecar (the producer's first-save window) or a readable sidecar naming the
  previous hop may authorize. A malformed sidecar does not authorize, and an
  unreadable one defers.

The chain builder is the real compression migration helper; deletion goes
through the real ``/api/session/delete`` handler (only the external Agent DB
delete is substituted). Share create and revoke go through the real routes.
"""

from __future__ import annotations

import os
import stat as stat_mod
from types import SimpleNamespace

import pytest

import api.models as models
import api.routes as routes
import api.shares as shares
from tests import test_issue8950_chain_budget_original_link as chain

isolated_state = chain.isolated_state


@pytest.fixture
def store(isolated_state, monkeypatch):
    monkeypatch.setattr(routes, "SESSION_DIR", models.SESSION_DIR)
    # The external Agent DB is outside this contract; the WebUI delete handler
    # still owns sidecar removal and share retirement.
    monkeypatch.setattr(models, "delete_cli_session", lambda sid: True)
    return isolated_state


def _two_hop_chain(root):
    tip, token = chain._migrate_chain(root, 2)
    middle = f"{root}_m001"
    assert tip == f"{root}_m002"
    assert chain._sidecar(root)["pre_compression_snapshot"] is True
    assert chain._sidecar(root)["pre_compression_continuation_session_id"] == middle
    assert chain._sidecar(middle)["parent_session_id"] == root
    assert chain._sidecar(middle)["pre_compression_continuation_session_id"] == tip
    assert chain._sidecar(tip)["parent_session_id"] == middle
    assert chain._snapshot(token)["source_session_id"] == root
    return root, middle, tip, token


def _delete(sid):
    status, body = chain._post("/api/session/delete", {"session_id": sid})
    assert status == 200, body
    assert not (models.SESSION_DIR / f"{sid}.json").exists()


def _readable(tokens):
    return sorted(t for t in tokens if t and shares.load_share(t) is not None)


def _refresh_and_stop_sharing(sid, original_token):
    """Refresh then revoke from ``sid``; return every token its share pointed to."""
    pointed = {original_token, chain._sidecar(sid)["share_token"]}
    status, body = chain._post("/api/share/create", {"session_id": sid})
    assert status == 200, body
    refreshed = body["share"]["token"]
    pointed.update({refreshed, chain._sidecar(sid)["share_token"]})
    status, body = chain._post("/api/share/revoke", {"session_id": sid})
    assert status == 200, body
    assert chain._sidecar(sid)["share_token"] is None
    return refreshed, pointed


def test_deleted_intermediate_stop_sharing_from_tip_closes_original_link(store):
    root, middle, tip, token = _two_hop_chain("s_8950f_deleted")

    _delete(middle)
    assert (models.SESSION_DIR / f"{root}.json").is_file()
    assert (models.SESSION_DIR / f"{tip}.json").is_file()
    assert shares.load_share(token) is not None, "precondition: the original link is still live"

    refreshed, pointed = _refresh_and_stop_sharing(tip, token)

    assert _readable(pointed) == [], "revoked link stays readable"
    assert refreshed == token, "refresh replaced the original link instead of keeping it"


def test_control_without_deletion_stop_sharing_from_tip_closes_original_link(store):
    _root, _middle, tip, token = _two_hop_chain("s_8950f_control")

    refreshed, pointed = _refresh_and_stop_sharing(tip, token)

    assert _readable(pointed) == []
    assert refreshed == token


def test_unrelated_session_cannot_reach_link_through_deleted_intermediate(store):
    root, middle, tip, token = _two_hop_chain("s_8950f_guard")
    _delete(middle)

    stranger = "s_8950f_guard_other"
    chain._make_session(stranger)
    payload = chain._sidecar(stranger)
    # A conversation that claims the token and names the deleted session as
    # its parent; the deleted session never handed its share to it.
    payload["share_token"] = token
    payload["share_created_at"] = 1000.0
    payload["parent_session_id"] = middle
    chain._write_sidecar(stranger, payload)
    models.SESSIONS.pop(stranger, None)

    status, body = chain._post("/api/share/revoke", {"session_id": stranger})
    assert status == 409, body
    assert shares.load_share(token) is not None

    status, body = chain._post("/api/share/create", {"session_id": stranger})
    assert status == 200, body
    assert body["share"]["token"] != token
    assert body["share"]["token_reassigned"] is True
    assert chain._snapshot(token)["source_session_id"] == root

    # The real holder of the link can still close it.
    _refreshed, pointed = _refresh_and_stop_sharing(tip, token)
    assert _readable(pointed) == []


def test_deleted_intermediate_without_record_defers_refresh_and_keeps_pair(store):
    _root, middle, tip, token = _two_hop_chain("s_8950f_norecord")
    _delete(middle)
    # Model an intermediate removed before deletions recorded the succession.
    for record in (shares.SHARES_DIR / "succession").glob("*.json"):
        record.unlink()
    before = chain._tokens()

    status, body = chain._post("/api/share/create", {"session_id": tip})

    assert status == 409, body
    assert chain._tokens() == before, "a replacement link was published"
    assert chain._sidecar(tip)["share_token"] == token
    assert chain._snapshot(token)["source_session_id"] != tip


def test_delete_is_refused_while_the_succession_cannot_be_recorded(store):
    _root, middle, tip, token = _two_hop_chain("s_8950f_refused")
    shares.SHARES_DIR.mkdir(parents=True, exist_ok=True)
    # A plain file where the record directory belongs makes the write fail.
    (shares.SHARES_DIR / "succession").write_text("", encoding="utf-8")

    status, body = chain._post("/api/session/delete", {"session_id": middle})

    assert status == 500, body
    assert body.get("error") == "share_succession_record_failed"
    assert (models.SESSION_DIR / f"{middle}.json").is_file(), "the session must stay whole"
    assert chain._sidecar(tip)["share_token"] == token


def test_deleting_a_session_outside_a_chain_records_no_succession(store):
    plain = "s_8950f_plain"
    chain._make_session(plain)
    chain._publish(plain)

    _delete(plain)

    assert not (shares.SHARES_DIR / "succession" / f"{plain}.json").exists()


def _one_hop(root):
    child, token = chain._migrate_chain(root, 1)
    assert chain._sidecar(root)["pre_compression_continuation_session_id"] == child
    assert chain._sidecar(child)["parent_session_id"] == root
    return root, child, token


def test_malformed_parent_type_on_final_hop_does_not_authorize_revoke(store):
    root, child, token = _one_hop("s_8950f_badparent")
    payload = chain._sidecar(child)
    payload["parent_session_id"] = 8950
    chain._write_sidecar(child, payload)

    assert shares._share_succession_state(root, child) != "yes"
    with pytest.raises(shares.ShareTokenOwnershipError):
        shares.revoke_share(SimpleNamespace(session_id=child, share_token=token))
    assert chain._snapshot(token).get("revoked_at") is None
    assert shares.load_share(token) is not None


def test_unreadable_final_hop_sidecar_defers_revoke(store):
    root, child, token = _one_hop("s_8950f_unreadable")
    path = models.SESSION_DIR / f"{child}.json"
    mode = stat_mod.S_IMODE(path.stat().st_mode)
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("file permission bits are not enforced for this user")
        state = shares._share_succession_state(root, child)
        with pytest.raises(shares.ShareTokenOwnershipError):
            shares.revoke_share(SimpleNamespace(session_id=child, share_token=token))
    finally:
        path.chmod(mode)
    assert state == "unknown"
    assert chain._snapshot(token).get("revoked_at") is None
    assert shares.load_share(token) is not None


def test_confirmed_absent_final_hop_sidecar_still_authorizes(store):
    """Control: the producer marks the owner before the continuation's first save."""
    root, child, _token = _one_hop("s_8950f_window")
    (models.SESSION_DIR / f"{child}.json").unlink()

    assert shares._share_succession_state(root, child) == "yes"
