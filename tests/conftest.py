"""Shared test setup: flow agents come from an in-memory store seeded from the agents folder, so no test
writes the builder's database file (data/flows.db)."""
import pytest

from duet.flows import store
from duet.flows.flow_config import AGENTS_DIR


@pytest.fixture(autouse=True)
def flow_agents_in_memory():
    memory = store.open_store(":memory:", seed_from=AGENTS_DIR, mirror_dir=None)
    store.use_store(memory)
    yield memory
    store.use_store(None)


@pytest.fixture(autouse=True)
def embed_sites_in_memory():
    """Websites agents are embedded in (duet/flows/sites.py), kept out of the real database."""
    from duet.flows.sites import SiteStore, use_sites
    sites = SiteStore(store.connect(":memory:"))
    use_sites(sites)
    yield sites
    use_sites(None)


@pytest.fixture(autouse=True)
def nothing_to_tell_of_passed_steps(request, monkeypatch):
    """Scripts of model replies are read in order, and what a step passed over had to tell is one more request (tell_rules).
    Tests of that request are marked ``passed_steps``."""
    if "passed_steps" not in request.keywords:
        monkeypatch.setattr("duet.flows.graph.CallState.to_tell", lambda self: [])
